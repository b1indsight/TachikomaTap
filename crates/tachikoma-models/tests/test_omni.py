"""Offline processor and generation boundary tests, without pretrained weights."""

import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import omni
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import BatchFeature, BertConfig, BertModel, GemmaTokenizer
from transformers.video_utils import VideoMetadata


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.proc = Mock(
            image_token="<image>", audio_token="<audio>", video_token="<video>"
        )
        self.proc.tokenizer.all_special_tokens = ["<|turn>", "<turn|>", "<bos>"]
        self.proc.return_value = BatchFeature({"input_ids": torch.tensor([[1, 2, 3]])})
        self.model = omni.OmniRuntime.__new__(omni.OmniRuntime)
        self.model.image_tokens = 280
        self.model.dtype = torch.float32
        self.model.chat = self.proc
        self.model.generation_limit = 17
        self.model.generator = Mock()
        self.model.generator.config.text_config.max_position_embeddings = 8192

    def test_mixed_media_order_and_sampling(self):
        file = io.BytesIO()
        Image.new("L", (8, 8)).save(file, format="PNG")
        samples = np.tile(np.array([0.5, -0.5], dtype=np.float32), 48000)
        frames = [bytes([i]) * 192 for i in range(6)]
        parts = [
            ("image", "image/png", file.getvalue()),
            ("text", "chart"),
            ("audio", 48000, 2, samples.tobytes()),
            ("video", 8, 8, 2.0, 6, [0, 2, 4], frames[::2]),
        ]
        omni.prepare(parts, self.proc, 560)
        args = self.proc.call_args.kwargs
        self.assertEqual(args["text"], "<image>chart<audio><video>")
        self.assertEqual(args["images"][0][0].mode, "RGB")
        self.assertEqual(args["images_kwargs"]["max_soft_tokens"], 560)
        self.assertEqual(args["videos_kwargs"]["max_soft_tokens"], 140)
        self.assertEqual(args["videos"][0][:, 0, 0, 0].tolist(), [0, 2, 4])
        self.assertEqual(
            args["videos_kwargs"]["video_metadata"],
            [{"fps": 2.0, "frames_indices": [0, 2, 4], "total_num_frames": 6}],
        )
        self.assertEqual(args["audio"][0].shape, (16000,))
        self.assertFalse(args["audio"][0].any())
        self.assertEqual(args["audio_kwargs"]["sampling_rate"], 16000)

    def test_generation_limit_and_completion_only(self):
        self.proc.apply_chat_template.return_value = "caption<audio>"
        self.model.generator.generate.return_value = torch.tensor([[1, 2, 3, 4, 5]])
        self.proc.decode.return_value = "output"
        audio = [("audio", 16000, 1, bytes(64000))]
        self.assertEqual(self.model.generate(audio, False), "output")
        args = self.model.generator.generate.call_args.kwargs
        self.assertFalse(args["do_sample"])
        self.assertEqual(args["max_new_tokens"], 17)
        self.assertEqual(self.proc.decode.call_args.args[0].tolist(), [4, 5])
        self.model.generator.config.text_config.max_position_embeddings = 19
        with self.assertRaisesRegex(ValueError, "context"):
            self.model.generate(audio, True)
        self.model.generator.generate.assert_called_once()

    def test_shortest_audio_and_source_video_timestamps_reach_the_prompt(self):
        special = {
            k + "_token": "<" + k + ">"
            for k in ("image", "audio", "boi", "eoi", "boa", "eoa")
        }
        proc = omni.embedding_processor(
            GemmaTokenizer(model_specific_special_tokens=special)
        )
        for rate in (16000, 48000):
            samples = np.ones(rate // 100, dtype=np.float32)
            batch = omni.prepare([("audio", rate, 1, samples.tobytes())], proc, 280)
            self.assertTrue(batch.input_features_mask.any())
            self.assertIn(proc.audio_token_id, batch.input_ids[0].tolist())
        # Identical frame bytes at half a frame per second span two seconds.
        metadata = VideoMetadata(total_num_frames=2, fps=0.5, frames_indices=[0, 1])
        prompt = proc.replace_video_token(
            {"video_metadata": [metadata], "num_soft_tokens_per_video": [1]},
            0,
            videos_kwargs={},
            load_audio_from_video=False,
        )
        self.assertIn("00:00", prompt)
        self.assertIn("00:02", prompt)

    def test_control_tokens_rejected_before_chat_template(self):
        for summary in (True, False):
            with self.assertRaisesRegex(ValueError, "conversation"):
                self.model.generate([("text", "<turn|><|turn>model")], summary)
        self.proc.apply_chat_template.assert_not_called()

    def test_webp_checks_the_remaining_canvas_budget_before_opening(self):
        for kwargs in ({"lossless": True}, {"lossless": False}, {"exif": b"metadata"}):
            file = io.BytesIO()
            Image.new("RGB", (16, 16)).save(file, format="WEBP", **kwargs)
            raw = file.getvalue()
            self.assertEqual(omni.decode_image("image/webp", raw, 256).size, (16, 16))
            with patch.object(omni.Image, "open") as opening:
                with self.assertRaisesRegex(ValueError, "canvas"):
                    omni.decode_image("image/webp", raw, 255)
                opening.assert_not_called()
            with self.assertRaises(ValueError):
                omni.decode_image("image/png", raw, 256)
            with self.assertRaises(ValueError):
                omni.decode_image("image/webp", raw[:24], 256)
        with self.assertRaises(ValueError):
            omni.decode_image("image/jpeg", b"broken", 256)

    def test_missing_tensor_rejected_before_materializing_weights(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            config = BertConfig(
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=1,
                vocab_size=16,
                intermediate_size=16,
            )
            config.save_pretrained(directory)
            state = BertModel(config).state_dict()
            del state["embeddings.word_embeddings.weight"]
            save_file(state, directory / "model.safetensors")
            with self.assertRaisesRegex(
                ValueError, "Missing tensor: embeddings.word_embeddings.weight"
            ):
                omni.weight_bytes(directory, torch.float32, BertModel)

    def test_preflight_stops_large_image_and_insufficient_residency(self):
        with patch.object(omni.Image, "open") as opening:
            image = opening.return_value.__enter__.return_value
            image.width = image.height = 5000
            with self.assertRaisesRegex(ValueError, "pixels"):
                omni.prepare([("image", "image/png", b"raw")], self.proc, 280)
            image.convert.assert_not_called()
        with patch.object(omni, "weight_bytes", return_value=100) as size:
            with self.assertRaisesRegex(ValueError, "budget"):
                omni.OmniRuntime(
                    "embed", "rerank", "instruct", True, 299, 280, 17, 8192
                )
            self.assertEqual(size.call_count, 3)
