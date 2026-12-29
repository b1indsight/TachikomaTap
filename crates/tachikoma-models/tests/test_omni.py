"""Offline processor and generation boundary tests, without pretrained weights."""

import io
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
import runtime
import torch
from PIL import Image
from transformers import BatchFeature

# PyO3 registers runtime.py under this name before loading the full module.
sys.modules["tachikoma_runtime"] = runtime
import omni


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.proc = Mock(
            image_token="<image>", audio_token="<audio>", video_token="<video>"
        )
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
            ("video", 8, 8, 2.0, frames),
        ]
        omni.prepare(parts, self.proc, 560)
        args = self.proc.call_args.kwargs
        self.assertEqual(args["text"], "<image>chart<audio><video>")
        self.assertEqual(args["images"][0][0].mode, "RGB")
        self.assertEqual(args["images_kwargs"]["max_soft_tokens"], 560)
        self.assertEqual(args["videos_kwargs"]["max_soft_tokens"], 140)
        self.assertEqual(args["videos"][0][:, 0, 0, 0].tolist(), [0, 2, 4])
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
