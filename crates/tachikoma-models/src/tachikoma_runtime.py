"""Pinned, local text inference. No calls to hosted inference or dynamic model downloads."""

import hashlib
import json
import threading
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.distributed.checkpoint import is_sharded_checkpoint

# tqdm's default multiprocessing lock can spawn the hosting Rust binary
# as a Python resource tracker on macOS. All progress is in this process.
if not hasattr(tqdm, "_lock"):
    tqdm.set_lock(threading.RLock())


class InvalidInput(ValueError):
    """A validated request boundary detected an error in caller-supplied data."""


def validate_ranking(query, candidates):
    """Protect the pinned formatter's single user turn on both inference paths."""
    # Removing an embedded marker can join two fragments into a delimiter.
    reserved = (
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|rerank_token|>",
        "<|embed_token|>",
    )
    if any(token in text for text in (query, *candidates) for token in reserved):
        raise InvalidInput("Reserved Jina conversation or embedding token")


def checkpoint_config(directory):
    """Require the standard local safetensors selection used during preflight."""
    config = json.loads((directory / "config.json").read_text())
    for key in ("transformers_weights", "configuration_files", "quantization_config"):
        if config.get(key) is not None:
            raise ValueError(f"Unsupported checkpoint override: {key}")
    if (directory / "adapter_config.json").is_file() or is_sharded_checkpoint(
        directory
    ):
        raise ValueError("Adapter and distributed checkpoints are unsupported")
    return AutoConfig.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )


def verify_ranker(rerank):
    """Both paths use the pinned Jina package with its bundled projector."""
    # This ranking class inherits generation support. The reviewed manifest
    # contains no custom generation code. Reject even a dangling symlink.
    try:
        (rerank / "custom_generate").lstat()
    except FileNotFoundError:
        pass
    else:
        raise ValueError("Unverified Jina custom_generate directory")
    for name, expected in (
        (
            "modeling.py",
            "ec6612461b4307eb3bab089e6916c00881b7e6b2e8edfbd56a9ace4560244837",
        ),
        (
            "config.json",
            "6750b018f53b2dc66a9a584ce0c1993542166ce39f9a996f71e0d031ea9c426f",
        ),
    ):
        with (rerank / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected Jina {name}")


def load_ranker(rerank, dtype, device):
    verify_ranker(rerank)
    ranker, info = AutoModel.from_pretrained(
        rerank,
        config=checkpoint_config(rerank),
        local_files_only=True,
        trust_remote_code=True,
        dtype=dtype,
        use_safetensors=True,
        output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError("Incomplete Jina weights")
    ranker._tokenizer = AutoTokenizer.from_pretrained(
        rerank, local_files_only=True, trust_remote_code=False
    )
    return ranker.eval().to(device)


class Runtime:
    def __init__(self, root, model_id):
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "mps" else torch.float32
        self.cache = Path(root) / "embeddings" / model_id
        self.cache.mkdir(parents=True, exist_ok=True)
        embed = Path(root) / "models/embed"
        rerank = Path(root) / "models/rerank"
        self.tokenizer = AutoTokenizer.from_pretrained(embed, local_files_only=True)
        config = checkpoint_config(embed)
        config.vision_config = config.audio_config = None
        self.encoder = (
            AutoModel.from_pretrained(
                embed,
                config=config,
                dtype=dtype,
                local_files_only=True,
                use_safetensors=True,
            )
            .eval()
            .to(self.device)
        )
        self.ranker = load_ranker(rerank, dtype, self.device)

    @torch.inference_mode()
    def encode(self, texts):
        batch = self.tokenizer(texts, padding=True, return_tensors="pt").to(self.device)
        if batch.input_ids.size(1) > 8192:
            raise ValueError("Text exceeds EmbeddingGemma context")
        hidden = self.encoder(**batch).last_hidden_state.float()
        mask = batch.attention_mask.unsqueeze(-1)
        mean = (hidden * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(mean, dim=-1).cpu().numpy()

    def documents(self, passages):
        """Reuse only identical, ordered document batches across disposable clusters."""
        texts = [f"title: {path} | text: {text}" for path, text in passages]
        key = hashlib.sha256(json.dumps(texts).encode()).hexdigest()
        path = self.cache / f"{key}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False).tolist()
        vectors = np.empty((len(texts), 768), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(order), 32):
            batch = order[start : start + 32]
            vectors[batch] = self.encode([texts[i] for i in batch])
        if not np.isfinite(vectors).all():
            raise ValueError("Invalid document embeddings")
        np.save(path, vectors, allow_pickle=False)
        return vectors.tolist()

    def query(self, text):
        return self.encode([f"task: search result | query: {text}"])[0].tolist()

    @torch.inference_mode()
    def rerank(self, query, texts):
        validate_ranking(query, texts)
        # Jina's public method returns sorted items. Restore the caller's ID order.
        ranked = self.ranker.rerank(query, texts)
        if sorted(item["index"] for item in ranked) != list(range(len(texts))):
            raise ValueError("Incomplete reranker output")
        return [
            float(item["relevance_score"])
            for item in sorted(ranked, key=lambda r: r["index"])
        ]
