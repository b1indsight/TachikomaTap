"""Pinned, local text inference. No calls to hosted inference or dynamic model downloads."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer


class Runtime:
    def __init__(self, root, model_id):
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "mps" else torch.float32
        self.cache = Path(root) / "embeddings" / model_id
        self.cache.mkdir(parents=True, exist_ok=True)
        embed = Path(root) / "models/embed"
        rerank = Path(root) / "models/rerank"
        self.tokenizer = AutoTokenizer.from_pretrained(embed, local_files_only=True)
        config = AutoConfig.from_pretrained(embed, local_files_only=True)
        config.vision_config = config.audio_config = None
        self.encoder = (
            AutoModel.from_pretrained(
                embed, config=config, dtype=dtype, local_files_only=True
            )
            .eval()
            .to(self.device)
        )
        # Only the reviewed implementation at the pinned revision may execute.
        with (rerank / "modeling.py").open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != (
                "ec6612461b4307eb3bab089e6916c00881b7e6b2e8edfbd56a9ace4560244837"
            ):
                raise ValueError("Unexpected Jina modeling.py")
        self.ranker = (
            AutoModel.from_pretrained(
                rerank, local_files_only=True, trust_remote_code=True, dtype=dtype
            )
            .eval()
            .to(self.device)
        )
        self.ranker._tokenizer = AutoTokenizer.from_pretrained(
            rerank, local_files_only=True
        )

    @torch.inference_mode()
    def encode(self, texts):
        batch = self.tokenizer(texts, padding=True, return_tensors="pt").to(self.device)
        if batch.input_ids.size(1) > 8192:
            raise ValueError("Text exceeds EmbeddingGemma context")
        hidden = self.encoder(**batch).last_hidden_state.float()
        mask = batch.attention_mask.unsqueeze(-1)
        mean = (hidden * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(mean, dim=-1).cpu().numpy()

    def documents(self, title, passages):
        """Reuse only identical, ordered document batches across disposable clusters."""
        texts = [f"title: {title} | text: {text}" for text in passages]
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
        # Jina's public method returns sorted items. Restore the caller's ID order.
        ranked = self.ranker.rerank(query, texts)
        if sorted(item["index"] for item in ranked) != list(range(len(texts))):
            raise ValueError("Incomplete reranker output")
        return [
            float(item["relevance_score"])
            for item in sorted(ranked, key=lambda r: r["index"])
        ]
