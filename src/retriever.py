from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi


DEFAULT_DATA_PATH = Path("data/processed/jobs_clean.csv")
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[+#.-][a-z0-9]+)*", re.IGNORECASE)


def tokenize(text: str):
    """Small, dependency-light tokenizer used by the BM25 index."""
    return TOKEN_PATTERN.findall(str(text).lower())


class InternshipSearchEngine:
    """BM25 and Sentence-BERT retrieval over the processed internship CSV."""

    def __init__(
        self,
        data_path: str | Path = DEFAULT_DATA_PATH,
        model_name: str = DEFAULT_MODEL_NAME,
        embedding_path: str | Path = "data/processed/semantic_embeddings.npy",
    ):
        self.data_path = Path(data_path)
        self.model_name = model_name
        self.embedding_path = Path(embedding_path)

        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Processed dataset not found: {self.data_path.resolve()}. "
                "Run: python src/preprocess_data.py"
            )

        self.df = pd.read_csv(self.data_path, low_memory=False).fillna("")
        if self.df.empty:
            raise ValueError("The processed internship dataset is empty.")

        if "search_text" not in self.df.columns:
            description_col = (
                "description_clean"
                if "description_clean" in self.df.columns
                else "description"
            )
            parts = [
                self.df.get("title", pd.Series("", index=self.df.index)).astype(str),
                self.df.get("category", pd.Series("", index=self.df.index)).astype(str),
                self.df.get("company", pd.Series("", index=self.df.index)).astype(str),
                self.df.get("location", pd.Series("", index=self.df.index)).astype(str),
                self.df.get(description_col, pd.Series("", index=self.df.index)).astype(str),
            ]
            self.df["search_text"] = parts[0]
            for part in parts[1:]:
                self.df["search_text"] += " " + part

        self.df["search_text"] = self.df["search_text"].astype(str)
        self.df = self.df.reset_index(drop=True)
        self.df["job_id"] = self.df.index.astype(str)

        self._corpus_tokens = [tokenize(text) for text in self.df["search_text"]]
        self._bm25 = BM25Okapi(self._corpus_tokens)

        self._model = None
        self._embeddings = None

    def _dataset_fingerprint(self) -> str:
        digest = hashlib.sha256()
        for text in self.df["search_text"]:
            digest.update(text.encode("utf-8", errors="ignore"))
            digest.update(b"\n")
        digest.update(self.model_name.encode("utf-8"))
        return digest.hexdigest()

    def _load_semantic_index(self):
        if self._embeddings is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Sentence-Transformers is not installed. Run "
                "'pip install sentence-transformers'."
            ) from exc

        # The model is required to encode each incoming query even when
        # precomputed corpus embeddings are loaded from disk.
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)

        metadata_path = self.embedding_path.with_suffix(".json")
        fingerprint = self._dataset_fingerprint()

        if self.embedding_path.exists() and metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                cached = np.load(self.embedding_path)
                if (
                    metadata.get("fingerprint") == fingerprint
                    and cached.shape[0] == len(self.df)
                ):
                    self._embeddings = cached.astype(np.float32, copy=False)
            except (OSError, ValueError, json.JSONDecodeError):
                self._embeddings = None

        if self._embeddings is not None:
            return

        texts = self.df["search_text"].tolist()
        self._embeddings = self._model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        self.embedding_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.embedding_path, self._embeddings)
        metadata_path.write_text(
            json.dumps(
                {
                    "model_name": self.model_name,
                    "fingerprint": fingerprint,
                    "rows": len(self.df),
                    "embedding_dimension": int(self._embeddings.shape[1]),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def warm_up(self, method: str = "BM25"):
        """Load model/index before measuring query latency."""
        if method == "Sentence-BERT":
            self._load_semantic_index()

    def search(
        self,
        query: str,
        method: str = "BM25",
        top_k: int = 10,
        filters: Optional[Dict[str, str]] = None,
    ):
        query = str(query).strip()
        if not query:
            raise ValueError("Search query cannot be empty.")

        method = method.strip()
        if method not in {"BM25", "Sentence-BERT"}:
            raise ValueError("method must be 'BM25' or 'Sentence-BERT'.")

        top_k = max(1, min(int(top_k), 100))
        started = time.perf_counter()

        if method == "BM25":
            scores = np.asarray(self._bm25.get_scores(tokenize(query)), dtype=np.float32)
        else:
            self._load_semantic_index()
            query_vector = self._model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
            )[0].astype(np.float32)
            scores = self._embeddings @ query_vector

        eligible = np.ones(len(self.df), dtype=bool)
        for column, value in (filters or {}).items():
            value = str(value).strip()
            if value and value != "All" and column in self.df.columns:
                eligible &= self.df[column].astype(str).str.casefold().to_numpy() == value.casefold()

        candidate_indices = np.flatnonzero(eligible)
        if len(candidate_indices) == 0:
            result = self.df.iloc[0:0].copy()
            result["score"] = pd.Series(dtype=float)
            elapsed_ms = (time.perf_counter() - started) * 1000
            return result, elapsed_ms

        ranked_local = np.argsort(scores[candidate_indices])[::-1][:top_k]
        ranked_indices = candidate_indices[ranked_local]

        result = self.df.iloc[ranked_indices].copy()
        result["score"] = scores[ranked_indices]
        result["rank"] = np.arange(1, len(result) + 1)
        elapsed_ms = (time.perf_counter() - started) * 1000
        return result.reset_index(drop=True), elapsed_ms
