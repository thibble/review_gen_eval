"""Embedding similarity evaluator: compare reviews via cosine similarity."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from openai import OpenAI

from data.schema import GeneratedReview, Paper
from evaluation.base import AbstractEvaluator, EvaluationResult

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def text_hash(text: str) -> str:
    """Create a short hash for cache key."""
    return hashlib.md5(text.encode()).hexdigest()[:12]


class EmbeddingCache:
    """Simple disk cache for embeddings."""

    def __init__(self, cache_dir: Path, model: str):
        self.cache_dir = cache_dir / "embeddings" / model.replace("/", "_")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model = model

    def get(self, text: str) -> np.ndarray | None:
        """Get cached embedding or None."""
        path = self.cache_dir / f"{text_hash(text)}.npy"
        if path.exists():
            return np.load(path)
        return None

    def set(self, text: str, embedding: np.ndarray) -> None:
        """Cache an embedding."""
        path = self.cache_dir / f"{text_hash(text)}.npy"
        np.save(path, embedding)

    def get_many(self, texts: list[str]) -> tuple[list[np.ndarray | None], list[int]]:
        """Get cached embeddings, return (results, missing_indices)."""
        results = []
        missing = []
        for i, text in enumerate(texts):
            emb = self.get(text)
            results.append(emb)
            if emb is None:
                missing.append(i)
        return results, missing


def get_embeddings_batch(
    texts: list[str],
    model: str = "text-embedding-3-small",
    cache: EmbeddingCache | None = None,
) -> list[np.ndarray]:
    """Batch embed texts using OpenAI API with optional caching.

    Args:
        texts: List of texts to embed
        model: OpenAI embedding model
        cache: Optional cache for embeddings

    Returns:
        List of embedding vectors
    """
    if not texts:
        return []

    # Check cache first
    if cache:
        cached, missing_indices = cache.get_many(texts)
        if not missing_indices:
            return cached  # All cached
        texts_to_embed = [texts[i] for i in missing_indices]
    else:
        cached = [None] * len(texts)
        missing_indices = list(range(len(texts)))
        texts_to_embed = texts

    # Call OpenAI API in batches to avoid token limits
    client = OpenAI()
    batch_size = 100  # Process 100 texts at a time
    new_embeddings = []
    
    for i in range(0, len(texts_to_embed), batch_size):
        batch = texts_to_embed[i:i + batch_size]
        response = client.embeddings.create(input=batch, model=model)
        new_embeddings.extend([np.array(e.embedding) for e in response.data])

    # Map results back
    for i, emb in zip(missing_indices, new_embeddings):
        cached[i] = emb
        if cache:
            cache.set(texts[i], emb)

    return cached


class EmbeddingSimilarityEvaluator(AbstractEvaluator):
    """Evaluates reviews by embedding similarity to reference reviews."""

    name = "embedding_similarity"

    def __init__(
        self,
        reference_type: Literal["human", "human_styled"] = "human",
        embedding_model: str = "text-embedding-3-small",
        output_dir: Path | None = None,
        save_embeddings: bool = True,
    ):
        """Initialize evaluator.

        Args:
            reference_type: Compare against "human" or "human_styled" reviews
            embedding_model: OpenAI embedding model to use
            output_dir: Directory to save results and cache embeddings
            save_embeddings: Whether to cache embeddings to disk
        """
        self.reference_type = reference_type
        self.embedding_model = embedding_model
        self.output_dir = Path(output_dir) if output_dir else None
        self.save_embeddings = save_embeddings
        self._cache: EmbeddingCache | None = None

        if self.output_dir and self.save_embeddings:
            self._cache = EmbeddingCache(self.output_dir, embedding_model)

    def evaluate(
        self, papers: list[Paper], generated_reviews: dict[str, list[GeneratedReview]]
    ) -> EvaluationResult:
        """Compute embedding similarity between generated and reference reviews.

        Args:
            papers: Papers with human reviews
            generated_reviews: Strategy name -> list of generated reviews

        Returns:
            EvaluationResult with similarity scores per strategy
        """
        papers_by_id = {p.id: p for p in papers}

        # Build reference texts lookup
        reference_texts = self._get_reference_texts(papers, generated_reviews)
        if not reference_texts:
            logger.warning(f"No reference texts found for {self.reference_type}")
            return EvaluationResult(
                method=f"{self.name}_{self.reference_type}",
                config={"reference_type": self.reference_type, "embedding_model": self.embedding_model},
                metrics={"per_strategy": {}},
                per_paper_results=[],
            )

        # Collect all (strategy, paper_id, generated_text, reference_text) pairs
        pairs = []
        for strategy, reviews in generated_reviews.items():
            # Skip human_styled when comparing to human_styled (trivial comparison)
            if strategy == "human_styled" and self.reference_type == "human_styled":
                continue
            for review in reviews:
                ref_text = reference_texts.get(review.paper_id)
                if ref_text:
                    pairs.append({
                        "strategy": strategy,
                        "paper_id": review.paper_id,
                        "gen_text": review.review_text,
                        "ref_text": ref_text,
                    })

        if not pairs:
            logger.warning("No valid pairs for embedding comparison")
            return EvaluationResult(
                method=f"{self.name}_{self.reference_type}",
                config={"reference_type": self.reference_type, "embedding_model": self.embedding_model},
                metrics={"per_strategy": {}},
                per_paper_results=[],
            )

        # Collect unique texts to embed
        all_texts = []
        text_to_idx = {}
        for p in pairs:
            for text in [p["gen_text"], p["ref_text"]]:
                if text not in text_to_idx:
                    text_to_idx[text] = len(all_texts)
                    all_texts.append(text)

        logger.info(f"Embedding {len(all_texts)} unique texts for {self.reference_type} comparison")

        # Batch embed all texts
        embeddings = get_embeddings_batch(all_texts, self.embedding_model, self._cache)

        # Compute similarities
        results = []
        for p in pairs:
            gen_emb = embeddings[text_to_idx[p["gen_text"]]]
            ref_emb = embeddings[text_to_idx[p["ref_text"]]]
            sim = cosine_similarity(gen_emb, ref_emb)
            results.append({
                "paper_id": p["paper_id"],
                "strategy": p["strategy"],
                "similarity": round(sim, 4),
            })

        # Aggregate by strategy
        metrics = self._compute_metrics(results)

        # Save detailed results to disk
        if self.output_dir:
            self._save_results(results, metrics)

        return EvaluationResult(
            method=f"{self.name}_{self.reference_type}",
            config={"reference_type": self.reference_type, "embedding_model": self.embedding_model},
            metrics=metrics,
            per_paper_results=results,
        )

    def _get_reference_texts(
        self, papers: list[Paper], generated_reviews: dict[str, list[GeneratedReview]]
    ) -> dict[str, str]:
        """Get reference texts by paper_id.

        Args:
            papers: Papers with human reviews
            generated_reviews: Generated reviews (for human_styled lookup)

        Returns:
            Dict mapping paper_id to reference text
        """
        if self.reference_type == "human":
            return {p.id: p.reviews[0].review_text for p in papers if p.reviews}

        elif self.reference_type == "human_styled":
            styled_reviews = generated_reviews.get("human_styled", [])
            return {r.paper_id: r.review_text for r in styled_reviews}

        return {}

    def _compute_metrics(self, results: list[dict]) -> dict:
        """Compute aggregate metrics from results."""
        by_strategy: dict[str, list[float]] = defaultdict(list)
        for r in results:
            by_strategy[r["strategy"]].append(r["similarity"])

        per_strategy = {}
        for strategy, sims in by_strategy.items():
            per_strategy[strategy] = {
                "mean": round(float(np.mean(sims)), 4),
                "std": round(float(np.std(sims)), 4),
                "min": round(float(min(sims)), 4),
                "max": round(float(max(sims)), 4),
                "n": len(sims),
            }

        return {"per_strategy": per_strategy}

    def _save_results(self, results: list[dict], metrics: dict) -> None:
        """Save detailed results to disk."""
        results_dir = self.output_dir / f"embedding_similarity_{self.reference_type}"
        results_dir.mkdir(parents=True, exist_ok=True)

        # Save per-paper results
        with open(results_dir / "results.json", "w") as f:
            json.dump({"metrics": metrics, "per_paper": results}, f, indent=2)

        logger.info(f"Saved embedding similarity results to {results_dir}")
