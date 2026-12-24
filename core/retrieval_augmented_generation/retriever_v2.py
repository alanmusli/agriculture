"""
Retriever v2: same interface as Retriever, with the weaknesses found in the path ablation addressed.
The original retriever.py is unchanged, so both can be compared.

  Path 1 (dense)    unchanged: vector search with the question.
  Path 2 (HyDE)     searches with the average of the question and draft vectors, so a wrong draft
                    cannot pull the search away from the question on its own.
  Path 3 (keyword)  real BM25 word search over ALL chunks (was: a second vector search).
  Path 4 (metadata) matches the keywords against the document title and the stored chunk keywords.
  Fusion            weighted Reciprocal Rank Fusion; no extra BM25 multiplier (BM25 is path 3 now).

DEFAULT_WEIGHTS and HYDE_SHARE are untuned starting values. Tune them on separate questions, never
on the scenarios that are reported.
"""

import re
from typing import Dict, List, Tuple

import numpy as np
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sqlalchemy import create_engine, text

from core.config import DATABASE_URL, COLLECTION_NAME
from core.retrieval_augmented_generation.retriever import Retriever

DEFAULT_WEIGHTS = {"dense": 1.0, "hyde": 0.5, "keyword": 0.5, "metadata": 0.3}
HYDE_SHARE = 0.5     # share of the HyDE draft in the path-2 vector
STEM_LENGTH = 6      # crude stemming for Macedonian endings: компирот, компири -> компир


def stems(s: str) -> List[str]:
    return [w[:STEM_LENGTH] for w in re.findall(r"\w+", s.lower()) if len(w) > 2 or w.isdigit()]


class RetrieverV2(Retriever):
    def __init__(self, *args, weights: Dict[str, float] = None, hyde_share: float = HYDE_SHARE, **kwargs):
        super().__init__(*args, **kwargs)
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.hyde_share = hyde_share
        engine = create_engine(DATABASE_URL)
        with engine.connect() as conn:
            rows = conn.execute(text(
                "SELECT e.document, e.cmetadata FROM langchain_pg_embedding e "
                "JOIN langchain_pg_collection c ON e.collection_id = c.uuid "
                "WHERE c.name = :n ORDER BY e.id"), {"n": COLLECTION_NAME}).fetchall()
        engine.dispose()
        if not rows:
            raise RuntimeError(f"Collection '{COLLECTION_NAME}' is empty or missing.")
        self.all_docs = [Document(page_content=d, metadata=m) for d, m in rows]
        self.bm25 = BM25Okapi([stems(d.page_content) for d in self.all_docs])

    def _hyde_vector(self, query: str, hyde: str) -> List[float]:
        q, h = (np.asarray(v, dtype=float) for v in self.embeddings.embed_documents([query, hyde]))
        mixed = (1 - self.hyde_share) * q / np.linalg.norm(q) + self.hyde_share * h / np.linalg.norm(h)
        return mixed.tolist()

    def _bm25_search(self, query: str, phrases: Dict[str, float], limit: int) -> List[Tuple]:
        scores = self.bm25.get_scores(stems(query + " " + " ".join(phrases)))
        order = np.argsort(-scores, kind="stable")[:limit]
        return [(self.all_docs[i], float(scores[i])) for i in order if scores[i] > 0]

    def _metadata_score(self, doc, phrases: Dict[str, float]) -> float:
        title = set(stems(doc.metadata.get("title", "")))
        keywords = {s for k in (doc.metadata.get("keywords") or {}) for s in stems(k)}
        score = 0.0
        for phrase, weight in phrases.items():
            parts = set(stems(phrase))
            if parts:
                score += weight * (len(parts & title) + 0.5 * len(parts & keywords)) / len(parts)
        return score

    def retrieve(self, original_query: str, weighted_phrase: Dict[str, float] = None,
                 pregenerated_hyde: str = None, use_dense: bool = True, use_hyde: bool = True,
                 use_keyword: bool = True, use_metadata: bool = True, use_bm25: bool = True,
                 top_k: int = None) -> List[Tuple]:
        """use_bm25 is accepted for compatibility and ignored: BM25 is path 3 (use_keyword)."""
        k = top_k if top_k is not None else self.top_k
        limit = k * 3
        phrases = weighted_phrase or {}
        paths = {}

        if use_dense:
            paths["dense"] = self.vector_store.similarity_search_with_score(original_query, k=limit)
        if use_hyde:
            hyde = pregenerated_hyde or self.generate_hyde(original_query)
            paths["hyde"] = self.vector_store.similarity_search_with_score_by_vector(
                self._hyde_vector(original_query, hyde), k=limit)
        if use_keyword:
            paths["keyword"] = self._bm25_search(original_query, phrases, limit)
        if use_metadata and phrases:
            pool = {doc.page_content: doc for results in paths.values() for doc, _ in results}
            scored = [(self._metadata_score(doc, phrases), doc) for doc in pool.values()]
            paths["metadata"] = sorted((x for x in scored if x[0] > 0), key=lambda x: x[0], reverse=True)

        paths = {name: results for name, results in paths.items() if results}
        fused = self.reciprocal_rank_fusion(list(paths.values()), weights=[self.weights[n] for n in paths])
        return fused[:k]
