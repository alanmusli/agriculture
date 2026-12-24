import os, re
import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from langchain_ollama import OllamaEmbeddings
try:
    from langchain_postgres import PGVector
except ImportError:
    from langchain_community.vectorstores import PGVector
from langchain_ollama import OllamaLLM
from rank_bm25 import BM25, BM25Okapi

from core.config import DATABASE_URL, COLLECTION_NAME, LLM_MODEL, EMBEDDING_MODEL, OLLAMA_BASE_URL, llm_options


class Retriever:
    def __init__(self, llm_model: str = None, top_k: int = 5, base_url: str = None):
        self.top_k = top_k
        self.base_url = base_url if base_url else OLLAMA_BASE_URL
        self.embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=self.base_url)
        active_llm = llm_model if llm_model is not None else LLM_MODEL
        # Used only for the HyDE draft (50-80 words asked).
        self.llm = OllamaLLM(model=active_llm, temperature=0.2, num_ctx=3072, num_predict=512,
                             base_url=self.base_url, **llm_options())
        self.vector_store = PGVector(
            embeddings=self.embeddings,
            collection_name=COLLECTION_NAME,
            connection=DATABASE_URL,
            use_jsonb=True
        )

    def generate_hyde(self, query: str, raise_errors: bool = False) -> str:
        """HyDE draft answer. On failure the app falls back to the query itself; benchmarks pass
        raise_errors=True so a failed call is retried instead of being cached as a result."""
        prompt = f"""Упатство: Напиши краток, стручен опис (50-80 зборови) кој директно одговара на прашањето.
Користи стручна земјоделска терминологија како за учебник. Не измислувај непотврдени податоци.
Прашање: "{query}"
Опис:"""

        try:
            hyde_doc = self.llm.invoke(prompt).strip()
            hyde_doc = re.sub(r'<think>.*?</think>', '', hyde_doc, flags=re.DOTALL).strip()
            print(f"[HYDE] Uspesno generiran dokument: {hyde_doc[:120]}")
            return hyde_doc
        except Exception as e:
            if raise_errors:
                raise
            print(f"Ne uspesno generiranje na HYDE doc, {e}")

            return query

    # ==========================================
    # Pomosni metodi
    # ==========================================

    # Path 4: Sovpagjanje na keywords od metadata na doc
    def keyword_score(self, document, weighted_phrases: Dict[str, float]) -> float:
        score = 0.0
        doc_keywords = document.metadata.get('keywords', [])

        if not weighted_phrases or not doc_keywords:
            return score

        for search_term, search_weight in weighted_phrases.items():
            for doc_term, doc_term_score in doc_keywords.items():
                if search_term.lower() in doc_term.lower() or doc_term.lower() in search_term.lower():
                    score += (search_weight * doc_term_score)

        return score

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r'\b\w+\b', text.lower())

    def relevance_scores(self, query: str, docs: List) -> List[float]:
        """Cosine similarity (bge-m3) between the query and each document.

        RRF/BM25 scores only say how documents rank against each other; this gives an
        absolute relevance value that can be compared with a fixed threshold (relevance gate).
        """
        if not docs:
            return []
        q_vec = np.asarray(self.embeddings.embed_query(query), dtype=float)
        d_vecs = np.asarray(self.embeddings.embed_documents([doc.page_content for doc in docs]), dtype=float)
        norms = np.linalg.norm(d_vecs, axis=1) * np.linalg.norm(q_vec)
        sims = (d_vecs @ q_vec) / np.where(norms == 0, 1.0, norms)
        return sims.tolist()

    # def reciprocal_rank_fusion(self, ranked_lists: List[List], k: int = 60) -> List[Tuple[float, Any]]:
    #     """
    #     Фаза 3: RRF Фузија.
    #     Спојува рангирани листи од повеќе патеки користејќи Reciprocal Rank Fusion.
    #
    #     Formula: RRF(d) = Σ 1/(k + rank_i) za sekoja pateka kade d se pojavuva.
    #     k=60 е standardna vrednost za izednacuvanje.
    #     """
    #     rrf_scores = {}  # page_content -> {"doc": Document, "score": float}
    #     for ranked_list in ranked_lists:
    #         for rank, item in enumerate(ranked_list, start=1):
    #             # Obrabotka na razlicni formati:
    #             # similarity_search_with_score vrakja (Document, distance)
    #             # metadata_scored_docs vrakja (score, Document)
    #             if isinstance(item, tuple) and len(item) == 2:
    #                 # Proveri dali prviot element е dokument ili broj
    #                 if hasattr(item[0], 'page_content'):
    #                     doc = item[0]  # (Document, distance) format
    #                 else:
    #                     doc = item[1]  # (score, Document) format
    #             else:
    #                 continue
    #             content = doc.page_content
    #             if content not in rrf_scores:
    #                 rrf_scores[content] = {"doc": doc, "score": 0.0}
    #             rrf_scores[content]["score"] += 1.0 / (k + rank)
    #     # Konvertiraj vo lista i podredi vo opagjacki redosled
    #     candidates = [(data["score"], data["doc"]) for data in rrf_scores.values()]
    #     candidates.sort(key=lambda x: x[0], reverse=True)
    #     return candidates

    def reciprocal_rank_fusion(
        self,
        ranked_lists: List[List],
        k: int = 60,
        weights: List[float] = None
    ) -> List[Tuple[float, Any]]:
        """
        Фаза 3: Weighted RRF Фузија.
        Formula: RRF(d) = Σ w_i / (k + rank_i)
        """
        rrf_scores = {}
        for list_idx, ranked_list in enumerate(ranked_lists):
            w = weights[list_idx] if weights and list_idx < len(weights) else 1.0
            for rank, item in enumerate(ranked_list, start=1):
                if isinstance(item, tuple) and len(item) == 2:
                    if hasattr(item[0], 'page_content'):
                        doc = item[0]
                    else:
                        doc = item[1]
                else:
                    continue
                content = doc.page_content
                if content not in rrf_scores:
                    rrf_scores[content] = {"doc": doc, "score": 0.0}
                rrf_scores[content]["score"] += w / (k + rank)

        candidates = [(data["score"], data["doc"]) for data in rrf_scores.values()]
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates

    def retrieve(
        self,
        original_query: str,
        weighted_phrase: Dict[str, float] = None,
        pregenerated_hyde: str = None,
        use_dense: bool = True,
        use_hyde: bool = True,
        use_keyword: bool = True,
        use_metadata: bool = True,
        use_bm25: bool = True,
        top_k: int = None
    ) -> List[Tuple]:
        k = top_k if top_k is not None else self.top_k
        candidate_limit = k * 3
        active_lists = []
        active_weights = []

        # ==========================================
        # Faza 2: Cetirikrako prebaruvanje (4 Paths)
        # ==========================================

        # Path 1: Query Vector Search (bge-m3)
        if use_dense:
            path1_results = self.vector_store.similarity_search_with_score(original_query, k=candidate_limit)
            if path1_results:
                active_lists.append(path1_results)
                active_weights.append(1.0)
        else:
            path1_results = []

        # Path 2: HyDE Vector Search (bge-m3)
        if use_hyde:
            hyde = pregenerated_hyde if pregenerated_hyde else self.generate_hyde(original_query)
            path2_results = self.vector_store.similarity_search_with_score(hyde, k=candidate_limit)
            if path2_results:
                active_lists.append(path2_results)
                active_weights.append(0.5)
        else:
            path2_results = []

        # Path 3: MK Keywords Vector Search (bge-m3)
        if use_keyword and weighted_phrase:
            keyword_query = " ".join(weighted_phrase.keys())
            if keyword_query.strip():
                path3_results = self.vector_store.similarity_search_with_score(keyword_query, k=candidate_limit)
                if path3_results:
                    active_lists.append(path3_results)
                    active_weights.append(0.8)
            else:
                path3_results = []
        else:
            path3_results = []

        # Path 4: Keyword / JSONB Metadata Score
        if use_metadata and weighted_phrase:
            all_unique_docs = {}
            for results in [path1_results, path2_results, path3_results]:
                for item in results:
                    doc = item[0]
                    all_unique_docs[doc.page_content] = doc

            path4_results = []
            for doc in all_unique_docs.values():
                score = self.keyword_score(doc, weighted_phrase)
                if score > 0.0:
                    path4_results.append((score, doc))


            path4_results.sort(key=lambda x: x[0], reverse=True)
            if path4_results:
                active_lists.append(path4_results)
                active_weights.append(0.6)
        else:
            path4_results = []

        if not active_lists:
            return []

        rrf_candidates = self.reciprocal_rank_fusion(active_lists, weights=active_weights)

        if not rrf_candidates:
            return []

        candidate_pool = rrf_candidates[:k * 2]

        # ==========================================
        # Faza 3.5: BM25 Re-rankiranje (opcionalno)
        # ==========================================
        if use_bm25:
            corpus = [self._tokenize(doc.page_content) for _, doc in candidate_pool]
            bm25 = BM25Okapi(corpus)
            tokenized_query = self._tokenize(original_query)
            bm25_scores = bm25.get_scores(tokenized_query)

            max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1.0

            final_ranked_docs = []
            for idx, (rrf_score, doc) in enumerate(candidate_pool):
                bm25_norm = bm25_scores[idx] / max_bm25
                final_score = rrf_score * (1.0 + 0.4 * bm25_norm)
                final_ranked_docs.append((final_score, doc))

            final_ranked_docs.sort(key=lambda x: x[0], reverse=True)
        else:
            final_ranked_docs = candidate_pool

        return final_ranked_docs[:k]
