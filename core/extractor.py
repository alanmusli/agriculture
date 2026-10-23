import os, re, numpy as np
from collections import Counter
from langchain_ollama import OllamaEmbeddings
from typing import List, Set, Dict


class MacedonianExtractor:
    def __init__(self, embedding_cli=None):
        self.embedding_cli = embedding_cli

        self.stopwords = {
            'и', 'а', 'но', 'или', 'да', 'не', 'во', 'на', 'за', 'со', 'од', 'до',
            'по', 'при', 'пред', 'зад', 'над', 'под', 'меѓу', 'низ', 'кон', 'како',
            'што', 'кој', 'која', 'кое', 'кои', 'чиј', 'чија', 'чие', 'се', 'го',
            'ја', 'ги', 'му', 'им', 'ми', 'ти', 'ни', 'ви', 'ме', 'те', 'не', 'ве',
            'ова', 'она', 'тоа', 'овие', 'оние', 'тие', 'сум', 'си', 'е', 'сме',
            'сте', 'бев', 'беше', 'бевме', 'бевте', 'беа', 'ќе', 'би', 'дали',
            'само', 'уште', 'веќе', 'дури', 'туку', 'па', 'затоа', 'дека', 'околу'
        }

    def _tokenize(self, text: str) -> List[str]:
        words = re.findall(r'\b[а-шА-Шa-zA-Z]{2,}\b', text)
        return [w.lower() for w in words]

    def _is_valid_keyword(self, word: str) -> bool:
        if word in self.stopwords:
            return False

        if word.isnumeric():
            return False

        return True

    def build_doc_profile(self, full_txt: str, max_candidates: int = 100, debug: bool = True) -> Dict:
        if debug:
            print("[Faza 1] Analiza na cel dokument kandidati...")

        words = self._tokenize(full_txt)
        valid_words = [word for word in words if self._is_valid_keyword(word)]
        word_freq = Counter(valid_words)

        candidates = [word for word, count in word_freq.most_common(max_candidates)]
        if debug:
            print(f"Pronajdeni {len(candidates)} kandidati: {candidates[:15]}...")

        candidate_embeds = None
        if self.embedding_cli and candidates:
            if debug:
                print(f"Generiranje vektori za kandidati")

            candidate_embeds = self.embedding_cli.embed_documents(candidates)

        return {
            "candidates": candidates,
            "candidate_embeds": candidate_embeds,
        }

    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        v1 = np.array(vec1)
        v2 = np.array(vec2)

        dot_product = np.dot(v1, v2)
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)

        if norm_v1 == 0 or norm_v2 == 0:
            return 0.0

        return dot_product / (norm_v1 * norm_v2)

    def extract_keywords_for_chunk(self, chunk_text: str, doc_profile: Dict, top_k: int = 5, min_score: float = 0.3) -> \
    Dict[str, float]:
        candidates = doc_profile.get("candidates", [])
        candidates_embeds = doc_profile.get("candidate_embeds", [])

        if not candidates or not candidates_embeds or not self.embedding_cli:
            return {}

        chunk_embed = self.embedding_cli.embed_query(chunk_text)

        scored_keywords = []
        for i, word in enumerate(candidates):
            word_embed = candidates_embeds[i]
            score = self.cosine_similarity(chunk_embed, word_embed)

            # ako zborot ne e vo chunkot a e biten, namaluvame tezina
            if word not in chunk_text.lower():
                score = score * 0.8

            if score >= min_score:
                scored_keywords.append((word, score))

        scored_keywords = sorted(scored_keywords, key=lambda x: x[1], reverse=True)
        top_keyw = scored_keywords[:top_k]

        return {w: score for w, score in top_keyw}


if __name__ == "__main__":

    # 1. Глобален документ
    full_document = """
        Сеидба на озими добиточен грашок и граор. Добиточниот грашок и граор се одгледуваат 
        за производство на зелена маса, сено, силажа и сенажа. Предноста на грашокот над 
        граорот е во тоа што дава поголеми приноси на сено.
        Основните обработки на почвата треба да се извршат на длабочина од 30 см.
        Ѓубрењето со фосфор е клучно за приносот.
        """

    chunk_1 = "Добиточниот грашок и граор се одгледуваат за производство на зелена маса и сено."
    chunk_2 = "Основните обработки на почвата се изведуваат на длабочина од 30 см, со додавање на фосфор."

    print("Вчитување на bge-m3 ембедерот...")
    my_embedder = OllamaEmbeddings(model="bge-m3")
    extractor = MacedonianExtractor(embedding_cli=my_embedder)

    print("\n--- Faza 1: Kreiranje profil na dokumentot ---")
    doc_profile = extractor.build_doc_profile(full_document, max_candidates=50)
    print(f"Globalni kandidati: {doc_profile['candidates']}")

    print("\n--- Faza 2: Ekstrakcija za chunk 1 ---")
    print(f"Текст: {chunk_1}")
    keywords_1 = extractor.extract_keywords_for_chunk(chunk_1, doc_profile, top_k=3)
    print(f"Клучни зборови: {keywords_1}")

    print("\n--- Faza 2: Ekstrakcija Chunk 2 ---")
    print(f"Tekst: {chunk_2}")
    keywords_2 = extractor.extract_keywords_for_chunk(chunk_2, doc_profile, top_k=3)
    print(f"Klucni zborovi: {keywords_2}")
