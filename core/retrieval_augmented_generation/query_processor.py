import json, base64, re
from langchain_ollama import OllamaLLM
from typing import Dict, Tuple, List, Any
from core.config import OLLAMA_BASE_URL, client_timeout
from core.retrieval_augmented_generation.llm_client import (
    extract_weighted_keywords,
    extract_keywords_from_description,
)

# Prompts for the VLM, by task. The app uses "diagnosis"; the AgriBench photo benchmark uses "land_cover".
VLM_PROMPTS = {
    "diagnosis": (
        "You are an expert agricultural diagnostician. "
        "Describe what you see in this image in 2-3 sentences. "
        "Focus on: the type of crop or plant visible, any signs of disease "
        "(spots, discoloration, wilting, lesions), pest damage, nutrient "
        "deficiency symptoms, and the overall health of the plant. "
        "Be specific about colors, patterns, and affected plant parts. "
        "Respond strictly in English."
    ),
    "land_cover": (
        "You are an expert land cover and agriculture surveyor. "
        "Describe ONLY what you see in this image in 2-3 sentences. "
        "Focus on: dominant vegetation type, land cover, crop type if visible, "
        "terrain features, and approximate coverage percentages. "
        "Do NOT guess names of specific options or categories. "
        "Do NOT say 'the correct answer is' or try to pick from a list. "
        "Respond strictly in English."
    ),
}

# Keyword-extraction prompts (llm_client), by task.
# "farmer_question": crops, diseases, symptoms. "land_cover": land-cover terms and listed options.
KEYWORD_EXTRACTORS = {
    "farmer_question": extract_weighted_keywords,
    "land_cover": extract_keywords_from_description,
}


def parse_keywords(raw_res: Any) -> Dict[str, float]:
    """Turns the keyword LLM's output (dict, JSON string or ```json block) into {term: weight}."""
    weighted_phrases = {}
    try:
        if isinstance(raw_res, str):
            match = re.search(r'```(?:json)?\s*([\s\S]*?)```', raw_res, re.IGNORECASE)
            raw_res = json.loads(match.group(1) if match else raw_res)
        for item in raw_res.get("keywords", []):
            term = item.get("term", "")
            if term:
                weighted_phrases[term] = float(item.get("weight", 0.5))
    except Exception as e:
        print(f"Greska pri parsiranje na klucni zborovi: {e}")
    return weighted_phrases


def build_full_context(original_query: str, img_desc: str = "") -> str:
    """The query text the rest of the pipeline (keywords, HyDE, retrieval) works with."""
    if img_desc:
        return f"Прашање: {original_query}\nКонтекст од слика: {img_desc}"
    return original_query


class QueryProcessor:
    def __init__(self, llm_model: str = "llama3", vlm_model: str = "llava", base_url: str = None):
        url = base_url if base_url else OLLAMA_BASE_URL
        self.vlm = OllamaLLM(model=vlm_model, temperature=0.1, base_url=url, **client_timeout())


    def encode_image(self, image_path:str ) -> str:
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode("utf-8")

        except Exception as e:
            print(f"Greska ima so patekata {image_path}, error: {e}")

    def describe_image(self, image_path: str, task: str = "land_cover") -> str:
        return self.process_image(image_path, prompt=VLM_PROMPTS[task])


    def process_image(self, image_path:str, prompt: str) -> str:
        img_base64 = self.encode_image(image_path)

        if not img_base64:
            return ""

        if not prompt:
            prompt = (
                "You are an expert land cover surveyor for the LUCAS dataset. "
                "Your task is to describe the DOMINANT land cover and land use in this image. "
                "Focus ONLY on the macro-picture (what covers over 70% of the area). "
                "Ignore isolated elements, small weeds, or background objects. "
                "Do NOT attempt to diagnose plant diseases, pests, or deficiencies. "
                "Respond strictly in English."
            )

        vlm_with_img = self.vlm.bind(images=[img_base64])
        description = vlm_with_img.invoke(prompt)

        print(f"Vlm context: {description.strip()}")

        return description.strip()


    def process(
        self,
        original_query: str,
        img_path: str = None,
        vlm_task: str = "diagnosis",
        keyword_task: str = "land_cover",
        img_desc: str = None,
        keyword_extra: str = None,
        raise_errors: bool = False,
    ) -> Tuple[str, str, Dict[str, float]]:
        """Phase 1 of the pipeline: image description (if any) + weighted MK keywords.

        Used by the app and by every benchmark. The defaults are the app's behaviour.
        - vlm_task / keyword_task: which prompt to use (see VLM_PROMPTS, KEYWORD_EXTRACTORS).
        - img_desc: an already-computed description (e.g. from a benchmark cache); skips the VLM.
        - keyword_extra: extra text for keyword extraction only (e.g. the MCQ answer options).
        - raise_errors: re-raise a failed keyword call instead of returning no keywords
          (benchmarks, so a failed call is retried instead of being cached as a result).
        Returns (full_context, img_desc, weighted_phrases).
        """
        if img_desc is None:
            img_desc = self.process_image(img_path, prompt=VLM_PROMPTS[vlm_task]) if img_path else ""
        full_context = build_full_context(original_query, img_desc)

        keyword_input = f"{full_context}\n{keyword_extra}" if keyword_extra else full_context
        print("Rekonstrukcija na prasanjeto preku llm_client")
        try:
            raw_res = KEYWORD_EXTRACTORS[keyword_task](keyword_input)
        except Exception as e:
            if raise_errors:
                raise
            print(f"Greska pri rekonstrukcija {e}")
            raw_res = {}
        weighted_phrases = parse_keywords(raw_res)

        return full_context, img_desc, weighted_phrases

    # def process(self, original_query:str, img_path: str = None) -> Tuple[str, str, Dict[str, float]]:
    #
    #     img_desc = ""
    #     full_context = original_query
    #     weighted_phrases = {}
    #
    #     # if img_path:
    #     #     img_desc = self.process_image(img_path)
    #     #     full_context = f"Прашање: {original_query}\nКонтекст од слика: {img_desc}"
    #
    #     print("Rekonstrukcija na prasanjeto preku llm_client")
    #
    #     try:
    #         raw_res = extract_weighted_keywords(full_context)
    #         if isinstance(raw_res, str):
    #             print(f"raw res {raw_res}")
    #
    #             match = re.search(r'```(?:json)?\s*([\s\S]*?)```', raw_res, re.IGNORECASE)
    #             if match:
    #                 raw_res = json.loads(match.group(1))
    #             else:
    #                 raw_res = json.loads(raw_res)
    #
    #         for item in raw_res.get("keywords", []):
    #             term = item.get("term", "")
    #             weight = float(item.get('weight', 0.5))
    #             if term:
    #                 weighted_phrases[term] = weight
    #
    #     except Exception as e:
    #         print(f"Greska pri rekonstrukcija {e}")
    #         weighted_phrases = {}
    #
    #     if img_path:
    #     #     vlm_prompt = f"""You are an expert land cover surveyor for the LUCAS dataset.
    #     # Your task is to identify the DOMINANT land cover and land use in this image.
    #     # Focus ONLY on the macro-picture (over 70% of the area). Ignore isolated elements, small weeds, or unnoticeable details.
    #     # Do NOT attempt to diagnose plant diseases, pests, or deficiencies.
    #     # Respond strictly in English.
    #     #
    #     # Question and Options:
    #     # {original_query}
    #     #
    #     # Based ONLY on the visual evidence, which option is correct and why?"""
    #         vlm_prompt = f"""You are an expert land cover surveyor for the LUCAS dataset.
    #         Your task is to identify the DOMINANT land cover in this image (covering >70% of the area).
    #
    #         Question and Options:
    #         {original_query}
    #
    #         Instructions:
    #         1. Choose the single most likely option from the provided list.
    #         2. Provide a short, direct visual justification for your choice.
    #         3. If you are unsure, FORCE yourself to make the most logical educated guess.
    #         4. Do NOT say you need more information or that you are unsure.
    #         5. Do NOT attempt to diagnose diseases, pests, or plant health deficiencies.
    #         6. Respond strictly in English.
    #         """
    #
    #         img_desc = self.process_image(img_path, prompt=vlm_prompt)
    #
    #     if img_desc:
    #         full_context = f"Prasanje: {original_query}\nKontekst od slika: {img_desc}"
    #
    #     return full_context, img_desc, weighted_phrases




