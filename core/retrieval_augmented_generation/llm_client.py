from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from typing import List

from core.config import OLLAMA_BASE_URL, llm_options

class KeyWordWeight(BaseModel):
    term: str = Field(description="Klucniot zbor koj ke tezi")
    weight: float = Field(description="Tezina od 0.0 do 1.0")


class ReconstructionOutput(BaseModel):
    keywords:list[KeyWordWeight]

llm = OllamaLLM(
    model="shennong_agri",
    temperature=0.0,
    format="json",
    num_predict=256,
    base_url=OLLAMA_BASE_URL,
    **llm_options(),
)

parser = JsonOutputParser(pydantic_object=ReconstructionOutput)


prompt = PromptTemplate(
    template="""Ти си експерт за земјоделство. Анализирај го следново прашање од земјоделец.
Извлечи ги најважните термини (култури, болести, симптоми, локации) и додели им тежина од 0.0 до 1.0 според нивната важност за дијагнозата.
Игнорирај ги неважните зборови (поздрави, сврзници).

Прашање: {query}

Врати го одговорот ИСКЛУЧИВО во следниот JSON формат:
{format_instructions}
""",
    input_variables=["query"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

reconstruction_chain = prompt | llm | parser

def extract_weighted_keywords(query: str) -> dict:

    return reconstruction_chain.invoke({"query": query})


# ---------------------------------------------------------------------------
# Benchmark: keyword extraction from VLM description + MCQ answer options
# ---------------------------------------------------------------------------

#
# benchmark_prompt = PromptTemplate(
#     template="""You are an agriculture and land cover expert. Analyze the following text which contains
# a visual description of an image and a list of possible land cover categories.
# Extract the most important DOMAIN-SPECIFIC terms (crop names, vegetation types, land cover categories,
# terrain features, tree species) and assign each a weight from 0.0 to 1.0 based on how relevant it is
# for identifying the correct land cover.
# RULES:
# - Extract ONLY concrete agricultural or ecological terms (e.g. "grassland", "vineyard", "coniferous", "wheat", "shrubland")
# - Do NOT extract generic words like "image", "area", "environment", "surface", "land cover"
# - Assign higher weights (0.8-1.0) to terms that directly name a specific crop or vegetation type
# - Assign lower weights (0.4-0.7) to general terrain or feature descriptors
# Text: {query}
# Return the answer EXCLUSIVELY in the following JSON format:
# {format_instructions}
# """,
#     input_variables=["query"],
#     partial_variables={"format_instructions": parser.get_format_instructions()},
# )

# In core/retrieval_augmented_generation/llm_client.py
# You can change the benchmark_prompt to this:

benchmark_prompt = PromptTemplate(
    template="""Ти си експерт за земјоделство и копнена покривка. Анализирај го следниот текст кој содржи
визуелен опис на слика и листа на понудени опции за тип на земјиште.

Извлечи ги најважните конкретни македонски термини (како име на култура, пасиште, шума, лозје, почва, специфични видови дрвја или растенија)
и додели им тежина од 0.0 до 1.0 според важноста за дијагнозата.

ПРАВИЛА:
- Врати ги термините ИСКЛУЧИВО на македонски јазик.
- Извлекувај само КОНКРЕТНИ земјоделски или еколошки термини (на пр. "пасиште", "лозје", "пченица", "иглолисна шума", "гола почва").
- НЕ извлекувај генерички зборови како "слика", "област", "растенија", "средина", "земјиште".
- Додели повисоки тежини (0.8-1.0) за термини кои директно ја опишуваат доминантната култура/покривка.

Текст за анализа: {query}

Врати го одговорот ИСКЛУЧИВО во следниот JSON формат:
{format_instructions}
""",
    input_variables=["query"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

benchmark_chain = benchmark_prompt | llm | parser

def extract_keywords_from_description(text: str) -> dict:
    return benchmark_chain.invoke({"query": text})
