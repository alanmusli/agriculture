"""
Benchmark-only helpers shared by every benchmark script.

The pipeline steps themselves are NOT here: image description and keywords come from
QueryProcessor.process, HyDE and retrieval from Retriever, open-ended answers from
ContextBuilder.generate_final_answer (all in core/retrieval_augmented_generation/).
What lives here is only what the app has no equivalent for: the multiple-choice prompt,
answer-letter parsing, the LLM judge, image lookup and JSON caches.
"""

import os, re, json, time
from typing import Any, Callable, Dict, List, Optional

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BENCH_DIR, "dataset", "1_images")
LETTERS = ["A", "B", "C", "D"]


# ---------------------------------------------------------------- files
def load_json(path: str, default: Any) -> Any:
    """Returns default if the file is missing or empty. An unreadable file raises instead of
    being treated as empty, which would let the next save overwrite everything cached in it."""
    if path and os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError as e:
                raise SystemExit(f"[!] {path} is not valid JSON ({e}). Fix or move it; refusing to overwrite it.")
    return default


def save_json(path: str, data: Any) -> None:
    """Atomic write: an interrupted save (Ctrl-C, dropped session) leaves the previous file intact."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def with_retries(fn: Callable, *args, attempts: int = 3, wait: float = 20, **kwargs):
    """Calls fn, retrying on any exception (e.g. the Ollama server dropping off Tailscale).

    After the last attempt the exception is raised and the run stops. Results are checkpointed,
    so re-running resumes where it stopped; nothing from a failed call is cached or scored.
    """
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if attempt == attempts:
                raise
            print(f"\n    [!] {type(e).__name__}: {str(e)[:120]} - retry {attempt}/{attempts - 1} in {wait:.0f}s")
            time.sleep(wait)


def resolve_image_path(image_name: str) -> Optional[str]:
    """Finds the image in dataset/1_images as given, or with a .jpg/.jpeg/.png extension."""
    if not image_name:
        return None
    p = os.path.join(IMAGES_DIR, image_name)
    if os.path.exists(p):
        return p
    base = os.path.splitext(image_name)[0]
    for ext in (".jpg", ".jpeg", ".png"):
        candidate = os.path.join(IMAGES_DIR, base + ext)
        if os.path.exists(candidate):
            return candidate
    return None


# ---------------------------------------------------------------- model output
def strip_think(text: str) -> str:
    return re.sub(r'<think>.*?</think>', '', text or "", flags=re.DOTALL | re.IGNORECASE).strip()


def has_unclosed_think(text: str) -> bool:
    """True when the model's reasoning was cut off (output limit reached before </think>)."""
    return bool(re.search(r'<think>', text or "", re.IGNORECASE)) and \
        not re.search(r'</think>', text or "", re.IGNORECASE)


# ---------------------------------------------------------------- multiple choice
def format_options(options: List[str], sep: str = "\n") -> str:
    return sep.join(f"{LETTERS[i]}) {opt}" for i, opt in enumerate(options) if i < len(LETTERS))


def build_mcq_prompt(img_desc: str, question: str, options: List[str], context: str = "") -> str:
    """One prompt for every configuration, so RAG vs no-RAG differs only in the context block.
    The context is framed as optional: irrelevant chunks should be ignored, not followed."""
    context_block = ""
    if context:
        context_block = (
            "ДОПОЛНИТЕЛЕН КОНТЕКСТ ОД ПРИРАЧНИЦИ (може да не е релевантен):\n"
            f"{context}\n\n"
            "Користи го контекстот САМО ако директно помага да се одговори на прашањето. "
            "Ако не е поврзан со прашањето, игнорирај го и одговори врз основа на описот на сликата.\n\n"
        )
    return (
        "Ти си експерт за земјоделство и класификација на земјиште. "
        "Одговори на прашањето врз основа на описот на сликата и твоето знаење.\n\n"
        f"ОПИС НА СЛИКАТА:\n{img_desc}\n\n"
        f"{context_block}"
        f"ПРАШАЊЕ: {question}\n"
        f"ОПЦИИ:\n{format_options(options)}\n\n"
        "ИНСТРУКЦИЈА: Твојот одговор мора да содржи САМО ЕДНА БУКВА (A, B, C или D) која е точната опција. "
        "Без никакви дополнителни зборови или објаснувања!"
    )


def extract_answer_letter(raw_response: str) -> str:
    """Returns A-D, or "ERROR" when no answer can be read.

    A reply whose reasoning was cut off is an ERROR: guessing the first letter inside
    unfinished reasoning would score a random letter as the model's answer.
    """
    if has_unclosed_think(raw_response):
        return "ERROR"
    clean = strip_think(raw_response)
    if clean.upper() in LETTERS:
        return clean.upper()
    phrase = re.search(r'(?:correct answer|answer|одговор)(?: should be| is| е)?\s*[:\.]?\s*([A-D])\b',
                       clean, re.IGNORECASE)
    if phrase:
        return phrase.group(1).upper()
    # A standalone capital letter only: upper-casing first would turn the English article "a" into "A".
    standalone = re.search(r'\b([A-D])\b', clean)
    return standalone.group(1) if standalone else "ERROR"


def translate_to_mk(llm, text: str) -> str:
    """Translates the (English) VLM description to Macedonian so it matches the MK knowledge base.

    Returns "" if the model's reasoning was cut off or nothing usable came back; callers then
    fall back to the English description (bge-m3 is multilingual, BM25 is not).
    A failed call raises (wrap in with_retries), so it is never cached as an empty translation.
    """
    prompt = (
        "Преведи го следниот текст на македонски јазик. "
        "Врати го САМО преводот, без објаснувања.\n\n"
        f"Текст:\n{text}\n\nПревод:"
    )
    raw = llm.invoke(prompt)
    if has_unclosed_think(raw):
        return ""
    return strip_think(raw)


# ---------------------------------------------------------------- LLM judge
def judge_answer(judge_llm, scenario: str, gold_advice: List[str], model_answer: str) -> int:
    """Scores an open-ended answer: how many of the gold advice points it contains (0..len).
    A failed judge call raises (wrap in with_retries) instead of scoring the answer 0."""
    points = "\n".join(f"{i}. {p}" for i, p in enumerate(gold_advice, 1))
    n = len(gold_advice)
    judge_prompt = (
        "You are a strict agricultural expert judge. Your task is to evaluate an AI's advice.\n\n"
        f"FARMER SCENARIO:\n{scenario}\n\n"
        f"REQUIRED GOLD ADVICE POINTS:\n{points}\n\n"
        f"AI's GENERATED ANSWER:\n{model_answer}\n\n"
        "INSTRUCTION:\n"
        f"Count exactly how many of the {n} REQUIRED GOLD ADVICE POINTS are clearly present in the AI's GENERATED ANSWER.\n"
        f"Output ONLY the final score in this exact format: SCORE: X (where X is between 0 and {n}).\n"
        "Do not output anything else."
    )
    clean = strip_think(judge_llm.invoke(judge_prompt))
    match = re.search(r'SCORE:\s*(\d+)', clean, re.IGNORECASE) or re.search(r'\d+', clean)
    return min(int(match.group(1) if match.lastindex else match.group()), n) if match else 0
