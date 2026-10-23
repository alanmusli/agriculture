"""
Benchmark: VLM + LLM (No RAG)
==============================
Tests the VLM (minicpm-v) + LLM (shennong_agri) combination WITHOUT retrieval.
The VLM describes the image, then shennong_agri answers the MCQ using ONLY:
  - The visual description from the VLM
  - Its own baked-in agricultural knowledge
  - NO documents from PGVector

This isolates the contribution of the RAG pipeline by comparing:
  1. VLM Only          → raw visual ability
  2. VLM + LLM (this)  → what the domain LLM adds on top of vision
  3. Full RAG Pipeline  → the added value of retrieval
"""

import sys, os, json, time, re

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAG_DIR = os.path.join(PROJECT_ROOT, "core", "retrieval_augmented_generation")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, RAG_DIR)

from core.retrieval_augmented_generation.query_processor import QueryProcessor
from langchain_ollama import OllamaLLM

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_FILE = os.path.join(BASE_DIR, "dataset", "AgriBench_MK_Final.json")
IMAGES_DIR = os.path.join(BASE_DIR, "dataset", "1_images")
CACHE_PATH = os.path.join(BASE_DIR, "vlm_cache.json")
RESULTS_PATH = os.path.join(BASE_DIR, "vlm_llm_no_rag_results.json")


def format_prompt_no_rag(img_desc: str, question: str, options: list) -> str:
    """Format prompt for LLM WITHOUT any retrieved context documents."""
    letters = ["A", "B", "C", "D"]
    formatted_options = "\n".join(
        [f"{letters[i]}) {opt}" for i, opt in enumerate(options) if i < len(letters)]
    )

    prompt = (
        "Ти си експерт за земјоделство. Врз основа на описот на сликата и твоето сопствено знаење, одговори на прашањето.\n\n"
        f"ОПИС НА СЛИКАТА:\n{img_desc}\n\n"
        "ЗАБЕЛЕШКА: Немаш пристап до прирачници. Одговори САМО врз основа на описот на сликата и твоето знаење.\n\n"
        f"ПРАШАЊЕ: {question}\n"
        f"ОПЦИИ:\n{formatted_options}\n\n"
        "ИНСТРУКЦИЈА: Твојот одговор мора да содржи САМО ЕДНА БУКВА (A, B, C или D) која е точната опција. Без никакви дополнителни зборови!\n"
        "ЗАБЕЛЕШКА: Доколку сметаш дека ниту една опција не е идеална, избери ја најприближната логична опција."
    )

    return prompt


def format_options_text(options: list) -> str:
    letters = ["A", "B", "C", "D"]
    parts = []
    for idx, opt in enumerate(options):
        if idx < len(letters):
            parts.append(f"{letters[idx]}) {opt}")
    return ", ".join(parts)


def run_benchmark():
    if not os.path.exists(DATASET_FILE):
        print(f"{DATASET_FILE} does not exist")
        return

    with open(DATASET_FILE, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    LIMIT = 50
    active_dataset = dataset[:LIMIT]

    # ==========================================
    # Phase 1: VLM Cache (reuse existing cache from full RAG benchmark)
    # ==========================================
    vlm_cache = {}
    if os.path.exists(CACHE_PATH) and os.path.getsize(CACHE_PATH) > 0:
        with open(CACHE_PATH, 'r', encoding='utf-8') as f:
            vlm_cache = json.load(f)
        print(f"Loaded {len(vlm_cache)} cached VLM descriptions.")

    # Process any missing images
    missing_images = [item for item in active_dataset if item.get("images") not in vlm_cache]
    if missing_images:
        print(f"Processing {len(missing_images)} uncached images with VLM...")
        qp = QueryProcessor(llm_model="shennong_agri", vlm_model="minicpm-v")

        for idx, item in enumerate(missing_images, 1):
            image_name = item.get("images")
            image_path = os.path.join(IMAGES_DIR, image_name)

            if not os.path.exists(image_path):
                jpg_path = os.path.join(IMAGES_DIR, os.path.splitext(image_name)[0] + ".jpg")
                if os.path.exists(jpg_path):
                    image_path = jpg_path
                else:
                    print(f"{image_path} does not exist, skipping.")
                    continue

            print(f"VLM Processing {idx}/{len(missing_images)}: {image_name}...")
            try:
                img_desc = qp.describe_image(image_path)
                vlm_cache[image_name] = {
                    'question_mk': item.get("question_mk"),
                    'img_desc': img_desc,
                    'keywords': {}
                }

                with open(CACHE_PATH, 'w', encoding='utf-8') as f:
                    json.dump(vlm_cache, f, indent=4, ensure_ascii=False)

            except Exception as e:
                print(f"Error processing {image_name}: {e}")

        del qp
        print("VLM removed from memory.")
        time.sleep(2)

    # ==========================================
    # Phase 2: LLM Answering (NO RAG - no retriever, no PGVector)
    # ==========================================
    text_llm = OllamaLLM(
        model="shennong_agri",
        temperature=0.0,
        num_ctx=3072,
        num_predict=1024,
        repeat_penalty=1.2
    )

    # Load existing results for resume capability
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            try:
                benchmark_results = json.load(f)
                print(f"Resuming: {len(benchmark_results)} already processed.")
            except json.JSONDecodeError:
                benchmark_results = []
    else:
        benchmark_results = []

    count_correct = sum(1 for res in benchmark_results if res.get("correct_answer") == res.get("model_answer"))
    processed_images = {res.get("image") for res in benchmark_results if res.get("image")}

    for item in active_dataset:
        image_name = item.get("images")

        if image_name in processed_images:
            continue

        correct_answer = item.get("answer")
        question_mk = item.get("question_mk")
        options_mk = item.get("options_mk")

        current_question_number = len(benchmark_results) + 1
        print(f"\n[{current_question_number}/{LIMIT}] Evaluating VLM+LLM (No RAG): {image_name}...")

        if image_name not in vlm_cache:
            print("  Skipping — not in VLM cache.")
            continue

        cached_data = vlm_cache[image_name]
        img_desc = cached_data["img_desc"]

        start_time = time.time()
        model_response = "ERROR"

        try:
            # Build prompt WITHOUT any retrieved context
            eval_prompt = format_prompt_no_rag(
                img_desc=img_desc,
                question=question_mk,
                options=options_mk
            )

            # Stream the LLM response
            print("  --- MODEL THINKING & ANSWER ---")
            raw_response = ""
            for chunk in text_llm.stream(eval_prompt):
                raw_response += chunk
                print(chunk, end="", flush=True)
            print("\n  -------------------------------")

            # Parse answer
            clean_response = re.sub(r'<think>.*?</think>', '', raw_response, flags=re.DOTALL | re.IGNORECASE).strip()

            if clean_response.upper() in ["A", "B", "C", "D"]:
                model_response = clean_response.upper()
            else:
                phrase_match = re.search(r'(?:correct answer|answer)(?: should be| is)?\s*([A-D])', clean_response,
                                         re.IGNORECASE)
                if phrase_match:
                    model_response = phrase_match.group(1).upper()
                else:
                    backup_match = re.search(r'\b[A-D]\b', clean_response.upper())
                    model_response = backup_match.group(0) if backup_match else "ERROR"

            print(f"  Correct: {correct_answer} | Extracted: {model_response}")

            if model_response == correct_answer:
                count_correct += 1

            current_accuracy = (count_correct / current_question_number) * 100
            print(f"  Accuracy: {count_correct}/{current_question_number} ({current_accuracy:.2f}%)")

        except Exception as e:
            print(f"  Error: {e}")

        benchmark_results.append({
            "image": image_name,
            "correct_answer": correct_answer,
            "model_answer": model_response,
            "time_seconds": round(time.time() - start_time, 2)
        })

        # Save after each question for resume capability
        with open(RESULTS_PATH, 'w', encoding='utf-8') as out_f:
            json.dump(benchmark_results, out_f, indent=4, ensure_ascii=False)

    final_accuracy = (count_correct / LIMIT) * 100
    print(f"\n{'=' * 60}")
    print(f"FINAL VLM + LLM (No RAG) Accuracy: {count_correct}/{LIMIT} ({final_accuracy:.2f}%)")
    print(f"{'=' * 60}")
    print(f"Results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    run_benchmark()