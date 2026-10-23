import sys, os, json, time, re

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAG_DIR = os.path.join(PROJECT_ROOT, "core", "retrieval_augmented_generation")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, RAG_DIR)

from core.retrieval_augmented_generation.query_processor import QueryProcessor
from core.retrieval_augmented_generation.retriever import Retriever
from langchain_ollama import OllamaLLM
from core.retrieval_augmented_generation.llm_client import extract_keywords_from_description


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_FILE = os.path.join(BASE_DIR, "dataset", "AgriBench_MK_Final.json")
IMAGES_DIR = os.path.join(BASE_DIR, "dataset", "1_images")
CACHE_PATH = os.path.join(BASE_DIR, "vlm_cache.json")
RESULTS_PATH = os.path.join(BASE_DIR, "benchmark_results.json")


def format_prompt(img_desc: str, context: str, question: str, options: list) -> str:
    """Gi pakuva prasanjeto i opciite vo ubav prompt za Multiple Choice"""

    letters = ["A", "B", "C", "D"]
    formatted_options = []

    for idx, opt in enumerate(options):
        if idx < len(letters):
            formatted_options.append(f"{letters[idx]}) {opt}")

    options_text = "\n".join(formatted_options)

    # prompt = (
    #     "Ти си експерт за земјоделство. Врз основа на контекстот од прирачниците и описот на сликата, одговори на прашањето.\n\n"
    #     f"ОПИС НА СЛИКАТА:\n{img_desc}\n\n"
    #     f"КОНТЕКСТ ОД ПРИРАЧНИЦИ:\n{context}\n\n"
    #     f"ПРАШАЊЕ: {question}\n"
    #     f"ОПЦИИ:\n{options_text}\n\n"
    #     "ИНСТРУКЦИЈА: Твојот одговор мора да содржи САМО ЕДНА БУКВА (A, B, C или D) која е точната опција. Без никакви дополнителни зборови!"
    # )

    prompt = (
        "Ти си експерт за земјоделство. Врз основа на контекстот од прирачниците и описот на сликата, одговори на прашањето.\n\n"
        f"ОПИС НА СЛИКАТА:\n{img_desc}\n\n"
        f"КОНТЕКСТ ОД ПРИРАЧНИЦИ:\n{context}\n\n"
        f"ПРАШАЊЕ: {question}\n"
        f"ОПЦИИ:\n{options_text}\n\n"
        "ИНСТРУКЦИЈА: Твојот одговор мора да содржи САМО ЕДНА БУКВА (A, B, C или D) која е точната опција. Без никакви дополнителни зборови!\n"
        "ЗАБЕЛЕШКА: Доколку сметаш дека ниту една опција не е идеална, избери ја најприближната логична опција. Внимавај на можни преведувачки грешки во опциите."
    )

    return prompt


def format_options_text(options: list) -> str:
    letters = ["A", "B", "C", "D"]
    parts = []
    for idx, opt in enumerate(options):
        if idx < len(letters):
            parts.append(f"{letters[idx]}) {opt}")
    return ", ".join(parts)

def parse_keywords_result(raw_res) -> dict:
    """Parse the LLM keyword extraction result into a {term: weight} dict."""
    weighted_phrases = {}
    try:
        if isinstance(raw_res, str):
            match = re.search(r'```(?:json)?\s*([\s\S]*?)```', raw_res, re.IGNORECASE)
            if match:
                raw_res = json.loads(match.group(1))
            else:
                raw_res = json.loads(raw_res)
        for item in raw_res.get("keywords", []):
            term = item.get("term", "")
            weight = float(item.get("weight", 0.5))
            if term:
                weighted_phrases[term] = weight
    except Exception as e:
        print(f"Error parsing keywords: {e}")
    return weighted_phrases


def run_benchmark():
    if not os.path.exists(DATASET_FILE):
        print(f"{DATASET_FILE} does not exist")
        return


    with open(DATASET_FILE, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    # LIMIT = (len(dataset) // 2 )
    LIMIT = 50
    #LIMIT = 301

    active_dataset = dataset[:LIMIT]
    vlm_cache = {}
    if os.path.exists(CACHE_PATH) and os.path.getsize(CACHE_PATH) > 0:
        with open(CACHE_PATH, 'r', encoding='utf-8') as f:
            vlm_cache = json.load(f)

        print(f"Loaded {len(vlm_cache)} processed pictures")

    missing_images = [item for item in active_dataset if item.get("images") not in vlm_cache]
    if missing_images:

        print("Initializing Query Processor...")
        qp = QueryProcessor(llm_model="shennong_agri", vlm_model="minicpm-v")
        for idx, item in enumerate(missing_images, 1):
            image_name = item.get("images")
            image_path = os.path.join(IMAGES_DIR, image_name)

            question_mk = item.get("question_mk")
            options_mk = item.get("options_mk", [])

            print(f"Processing {idx}/{LIMIT} question, photo : {image_name}...")

            if not os.path.exists(image_path):
                name_no_ext = os.path.splitext(image_name)[0]
                jpg_path = os.path.join(IMAGES_DIR, name_no_ext + ".jpg")

                if os.path.exists(jpg_path):
                    image_path = jpg_path
                else:
                    print(f"{image_path} does not exist")
                    continue
            print(f"VLM Analysis {idx}/{LIMIT} question, photo : {image_name}...")

            try:
                img_desc = qp.describe_image(image_path)
                options_text = format_options_text(options_mk)

                keyword_input = f"Image description: {img_desc}\nAnswer options: {options_text}"
                raw_keywords = extract_keywords_from_description(keyword_input)
                keywords = parse_keywords_result(raw_keywords)

                # original_q, img_desc, keywords = qp.process(question_mk, img_path=image_path)
                #
                # vlm_cache[image_name] = {
                #     'original_question': original_q,
                #     'img_desc': img_desc,
                #     'keywords': keywords
                # }

                vlm_cache[image_name] = {
                    'question_mk': question_mk,
                    'img_desc': img_desc,
                    'keywords': keywords
                }

                with open(CACHE_PATH, 'w', encoding='utf-8') as f:
                    json.dump(vlm_cache, f, indent=4, ensure_ascii=False)

            except Exception as e:
                print(f"Error: {e}")

        del qp
        print("Query Processor has been removed from memory ")
        time.sleep(2)

    # faza 2

    retriever = Retriever(llm_model="shennong_agri", top_k=3)
    # text_llm = OllamaLLM(model="shennong_agri", temperature=0.0)
    text_llm = OllamaLLM(
        model="shennong_agri",
        temperature=0.0,
        num_ctx=3072,
        num_predict=1024,
        repeat_penalty=1.2)
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            try:
                benchmark_results = json.load(f)
                print(f"Loaded {len(benchmark_results)} already processed results.")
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

        print(f"Evaluating {current_question_number}/{LIMIT} question, photo : {image_name}...")

        if image_name not in vlm_cache:
            print("Skipping because its not processed by VLM")
            continue

        cached_data = vlm_cache[image_name]
        # original_q = cached_data["original_question"]
        img_desc = cached_data["img_desc"]
        keywords = cached_data["keywords"]

        start_time = time.time()
        model_response = "ERROR"

        try:
            # hyde_text = retriever.generate_hyde(question_mk)
            hyde_query = f"Прашање: {question_mk}\nВизуелен опис: {img_desc}"
            hyde_text = retriever.generate_hyde(hyde_query)

            ranked_results = retriever.retrieve(original_query=question_mk, weighted_phrase=keywords,
                                                pregenerated_hyde=hyde_text)
            retrieved_context = "\n".join([doc.page_content for score, doc in ranked_results])

            eval_prompt = format_prompt(
                img_desc=img_desc,
                context=retrieved_context,
                question=question_mk,
                options=options_mk
            )

            # raw_response = text_llm.invoke(eval_prompt)
            print("\n--- MODEL THINKING & ANSWER ---")
            raw_response = ""
            for chunk in text_llm.stream(eval_prompt):
                raw_response += chunk
                print(chunk, end="", flush=True)
            print("\n-------------------------------\n")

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

            print(f"Correct: {correct_answer} | Extracted: {model_response} | RAW MODEL REPLY: {raw_response.strip()}")

            if model_response == correct_answer:
                count_correct += 1

            current_accuracy = (count_correct / current_question_number) * 100

            print(f"Accuracy at the moment: {count_correct}/{current_question_number} : ({current_accuracy:.2f}%) ---")

        except Exception as e:
            print(f"Error: {e}")

        benchmark_results.append({
            "image": image_name,
            "correct_answer": correct_answer,
            "model_answer": model_response,
            "time_seconds": round(time.time() - start_time, 2)
        })

        with open(RESULTS_PATH, 'w', encoding='utf-8') as out_f:
            json.dump(benchmark_results, out_f, indent=4, ensure_ascii=False)

    print(f"Finished!")


if __name__ == "__main__":
    run_benchmark()
