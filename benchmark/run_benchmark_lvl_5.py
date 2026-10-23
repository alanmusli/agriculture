import sys, os, json, time, re

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAG_DIR = os.path.join(PROJECT_ROOT, "core", "retrieval_augmented_generation")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, RAG_DIR)

from core.retrieval_augmented_generation.retriever import Retriever
from langchain_ollama import OllamaLLM
from core.retrieval_augmented_generation.llm_client import extract_keywords_from_description
from benchmark.run_benchmark import parse_keywords_result

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_FILE = os.path.join(BASE_DIR, "dataset", "lvl5_short.json")
RESULTS_PATH = os.path.join(BASE_DIR, "level5_results_rag_1.json")

USE_RAG = True


def evaluate_with_judge(judge_llm: OllamaLLM, scenario: str, gold_advice: list, model_answer: str) -> int:

    judge_prompt = (
        "You are a strict agricultural expert judge. Your task is to evaluate an AI's advice.\n\n"
        f"FARMER SCENARIO:\n{scenario}\n\n"
        "REQUIRED GOLD ADVICE POINTS:\n"
        f"1. {gold_advice[0]}\n"
        f"2. {gold_advice[1]}\n"
        f"3. {gold_advice[2]}\n\n"
        f"AI's GENERATED ANSWER:\n{model_answer}\n\n"
        "INSTRUCTION:\n"
        "Count exactly how many of the 3 REQUIRED GOLD ADVICE POINTS are clearly present in the AI's GENERATED ANSWER.\n"
        "Output ONLY the final score in this exact format: SCORE: X (where X is 0, 1, 2, or 3).\n"
        "Do not output anything else."
    )

    raw_score = judge_llm.invoke(judge_prompt)
    clean_score = re.sub(r'<think>.*?</think>', '', raw_score, flags=re.DOTALL | re.IGNORECASE).strip()

    match = re.search(r'\d+', clean_score)
    if match:
        return min(int(match.group()), 3)
    return 0


def format_rag_prompt(scenario: str, context: str) -> str:
    if context:
        return (
            "Ти си експерт за земјоделство во Македонија. Врз основа на официјалните прирачници во контекстот, "
            "одговори на следното сценарио на земјоделецот со конкретни и точни податоци.\n\n"
            f"КОНТЕКСТ ОД ПРИРАЧНИЦИ:\n{context}\n\n"
            f"СЦЕНАРИО НА ЗЕМЈОДЕЛЕЦ: {scenario}\n\n"
            "ОДГОВОР:"
        )
    else:
        return (
            "Ти си експерт за земјоделство во Македонија. "
            "Одговори на следното сценарио на земјоделецот со најдоброто твое знаење.\n\n"
            f"СЦЕНАРИО НА ЗЕМЈОДЕЛЕЦ: {scenario}\n\n"
            "ОДГОВОР:"
        )


def main():
    if not os.path.exists(DATASET_FILE):
        print(f"Error: {DATASET_FILE} not found!")
        return

    with open(DATASET_FILE, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    print(f"Loaded {len(dataset)} Level 5 Scenarios.")
    print(f"Using RAG Context: {'YES' if USE_RAG else 'NO'}")
    print("=" * 60)

    from core.config import OLLAMA_BASE_URL

    answering_llm = OllamaLLM(model="shennong_agri", temperature=0.2, num_ctx=4096, base_url=OLLAMA_BASE_URL)
    judge_llm = OllamaLLM(model="shennong_agri", temperature=0.0, num_ctx=4096, base_url=OLLAMA_BASE_URL)

    retriever = None
    if USE_RAG:
        retriever = Retriever(llm_model="shennong_agri", top_k=4, base_url=OLLAMA_BASE_URL)

    total_possible_points = len(dataset) * 3
    total_earned_points = 0
    results = []

    for idx, item in enumerate(dataset, 1):
        print(f"\n[{idx}/{len(dataset)}] Scenario: {item['task_type']}")

        scenario_mk = item["scenario_mk"]
        gold_advice = item["gold_advice"]

        context = ""
        if USE_RAG:
            # We skip visual/HyDE generation here since these are text-only strategic questions
            print("  Generating HyDE document...", end="", flush=True)
            hyde_text = retriever.generate_hyde(scenario_mk)

            raw_keywords = extract_keywords_from_description(scenario_mk)
            keywords = parse_keywords_result(raw_keywords)

            print(" Retrieving...", end="", flush=True)

            ranked_results = retriever.retrieve(original_query=scenario_mk, weighted_phrase=keywords, pregenerated_hyde=hyde_text)
            context = "\n".join([doc.page_content for score, doc in ranked_results])

        prompt = format_rag_prompt(scenario_mk, context)

        print("  Generating Answer...", end="", flush=True)
        start_time = time.time()
        raw_answer = answering_llm.invoke(prompt)
        clean_answer = re.sub(r'<think>.*?</think>', '', raw_answer, flags=re.DOTALL | re.IGNORECASE).strip()
        print(f" Done ({round(time.time() - start_time, 1)}s)")

        print("  Evaluating with Judge...", end="", flush=True)
        score = evaluate_with_judge(judge_llm, scenario_mk, gold_advice, clean_answer)
        print(f" Score: {score}/3")

        total_earned_points += score

        results.append({
            "id": item["id"],
            "task_type": item["task_type"],
            "scenario": scenario_mk,
            "model_answer": clean_answer,
            "score": score
        })

    final_percentage = (total_earned_points / total_possible_points) * 100

    print("\n" + "=" * 60)
    print("LEVEL 5 EVALUATION COMPLETE")
    print(f"RAG Enabled: {USE_RAG}")
    print(f"Total Points: {total_earned_points} / {total_possible_points}")
    print(f"Final Accuracy: {final_percentage:.2f}%")
    print("=" * 60)

    with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
        json.dump({
            "use_rag": USE_RAG,
            "total_score": total_earned_points,
            "max_score": total_possible_points,
            "percentage": final_percentage,
            "details": results
        }, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    main()