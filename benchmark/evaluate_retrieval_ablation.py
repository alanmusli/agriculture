#!/usr/bin/env python3
"""
AgriRAG Retrieval Ablation & Search Evaluation Suite
===================================================
Addresses Professor's Recommendations for Elsevier (COMPAG):
1. Ablation of 4 Retrieval Paths:
   - Dense Semantic Search only (Path 1)
   - Dense + HyDE (Path 1 + Path 2)
   - Dense + Keyword / BM25 (Path 1 + Path 3)
   - Dense + Keyword + Metadata (Path 1 + Path 3 + Path 4)
   - Full 4-Path System (Path 1 + Path 2 + Path 3 + Path 4 + BM25)
2. Evaluation of the Search Quality Itself:
   - Hit@1, Hit@3, Hit@k (Recall@k)
   - Mean Reciprocal Rank (MRR)
3. End-to-End Generative Evaluation via LLM-as-a-Judge:
   - Factual accuracy scored 0-3 against official APRZ gold advice criteria.
"""

import sys, os, json, time, re, argparse
from typing import Dict, List, Tuple, Any

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAG_DIR = os.path.join(PROJECT_ROOT, "core", "retrieval_augmented_generation")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, RAG_DIR)

from core.retrieval_augmented_generation.retriever import Retriever
from langchain_ollama import OllamaLLM
from core.retrieval_augmented_generation.llm_client import extract_weighted_keywords
from benchmark.run_benchmark import parse_keywords_result
from core.config import OLLAMA_BASE_URL

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_DATASET_PATHS = [
    os.path.join(BASE_DIR, "dataset", "level5.json"),
    os.path.join(PROJECT_ROOT, "scratch", "agribench_mk_level5.json"),
    os.path.join(BASE_DIR, "dataset", "lvl5_short.json")
]

DEFAULT_RESULTS_PATH = os.path.join(BASE_DIR, "retrieval_ablation_results.json")
DEFAULT_CACHE_PATH = os.path.join(BASE_DIR, "ablation_cache.json")

# Define Ablation Configurations
CONFIGURATIONS = {
    "dense_only": {
        "name": "Semantic Search Only (Dense)",
        "use_dense": True,
        "use_hyde": False,
        "use_keyword": False,
        "use_metadata": False,
        "use_bm25": False,
    },
    "dense_hyde": {
        "name": "Semantic + HyDE",
        "use_dense": True,
        "use_hyde": True,
        "use_keyword": False,
        "use_metadata": False,
        "use_bm25": False,
    },
    "dense_keyword": {
        "name": "Semantic + Keyword (BM25)",
        "use_dense": True,
        "use_hyde": False,
        "use_keyword": True,
        "use_metadata": False,
        "use_bm25": True,
    },
    "dense_keyword_meta": {
        "name": "Semantic + Keyword + Metadata",
        "use_dense": True,
        "use_hyde": False,
        "use_keyword": True,
        "use_metadata": True,
        "use_bm25": True,
    },
    "full_4path": {
        "name": "Full 4-Path System (Proposed)",
        "use_dense": True,
        "use_hyde": True,
        "use_keyword": True,
        "use_metadata": True,
        "use_bm25": True,
    },
}


def load_dataset() -> List[Dict]:
    for path in DEFAULT_DATASET_PATHS:
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if len(data) >= 10:
                    print(f"[*] Loaded {len(data)} scenarios from: {path}")
                    return data
    for path in DEFAULT_DATASET_PATHS:
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                print(f"[*] Loaded fallback {len(data)} scenarios from: {path}")
                return data
    raise FileNotFoundError("Could not find Level 5 benchmark dataset!")


def is_doc_match(expected_source: str, chunk_metadata: dict) -> bool:
    """Verifies whether a retrieved chunk's source matches the gold source document."""
    if not expected_source or not chunk_metadata:
        return False
    chunk_source = chunk_metadata.get("source", "")
    if not chunk_source:
        return False
    
    expected_base = os.path.basename(expected_source).lower().replace(".pdf", "")
    chunk_base = os.path.basename(chunk_source).lower().replace(".pdf", "")
    
    return (expected_base in chunk_base) or (chunk_base in expected_base)


def evaluate_with_judge(judge_llm: OllamaLLM, scenario: str, gold_advice: list, model_answer: str) -> int:
    """Uses LLM-as-a-Judge to score an answer 0-3 against gold criteria."""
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
    
    try:
        raw_score = judge_llm.invoke(judge_prompt)
        clean_score = re.sub(r'<think>.*?</think>', '', raw_score, flags=re.DOTALL | re.IGNORECASE).strip()
        match = re.search(r'\d+', clean_score)
        if match:
            return min(int(match.group()), 3)
    except Exception as e:
        print(f"    [!] Error during judging: {e}")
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
    return (
        "Ти си експерт за земјоделство во Македонија. "
        "Одговори на следното сценарио на земјоделецот со најдоброто твое знаење.\n\n"
        f"СЦЕНАРИО НА ЗЕМЈОДЕЛЕЦ: {scenario}\n\n"
        "ОДГОВОР:"
    )


def generate_latex_table(results: Dict[str, Any]) -> str:
    """Generates LaTeX code for inclusion in the Elsevier paper."""
    latex = []
    latex.append(r"\begin{table}[htbp]")
    latex.append(r"\centering")
    latex.append(r"\small")
    latex.append(r"\caption{Ablation of Retrieval Components and Search Quality on AgriBench MK Level 5.}")
    latex.append(r"\label{tab:retrieval_ablation}")
    latex.append(r"\begin{tabular}{lcccccc}")
    latex.append(r"\toprule")
    latex.append(r"\textbf{Retrieval Configuration} & \textbf{Hit@1} & \textbf{Hit@3} & \textbf{Hit@4} & \textbf{MRR} & \textbf{Score (Max 30)} & \textbf{Accuracy (\%)} \\")
    latex.append(r"\midrule")
    
    for cfg_id, cfg_data in results["configurations"].items():
        name = cfg_data["name"]
        hit1 = f"{cfg_data['retrieval_metrics']['hit_at_1']:.1f}\\%"
        hit3 = f"{cfg_data['retrieval_metrics']['hit_at_3']:.1f}\\%"
        hit4 = f"{cfg_data['retrieval_metrics']['hit_at_4']:.1f}\\%"
        mrr = f"{cfg_data['retrieval_metrics']['mrr']:.3f}"
        
        if "generation_metrics" in cfg_data:
            score = f"{cfg_data['generation_metrics']['total_score']}"
            acc = f"{cfg_data['generation_metrics']['accuracy']:.1f}\\%"
        else:
            score = "---"
            acc = "---"
        
        bold_prefix = r"\textbf{" if cfg_id == "full_4path" else ""
        bold_suffix = "}" if cfg_id == "full_4path" else ""
        
        latex.append(f"{bold_prefix}{name}{bold_suffix} & {hit1} & {hit3} & {hit4} & {mrr} & {score} & {bold_prefix}{acc}{bold_suffix} \\\\")
        
    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table}")
    return "\n".join(latex)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Retrieval Ablations and Search Metrics for AgriRAG.")
    parser.add_argument("--retrieval-only", action="store_true", help="Evaluate search retrieval only without running LLM generation/judging.")
    parser.add_argument("--configs", type=str, default="", help="Comma-separated configurations to test (e.g. dense_only,full_4path). Defaults to all.")
    parser.add_argument("--top-k", type=int, default=4, help="Top K candidate chunks to retrieve.")
    parser.add_argument("--output", type=str, default=DEFAULT_RESULTS_PATH, help="Path to save evaluation results JSON.")
    parser.add_argument("--cache", type=str, default=DEFAULT_CACHE_PATH, help="Path to cache HyDE documents and keywords.")
    parser.add_argument("--ollama-url", type=str, default=OLLAMA_BASE_URL, help=f"Ollama server URL (default: {OLLAMA_BASE_URL})")
    args = parser.parse_args()

    dataset = load_dataset()
    print(f"[*] Starting Evaluation Suite (Scenarios: {len(dataset)}, Top-K: {args.top_k}, Mode: {'Retrieval-Only' if args.retrieval_only else 'Full End-to-End'})")
    print(f"[*] Remote Ollama Host: {args.ollama_url}")
    print("=" * 80)

    # Load / Init Cache
    cache = {"hyde": {}, "keywords": {}}
    if os.path.exists(args.cache):
        try:
            with open(args.cache, 'r', encoding='utf-8') as f:
                cache = json.load(f)
            print(f"[*] Loaded cache with {len(cache.get('hyde', {}))} HyDE docs and {len(cache.get('keywords', {}))} keyword sets.")
        except Exception:
            pass

    # Determine which configs to run
    selected_configs = list(CONFIGURATIONS.keys())
    if args.configs:
        selected_configs = [c.strip() for c in args.configs.split(",") if c.strip() in CONFIGURATIONS]

    # Initialize Retriever
    print(f"[*] Initializing PGVector Retriever & BGE-M3 Embeddings (via {args.ollama_url})...")
    retriever = Retriever(llm_model="shennong_agri", top_k=args.top_k, base_url=args.ollama_url)

    # Initialize LLMs only if needed
    answering_llm = None
    judge_llm = None
    if not args.retrieval_only:
        print(f"[*] Initializing Shennong-8B generator and LLM judge (via {args.ollama_url})...")
        answering_llm = OllamaLLM(model="shennong_agri", temperature=0.2, num_ctx=4096, base_url=args.ollama_url)
        judge_llm = OllamaLLM(model="shennong_agri", temperature=0.0, num_ctx=4096, base_url=args.ollama_url)

    # Step 1: Pre-warm HyDE and Keywords for all scenarios
    print("\n--- STEP 1: Pre-computing HyDE and Domain Keywords ---")
    cache_dirty = False
    for item in dataset:
        s_id = str(item["id"])
        scenario_mk = item["scenario_mk"]
        
        if s_id not in cache["hyde"]:
            print(f"  [+] Scenario #{s_id}: Generating HyDE...", end="", flush=True)
            cache["hyde"][s_id] = retriever.generate_hyde(scenario_mk)
            cache_dirty = True
            print(" Done")
            
        if s_id not in cache["keywords"]:
            print(f"  [+] Scenario #{s_id}: Extracting Keywords...", end="", flush=True)
            raw_kw = extract_weighted_keywords(scenario_mk)
            cache["keywords"][s_id] = parse_keywords_result(raw_kw)
            cache_dirty = True
            print(" Done")

        if cache_dirty:
            with open(args.cache, 'w', encoding='utf-8') as f:
                json.dump(cache, f, ensure_ascii=False, indent=2)
            cache_dirty = False

    all_results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_scenarios": len(dataset),
        "top_k": args.top_k,
        "configurations": {}
    }
    if os.path.exists(args.output):
        try:
            with open(args.output, 'r', encoding='utf-8') as f:
                saved = json.load(f)
                if isinstance(saved, dict) and "configurations" in saved:
                    all_results["configurations"] = saved["configurations"]
                    print(f"[*] Loaded existing progress for configs: {list(all_results['configurations'].keys())}")
        except Exception as e:
            print(f"[!] Could not load existing results: {e}")

    # Step 2: Run Evaluation for each configuration
    print("\n--- STEP 2: Running Evaluation Across Ablation Matrix ---")
    for cfg_id in selected_configs:
        cfg = CONFIGURATIONS[cfg_id]
        print(f"\n{'=' * 80}")
        print(f"🔬 Configuration: {cfg['name']} [{cfg_id}]")
        print(f"{'=' * 80}")

        # Check if already completed
        if cfg_id in all_results["configurations"]:
            existing_cfg = all_results["configurations"][cfg_id]
            is_done = False
            if args.retrieval_only and "retrieval_metrics" in existing_cfg:
                is_done = True
            elif not args.retrieval_only and "generation_metrics" in existing_cfg:
                is_done = True
            if is_done and len(existing_cfg.get("scenarios", [])) == len(dataset):
                print(f"  [✓] Configuration already fully completed! Skipping...")
                continue

        retrieval_ranks = []
        hit1_count = 0
        hit3_count = 0
        hitk_count = 0
        total_score = 0
        scenario_details = []

        existing_scenarios_map = {}
        if cfg_id in all_results["configurations"]:
            for s in all_results["configurations"][cfg_id].get("scenarios", []):
                existing_scenarios_map[s["id"]] = s

        for idx, item in enumerate(dataset, 1):
            s_id = str(item["id"])
            item_id = item["id"]
            scenario_mk = item["scenario_mk"]
            gold_advice = item["gold_advice"]
            expected_pdf = item.get("source_pdf", "")

            # Check if this scenario was already computed
            if item_id in existing_scenarios_map:
                cached_s = existing_scenarios_map[item_id]
                first_hit_rank = cached_s.get("first_hit_rank")
                item_score = cached_s.get("score")
                retrieved_sources = cached_s.get("retrieved_sources", [])
                clean_answer = cached_s.get("model_answer", cached_s.get("answer_preview", ""))

                if first_hit_rank is not None:
                    retrieval_ranks.append(1.0 / first_hit_rank)
                    if first_hit_rank == 1:
                        hit1_count += 1
                    if first_hit_rank <= 3:
                        hit3_count += 1
                    if first_hit_rank <= args.top_k:
                        hitk_count += 1
                    hit_str = f"HIT at rank {first_hit_rank}"
                else:
                    retrieval_ranks.append(0.0)
                    hit_str = "MISS"

                if item_score is not None and not args.retrieval_only:
                    total_score += item_score
                    score_str = f"Score: {item_score}/3 [Cached]"
                else:
                    score_str = "N/A [Cached]"

                print(f"  [{idx:2d}/{len(dataset):2d}] {item['task_type']:32s} | Search: {hit_str:15s} | {score_str}")
                scenario_details.append(cached_s)
                continue

            # Execute modular retrieval
            hyde_doc = cache["hyde"].get(s_id, "")
            kw_dict = cache["keywords"].get(s_id, {})

            ranked_results = retriever.retrieve(
                original_query=scenario_mk,
                weighted_phrase=kw_dict,
                pregenerated_hyde=hyde_doc,
                use_dense=cfg["use_dense"],
                use_hyde=cfg["use_hyde"],
                use_keyword=cfg["use_keyword"],
                use_metadata=cfg["use_metadata"],
                use_bm25=cfg["use_bm25"],
                top_k=args.top_k
            )

            # Evaluate Search Quality
            first_hit_rank = None
            retrieved_sources = []
            context_snippets = []

            for rank, item_tuple in enumerate(ranked_results, 1):
                doc = item_tuple[1]
                src = doc.metadata.get("source", "")
                retrieved_sources.append(os.path.basename(src))
                context_snippets.append(doc.page_content)

                if is_doc_match(expected_pdf, doc.metadata) and first_hit_rank is None:
                    first_hit_rank = rank

            if first_hit_rank is not None:
                retrieval_ranks.append(1.0 / first_hit_rank)
                if first_hit_rank == 1:
                    hit1_count += 1
                if first_hit_rank <= 3:
                    hit3_count += 1
                if first_hit_rank <= args.top_k:
                    hitk_count += 1
                hit_str = f"HIT at rank {first_hit_rank}"
            else:
                retrieval_ranks.append(0.0)
                hit_str = "MISS"

            # Evaluate Generation & Judging (if not retrieval-only)
            item_score = None
            clean_answer = ""
            if not args.retrieval_only:
                context = "\n".join(context_snippets)
                prompt = format_rag_prompt(scenario_mk, context)
                raw_ans = answering_llm.invoke(prompt)
                clean_answer = re.sub(r'<think>.*?</think>', '', raw_ans, flags=re.DOTALL | re.IGNORECASE).strip()
                item_score = evaluate_with_judge(judge_llm, scenario_mk, gold_advice, clean_answer)
                total_score += item_score
                score_str = f"Score: {item_score}/3"
            else:
                score_str = "N/A"

            print(f"  [{idx:2d}/{len(dataset):2d}] {item['task_type']:32s} | Search: {hit_str:15s} | {score_str}")

            scenario_details.append({
                "id": item["id"],
                "task_type": item["task_type"],
                "expected_source": expected_pdf,
                "first_hit_rank": first_hit_rank,
                "retrieved_sources": retrieved_sources,
                "score": item_score,
                "model_answer": clean_answer,
                "answer_preview": clean_answer[:200] if clean_answer else ""
            })

            # Checkpoint save after each scenario
            all_results["configurations"][cfg_id] = {
                "name": cfg["name"],
                "scenarios": scenario_details
            }
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(all_results, f, ensure_ascii=False, indent=2)

        # Calculate Aggregate Metrics
        n = len(dataset)
        mrr = sum(retrieval_ranks) / n if n > 0 else 0.0
        hit1_pct = (hit1_count / n) * 100.0 if n > 0 else 0.0
        hit3_pct = (hit3_count / n) * 100.0 if n > 0 else 0.0
        hitk_pct = (hitk_count / n) * 100.0 if n > 0 else 0.0

        cfg_summary = {
            "name": cfg["name"],
            "retrieval_metrics": {
                "hit_at_1": hit1_pct,
                "hit_at_3": hit3_pct,
                f"hit_at_{args.top_k}": hitk_pct,
                "mrr": mrr
            },
            "scenarios": scenario_details
        }

        if not args.retrieval_only:
            max_points = n * 3
            acc = (total_score / max_points) * 100.0 if max_points > 0 else 0.0
            cfg_summary["generation_metrics"] = {
                "total_score": total_score,
                "max_score": max_points,
                "accuracy": acc
            }
            print(f"\n>> Results for {cfg['name']}: Search MRR={mrr:.3f}, Hit@{args.top_k}={hitk_pct:.1f}%, LLM Accuracy={acc:.1f}% ({total_score}/{max_points})")
        else:
            print(f"\n>> Results for {cfg['name']}: Search MRR={mrr:.3f}, Hit@1={hit1_pct:.1f}%, Hit@{args.top_k}={hitk_pct:.1f}%")

        all_results["configurations"][cfg_id] = cfg_summary

    # Save Results
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n[✓] Results successfully saved to: {args.output}")

    # Step 3: Print Comparative Summary
    print("\n" + "=" * 80)
    print(" COMPARATIVE SUMMARY TABLE (FOR PROFESSOR & REVIEWERS)")
    print("=" * 80)
    header = f"{'Configuration':32s} | {'Hit@1':>7s} | {'Hit@3':>7s} | {f'Hit@{args.top_k}':>7s} | {'MRR':>6s}"
    if not args.retrieval_only:
        header += f" | {'Score':>7s} | {'Accuracy':>9s}"
    print(header)
    print("-" * len(header))

    for cfg_id, cfg_data in all_results["configurations"].items():
        rm = cfg_data["retrieval_metrics"]
        row = f"{cfg_data['name']:32s} | {rm['hit_at_1']:6.1f}% | {rm['hit_at_3']:6.1f}% | {rm[f'hit_at_{args.top_k}']:6.1f}% | {rm['mrr']:6.3f}"
        if not args.retrieval_only:
            gm = cfg_data["generation_metrics"]
            row += f" | {gm['total_score']:2d}/{gm['max_score']:2d} | {gm['accuracy']:8.1f}%"
        print(row)
    print("=" * 80)

    # Step 4: Output LaTeX table
    print("\n📝 GENERATED LATEX TABLE (COPY DIRECTLY TO OVERLEAF):\n")
    print(generate_latex_table(all_results))
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
