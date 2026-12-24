#!/usr/bin/env python3
"""
AgriRAG Retrieval Ablation & Search Evaluation Suite
===================================================
Addresses Professor's Recommendations for Elsevier (COMPAG):
1. Ablation of 4 Retrieval Paths:
   - No retrieval (no_rag): the answer generator without documents
   - Dense Semantic Search only (Path 1)
   - Dense + HyDE (Path 1 + Path 2)
   - Dense + Keyword / BM25 (Path 1 + Path 3)
   - Dense + Keyword + Metadata (Path 1 + Path 3 + Path 4)
   - Full 4-Path System (Path 1 + Path 2 + Path 3 + Path 4 + BM25)
2. Evaluation of the Search Quality Itself:
   - Hit@1, Hit@3, Hit@k (Recall@k)
   - Mean Reciprocal Rank (MRR)
3. End-to-End Generative Evaluation via LLM-as-a-Judge:
   - Factual accuracy scored against official APRZ gold advice criteria.

Pipeline reuse: keywords come from QueryProcessor.process, HyDE and retrieval from Retriever,
and answers from the app's ContextBuilder.generate_final_answer (without live weather data, so
results are reproducible). Only the judge is benchmark-specific (benchmark/common.py).
run_benchmark_lvl_5.py is a shortcut into this script (level5.json, no_rag + full_4path).

Use a judge model other than the answering model where possible (--judge-model): a model
grading its own answers tends to rate them favourably.
"""

import sys, os, time, argparse
from typing import Dict, List, Any, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAG_DIR = os.path.join(PROJECT_ROOT, "core", "retrieval_augmented_generation")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, RAG_DIR)

from core.retrieval_augmented_generation.retriever import Retriever
from core.retrieval_augmented_generation.retriever_v2 import RetrieverV2
from core.retrieval_augmented_generation.query_processor import QueryProcessor
from core.retrieval_augmented_generation.context_builder import ContextBuilder
from langchain_ollama import OllamaLLM
from core.config import OLLAMA_BASE_URL, LLM_MODEL, VLM_MODEL, COLLECTION_NAME, LLM_THINKING, llm_options
from benchmark.common import load_json, save_json, judge_answer, with_retries

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_DATASET_PATHS = [
    os.path.join(BASE_DIR, "dataset", "level5.json"),
    os.path.join(PROJECT_ROOT, "scratch", "agribench_mk_level5.json"),
    os.path.join(BASE_DIR, "dataset", "lvl5_short.json")
]

# benchmark/retrieval_ablation_results.json / ablation_cache.json hold the October results, made with
# the old standalone answer prompt; everything from new runs goes to benchmark/v2/.
V2_DIR = os.path.join(BASE_DIR, "v2")
DEFAULT_RESULTS_PATH = os.path.join(V2_DIR, "retrieval_ablation_results.json")
DEFAULT_CACHE_PATH = os.path.join(V2_DIR, "ablation_cache.json")

# Define Ablation Configurations
CONFIGURATIONS = {
    "no_rag": {
        "name": "No Retrieval (LLM only)",
        "use_rag": False,
        "use_dense": False,
        "use_hyde": False,
        "use_keyword": False,
        "use_metadata": False,
        "use_bm25": False,
    },
    "dense_only": {
        "name": "Semantic Search Only (Dense)",
        "use_rag": True,
        "use_dense": True,
        "use_hyde": False,
        "use_keyword": False,
        "use_metadata": False,
        "use_bm25": False,
    },
    "dense_hyde": {
        "name": "Semantic + HyDE",
        "use_rag": True,
        "use_dense": True,
        "use_hyde": True,
        "use_keyword": False,
        "use_metadata": False,
        "use_bm25": False,
    },
    "dense_keyword": {
        "name": "Semantic + Keyword (BM25)",
        "use_rag": True,
        "use_dense": True,
        "use_hyde": False,
        "use_keyword": True,
        "use_metadata": False,
        "use_bm25": True,
    },
    "dense_keyword_meta": {
        "name": "Semantic + Keyword + Metadata",
        "use_rag": True,
        "use_dense": True,
        "use_hyde": False,
        "use_keyword": True,
        "use_metadata": True,
        "use_bm25": True,
    },
    "full_4path": {
        "name": "Full 4-Path System (Proposed)",
        "use_rag": True,
        "use_dense": True,
        "use_hyde": True,
        "use_keyword": True,
        "use_metadata": True,
        "use_bm25": True,
    },
}


def load_dataset(dataset_path: Optional[str] = None) -> List[Dict]:
    if dataset_path:
        data = load_json(dataset_path, None)
        if data is None:
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")
        print(f"[*] Loaded {len(data)} scenarios from: {dataset_path}")
        return data
    for path in DEFAULT_DATASET_PATHS:
        data = load_json(path, None)
        if data is not None and len(data) >= 10:
            print(f"[*] Loaded {len(data)} scenarios from: {path}")
            return data
    for path in DEFAULT_DATASET_PATHS:
        data = load_json(path, None)
        if data is not None:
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


def generate_latex_table(results: Dict[str, Any]) -> str:
    """Generates LaTeX code for inclusion in the Elsevier paper."""
    top_k = results["top_k"]
    max_score = next((c["generation_metrics"]["max_score"] for c in results["configurations"].values()
                      if "generation_metrics" in c), None)
    latex = []
    latex.append(r"\begin{table}[htbp]")
    latex.append(r"\centering")
    latex.append(r"\small")
    latex.append(r"\caption{Ablation of Retrieval Components and Search Quality on AgriBench MK Level 5.}")
    latex.append(r"\label{tab:retrieval_ablation}")
    latex.append(r"\begin{tabular}{lcccccc}")
    latex.append(r"\toprule")
    latex.append(rf"\textbf{{Retrieval Configuration}} & \textbf{{Hit@1}} & \textbf{{Hit@3}} & \textbf{{Hit@{top_k}}} & "
                 rf"\textbf{{MRR}} & \textbf{{Score (Max {max_score if max_score is not None else '---'})}} & "
                 r"\textbf{Accuracy (\%)} \\")
    latex.append(r"\midrule")

    for cfg_id, cfg_data in results["configurations"].items():
        name = cfg_data["name"]
        rm = cfg_data.get("retrieval_metrics")
        if rm:
            hit1 = f"{rm['hit_at_1']:.1f}\\%"
            hit3 = f"{rm['hit_at_3']:.1f}\\%"
            hitk = f"{rm[f'hit_at_{top_k}']:.1f}\\%"
            mrr = f"{rm['mrr']:.3f}"
        else:
            hit1 = hit3 = hitk = mrr = "---"

        if "generation_metrics" in cfg_data:
            score = f"{cfg_data['generation_metrics']['total_score']}"
            acc = f"{cfg_data['generation_metrics']['accuracy']:.1f}\\%"
        else:
            score = "---"
            acc = "---"

        bold_prefix = r"\textbf{" if cfg_id == "full_4path" else ""
        bold_suffix = "}" if cfg_id == "full_4path" else ""

        latex.append(f"{bold_prefix}{name}{bold_suffix} & {hit1} & {hit3} & {hitk} & {mrr} & {score} & {bold_prefix}{acc}{bold_suffix} \\\\")

    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table}")
    return "\n".join(latex)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Retrieval Ablations and Search Metrics for AgriRAG.")
    parser.add_argument("--retrieval-only", action="store_true", help="Evaluate search retrieval only without running LLM generation/judging.")
    parser.add_argument("--configs", type=str, default="", help="Comma-separated configurations to test (e.g. no_rag,full_4path). Defaults to all.")
    parser.add_argument("--top-k", type=int, default=4, help="Top K candidate chunks to retrieve.")
    parser.add_argument("--answer-model", type=str, default=LLM_MODEL,
                        help="Ollama model that writes the answers. HyDE and keywords still come from LLM_MODEL.")
    parser.add_argument("--retriever", choices=["v1", "v2"], default="v1",
                        help="v1 = retriever.py (original), v2 = retriever_v2.py (improved paths).")
    parser.add_argument("--dataset", type=str, default="", help="Scenario dataset JSON (default: level5.json).")
    parser.add_argument("--output", type=str, default=DEFAULT_RESULTS_PATH, help="Path to save evaluation results JSON.")
    parser.add_argument("--cache", type=str, default=DEFAULT_CACHE_PATH, help="Path to cache HyDE documents and keywords.")
    parser.add_argument("--keyword-task", choices=["farmer_question", "land_cover"], default="farmer_question",
                        help="Keyword-extraction prompt passed to QueryProcessor.process.")
    parser.add_argument("--judge-model", type=str, default=LLM_MODEL,
                        help=f"Ollama model that grades the answers (default: {LLM_MODEL}, the answering model).")
    parser.add_argument("--ollama-url", type=str, default=OLLAMA_BASE_URL, help=f"Ollama server URL (default: {OLLAMA_BASE_URL})")
    args = parser.parse_args()

    dataset = load_dataset(args.dataset or None)
    print(f"[*] Starting Evaluation Suite (Scenarios: {len(dataset)}, Top-K: {args.top_k}, Mode: {'Retrieval-Only' if args.retrieval_only else 'Full End-to-End'})")
    print(f"[*] Remote Ollama Host: {args.ollama_url}")
    if not args.retrieval_only and args.judge_model == args.answer_model:
        print(f"[!] The judge is the answering model ({args.answer_model}); prefer --judge-model with a different model.")
    print("=" * 80)

    # Determine which configs to run
    selected_configs = list(CONFIGURATIONS.keys())
    if args.configs:
        selected_configs = [c.strip() for c in args.configs.split(",") if c.strip() in CONFIGURATIONS]
    needs_retrieval = any(CONFIGURATIONS[c]["use_rag"] for c in selected_configs)

    # Load / Init Cache. Keywords depend on the keyword prompt, so a cache made with another one is not reused.
    cache = load_json(args.cache, {})
    if cache.get("keyword_task") != args.keyword_task:
        if cache.get("keywords"):
            print(f"[*] Cache keywords were made with keyword_task={cache.get('keyword_task')}; regenerating them.")
        cache = {"keyword_task": args.keyword_task, "hyde": cache.get("hyde", {}), "keywords": {}}
    print(f"[*] Cache: {len(cache['hyde'])} HyDE docs, {len(cache['keywords'])} keyword sets.")

    # Pipeline components (the same classes the app uses)
    print(f"[*] Initializing PGVector Retriever & BGE-M3 Embeddings (via {args.ollama_url})...")
    retriever_class = RetrieverV2 if args.retriever == "v2" else Retriever
    retriever = retriever_class(llm_model=LLM_MODEL, top_k=args.top_k, base_url=args.ollama_url)
    query_processor = QueryProcessor(llm_model=LLM_MODEL, vlm_model=VLM_MODEL, base_url=args.ollama_url)

    context_builder = None
    judge_llm = None
    if not args.retrieval_only:
        print(f"[*] Initializing ContextBuilder ({args.answer_model}) and LLM judge ({args.judge_model}) (via {args.ollama_url})...")
        context_builder = ContextBuilder(llm_model=args.answer_model, base_url=args.ollama_url)
        judge_llm = OllamaLLM(model=args.judge_model, temperature=0.0, num_ctx=4096, base_url=args.ollama_url,
                              **llm_options())

    # Step 1: Pre-warm HyDE and Keywords for all scenarios
    if needs_retrieval:
        print("\n--- STEP 1: Pre-computing HyDE and Domain Keywords ---")
        for item in dataset:
            s_id = str(item["id"])
            scenario_mk = item["scenario_mk"]
            dirty = False

            if s_id not in cache["hyde"]:
                print(f"  [+] Scenario #{s_id}: Generating HyDE...", end="", flush=True)
                cache["hyde"][s_id] = with_retries(retriever.generate_hyde, scenario_mk, raise_errors=True)
                dirty = True
                print(" Done")

            if s_id not in cache["keywords"]:
                print(f"  [+] Scenario #{s_id}: Extracting Keywords...", end="", flush=True)
                _, _, cache["keywords"][s_id] = with_retries(
                    query_processor.process, scenario_mk, keyword_task=args.keyword_task, raise_errors=True)
                dirty = True
                print(" Done")

            if dirty:
                save_json(args.cache, cache)

    # Results from a run with other settings must not be resumed into this one.
    settings = {
        "dataset": os.path.basename(args.dataset) if args.dataset else "default",
        "top_k": args.top_k,
        "keyword_task": args.keyword_task,
        "judge_model": args.judge_model,
        "answer_generator": "ContextBuilder (no live data)",
        "collection": COLLECTION_NAME,
        "llm_thinking": LLM_THINKING,
    }
    if args.answer_model != LLM_MODEL:   # same reason: files from default runs lack this key
        settings["answer_model"] = args.answer_model
    if args.retriever != "v1":   # v1 files were saved without this key and must stay resumable
        settings["retriever"] = args.retriever
    all_results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_scenarios": len(dataset),
        "top_k": args.top_k,
        "settings": settings,
        "configurations": {}
    }
    saved = load_json(args.output, None)
    if isinstance(saved, dict) and "configurations" in saved:
        if saved.get("settings") != settings:
            sys.exit(f"[!] {args.output} was produced with different settings "
                     f"({saved.get('settings')}); pass a different --output.")
        all_results["configurations"] = saved["configurations"]
        print(f"[*] Loaded existing progress for configs: {list(all_results['configurations'].keys())}")

    # Step 2: Run Evaluation for each configuration
    print("\n--- STEP 2: Running Evaluation Across Ablation Matrix ---")
    for cfg_id in selected_configs:
        cfg = CONFIGURATIONS[cfg_id]
        print(f"\n{'=' * 80}")
        print(f"🔬 Configuration: {cfg['name']} [{cfg_id}]")
        print(f"{'=' * 80}")

        if args.retrieval_only and not cfg["use_rag"]:
            print("  [-] Nothing to evaluate in retrieval-only mode. Skipping...")
            continue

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

        def count_hit(first_hit_rank):
            nonlocal hit1_count, hit3_count, hitk_count
            if first_hit_rank is not None:
                retrieval_ranks.append(1.0 / first_hit_rank)
                hit1_count += first_hit_rank == 1
                hit3_count += first_hit_rank <= 3
                hitk_count += first_hit_rank <= args.top_k
                return f"HIT at rank {first_hit_rank}"
            retrieval_ranks.append(0.0)
            return "MISS"

        for idx, item in enumerate(dataset, 1):
            s_id = str(item["id"])
            item_id = item["id"]
            scenario_mk = item["scenario_mk"]
            gold_advice = item["gold_advice"]
            expected_pdf = item.get("source_pdf", "")
            # Newer datasets list every manual that answers the question
            expected_pdfs = item.get("source_pdfs") or [expected_pdf]

            # Check if this scenario was already computed
            if item_id in existing_scenarios_map:
                cached_s = existing_scenarios_map[item_id]
                item_score = cached_s.get("score")
                hit_str = count_hit(cached_s.get("first_hit_rank")) if cfg["use_rag"] else "no retrieval"

                if item_score is not None and not args.retrieval_only:
                    total_score += item_score
                    score_str = f"Score: {item_score}/{len(gold_advice)} [Cached]"
                else:
                    score_str = "N/A [Cached]"

                print(f"  [{idx:2d}/{len(dataset):2d}] {item['task_type']:32s} | Search: {hit_str:15s} | {score_str}")
                scenario_details.append(cached_s)
                continue

            # Execute modular retrieval
            ranked_results = []
            first_hit_rank = None
            retrieved_sources = []
            if cfg["use_rag"]:
                ranked_results = with_retries(
                    retriever.retrieve,
                    original_query=scenario_mk,
                    weighted_phrase=cache["keywords"].get(s_id, {}),
                    pregenerated_hyde=cache["hyde"].get(s_id, ""),
                    use_dense=cfg["use_dense"],
                    use_hyde=cfg["use_hyde"],
                    use_keyword=cfg["use_keyword"],
                    use_metadata=cfg["use_metadata"],
                    use_bm25=cfg["use_bm25"],
                    top_k=args.top_k
                )

                # Evaluate Search Quality
                for rank, (_, doc) in enumerate(ranked_results, 1):
                    retrieved_sources.append(os.path.basename(doc.metadata.get("source", "")))
                    if first_hit_rank is None and any(is_doc_match(p, doc.metadata) for p in expected_pdfs):
                        first_hit_rank = rank
                hit_str = count_hit(first_hit_rank)
            else:
                hit_str = "no retrieval"

            # Evaluate Generation & Judging (if not retrieval-only): the app's answer generator
            item_score = None
            clean_answer = ""
            if not args.retrieval_only:
                clean_answer = with_retries(
                    context_builder.generate_final_answer,
                    query=scenario_mk,
                    top_k_docs=ranked_results,
                    history=None,
                    use_live_data=False,
                    verbose=False,
                )
                item_score = with_retries(judge_answer, judge_llm, scenario_mk, gold_advice, clean_answer)
                total_score += item_score
                score_str = f"Score: {item_score}/{len(gold_advice)}"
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
            save_json(args.output, all_results)

        # Calculate Aggregate Metrics
        n = len(dataset)
        cfg_summary = {"name": cfg["name"], "scenarios": scenario_details}
        summary_parts = []

        if cfg["use_rag"]:
            mrr = sum(retrieval_ranks) / n if n > 0 else 0.0
            hitk_pct = (hitk_count / n) * 100.0 if n > 0 else 0.0
            cfg_summary["retrieval_metrics"] = {
                "hit_at_1": (hit1_count / n) * 100.0 if n > 0 else 0.0,
                "hit_at_3": (hit3_count / n) * 100.0 if n > 0 else 0.0,
                f"hit_at_{args.top_k}": hitk_pct,
                "mrr": mrr
            }
            summary_parts.append(f"Search MRR={mrr:.3f}, Hit@{args.top_k}={hitk_pct:.1f}%")

        if not args.retrieval_only:
            max_points = sum(len(it["gold_advice"]) for it in dataset)
            acc = (total_score / max_points) * 100.0 if max_points > 0 else 0.0
            cfg_summary["generation_metrics"] = {
                "total_score": total_score,
                "max_score": max_points,
                "accuracy": acc
            }
            summary_parts.append(f"LLM Accuracy={acc:.1f}% ({total_score}/{max_points})")

        print(f"\n>> Results for {cfg['name']}: {', '.join(summary_parts)}")
        all_results["configurations"][cfg_id] = cfg_summary

    # Save Results
    save_json(args.output, all_results)
    print(f"\n[✓] Results successfully saved to: {args.output}")

    # Step 3: Print Comparative Summary
    print("\n" + "=" * 80)
    print(" COMPARATIVE SUMMARY TABLE (FOR PROFESSOR & REVIEWERS)")
    print("=" * 80)
    header = f"{'Configuration':32s} | {'Hit@1':>7s} | {'Hit@3':>7s} | {f'Hit@{args.top_k}':>7s} | {'MRR':>6s}"
    if not args.retrieval_only:
        header += f" | {'Score':>9s} | {'Accuracy':>9s}"
    print(header)
    print("-" * len(header))

    for cfg_id, cfg_data in all_results["configurations"].items():
        rm = cfg_data.get("retrieval_metrics")
        if rm:
            row = f"{cfg_data['name']:32s} | {rm['hit_at_1']:6.1f}% | {rm['hit_at_3']:6.1f}% | {rm[f'hit_at_{args.top_k}']:6.1f}% | {rm['mrr']:6.3f}"
        else:
            row = f"{cfg_data['name']:32s} | {'---':>7s} | {'---':>7s} | {'---':>7s} | {'---':>6s}"
        if not args.retrieval_only:
            gm = cfg_data.get("generation_metrics")
            if gm:
                row += f" | {gm['total_score']:3d}/{gm['max_score']:<5d} | {gm['accuracy']:8.1f}%"
            else:
                row += f" | {'---':>9s} | {'---':>9s}"
        print(row)
    print("=" * 80)

    # Step 4: Output LaTeX table
    print("\n📝 GENERATED LATEX TABLE (COPY DIRECTLY TO OVERLEAF):\n")
    print(generate_latex_table(all_results))
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
