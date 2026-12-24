#!/usr/bin/env python3
"""
Multimodal Retrieval Ablation & Diagnostics Suite (AgriBench Land Cover)
========================================================================
Addresses Reviewer & Academic Evaluation for Elsevier (COMPAG):
Evaluates the role of each retrieval pathway when combining Vision (VLM) + Text (RAG)
on multimodal multiple-choice questions (5_land_cover / AgriBench MK).

Configurations Evaluated:
1. vlm_only:           Baseline (No RAG) - VLM image description + LLM, no document retrieval.
2. dense_only:         Path 1 (Dense Semantic Search with BGE-M3 using the retrieval query).
3. dense_hyde:         Path 1 + Path 2 (Dense Vector + HyDE with multimodal query).
4. dense_keyword:      Path 1 + Path 3 (Dense Vector + BM25 domain keywords from image/options).
5. dense_keyword_meta: Path 1 + Path 3 + Path 4 (Dense + Keywords + Metadata filtering).
6. full_4path:         Full 4-Path Proposed Hybrid System (RRF fusion + BM25 re-ranking).
7. full_4path_gated:   Full 4-Path + relevance gate: if the best retrieved chunk's bge-m3
                       similarity to the query is below --gate-threshold, the context is
                       dropped and the question is answered as in vlm_only.

Retrieval query (--query-mode):
- question:        the MK question only (original behaviour; near-identical for every
                   land-cover question, so it retrieves near-identical chunks).
- question_image:  the MK question + the image description translated to MK (default).
                   Used for Path 1, BM25 re-ranking and the relevance gate.

All configurations share one prompt; with context, the model is told the context may be
irrelevant and to use it only if it directly helps.

Pipeline reuse: image description and keywords come from QueryProcessor.process (the app's
Phase 1, with the land-cover prompts), HyDE and retrieval from Retriever. Only the
multiple-choice prompt and answer parsing are benchmark-specific (benchmark/common.py).
run_benchmark.py (full_4path) and vlm_shennong_no_rag.py (vlm_only) are shortcuts into this script.

Everything from new runs goes to benchmark/v2/. VLM descriptions are cached in --cache
(default: benchmark/v2/vlm_cache.json); HyDE texts and MK translations are cached next to it
(vlm_cache.hyde.json, vlm_cache.desc_mk.json). benchmark/vlm_cache.json holds the July
descriptions and is left untouched.

Tuning the gate threshold (tune on questions you will NOT report, e.g. 50-299):
  python benchmark/evaluate_multimodal_ablation.py --start 50 --limit 250 \
      --configs vlm_only,full_4path --output benchmark/v2/gate_tuning.json
  python benchmark/evaluate_multimodal_ablation.py --sweep-gate --output benchmark/v2/gate_tuning.json
Then report on the held-out questions with the chosen threshold, e.g.:
  python benchmark/evaluate_multimodal_ablation.py --start 0 --limit 50 --gate-threshold 0.55

Features:
- Connects to remote Ollama server (set via OLLAMA_BASE_URL in .env).
- Auto-resume and checkpointing: saves after every question, skips completed work.
- In-depth retrieval path diagnostics: documents per path, query-HyDE overlap.
- Generates publication-ready LaTeX tables for Elsevier.
"""

import sys, os, json, time, re, argparse
from typing import Dict, List, Tuple, Any, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAG_DIR = os.path.join(PROJECT_ROOT, "core", "retrieval_augmented_generation")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, RAG_DIR)

from core.retrieval_augmented_generation.retriever import Retriever
from langchain_ollama import OllamaLLM
from core.retrieval_augmented_generation.query_processor import QueryProcessor, build_full_context
from core.config import OLLAMA_BASE_URL, LLM_MODEL, VLM_MODEL, COLLECTION_NAME, LLM_THINKING, llm_options
from benchmark.common import (
    resolve_image_path, format_options, build_mcq_prompt, extract_answer_letter, translate_to_mk,
    with_retries, load_json, save_json,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_CANDIDATES = [
    os.path.join(BASE_DIR, "dataset", "AgriBench_MK_Final.json"),
    os.path.join(BASE_DIR, "dataset", "filteredMK.json"),
    os.path.join(BASE_DIR, "dataset", "5_land_cover.json")
]

V2_DIR = os.path.join(BASE_DIR, "v2")  # all outputs of new runs; files in benchmark/ itself are the old results
DEFAULT_CACHE_PATH = os.path.join(V2_DIR, "vlm_cache.json")  # benchmark/vlm_cache.json = July descriptions, untouched
DEFAULT_OUTPUT_PATH = os.path.join(V2_DIR, "multimodal_ablation_results.json")


def derived_cache_path(vlm_cache_path: str, kind: str) -> str:
    """benchmark/v2/vlm_cache.json + 'hyde' -> benchmark/v2/vlm_cache.hyde.json"""
    root, ext = os.path.splitext(vlm_cache_path)
    return f"{root}.{kind}{ext or '.json'}"

# Ablation Configurations
CONFIGURATIONS = {
    "vlm_only": {
        "name": "VLM + LLM Baseline (No RAG)",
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
    "full_4path_gated": {
        "name": "Full 4-Path + Relevance Gate",
        "use_rag": True,
        "use_dense": True,
        "use_hyde": True,
        "use_keyword": True,
        "use_metadata": True,
        "use_bm25": True,
        "gate": True,
    },
}


def load_dataset(dataset_path: Optional[str] = None) -> List[Dict]:
    paths_to_try = [dataset_path] if dataset_path else DATASET_CANDIDATES
    for p in paths_to_try:
        if p and os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
                print(f"Loaded dataset from: {p} ({len(data)} items)")
                return data
    raise FileNotFoundError("Could not find multimodal dataset in benchmark/dataset/!")


def build_retrieval_query(question_mk: str, desc_mk: str, desc_en: str, mode: str) -> str:
    """Fix for near-identical questions: add what the image actually shows to the search query."""
    if mode == "question":
        return question_mk
    desc = desc_mk or desc_en
    return f"{question_mk}\n{desc}" if desc else question_mk


def sweep_gate(results: Dict[str, Any], rag_cfg: str = "full_4path", base_cfg: str = "vlm_only") -> None:
    """Offline threshold sweep for the relevance gate (no Ollama calls).

    The gate is all-or-nothing, so for any threshold t a question's gated answer is the
    full_4path answer if top_sim >= t, else the vlm_only answer. Both runs must be complete.
    """
    cfgs = results.get("configurations", {})
    if rag_cfg not in cfgs or base_cfg not in cfgs:
        print(f"[!] Need completed '{base_cfg}' and '{rag_cfg}' runs in this output file to sweep.")
        return
    base = {d["image"]: d for d in cfgs[base_cfg]["details"]}
    rows = [d for d in cfgs[rag_cfg]["details"] if d["image"] in base and d.get("top_sim") is not None]
    if not rows:
        print(f"[!] No '{rag_cfg}' details with top_sim found (re-run it with this version of the script).")
        return

    n = len(rows)
    sims = [d["top_sim"] for d in rows]
    lo, hi = int(min(sims) * 100), int(max(sims) * 100) + 1
    thresholds = [-1.0] + [t / 100 for t in range(lo, hi + 1)] + [2.0]

    print(f"Relevance-gate sweep on {n} questions (top-chunk similarity range {min(sims):.3f}-{max(sims):.3f})")
    print(f"{'threshold':>10s} | {'RAG used':>9s} | {'accuracy':>8s}")
    print("-" * 34)
    best = None
    for t in thresholds:
        used = sum(1 for d in rows if d["top_sim"] >= t)
        correct = sum(
            (d["is_correct"] if d["top_sim"] >= t else base[d["image"]]["is_correct"]) for d in rows
        )
        acc = correct / n * 100
        label = "always" if t < 0 else ("never" if t > 1.5 else f"{t:.2f}")
        print(f"{label:>10s} | {used:4d}/{n:<4d} | {acc:7.1f}%")
        if best is None or acc > best[1]:
            best = (t, acc, label)
    print("-" * 34)
    print(f"Best on this split: threshold {best[2]} -> {best[1]:.1f}%")
    print("Use this threshold on held-out questions only; the number above is optimistic.")


def generate_latex_table(results: Dict[str, Any]) -> str:
    """Formats comparison results into an Elsevier LaTeX table."""
    latex = []
    latex.append(r"\begin{table}[htbp]")
    latex.append(r"\centering")
    latex.append(r"\small")
    latex.append(r"\caption{Ablation Study of Multimodal Retrieval Pathways on AgriBench MK Visual-QA.}")
    latex.append(r"\label{tab:multimodal_ablation}")
    latex.append(r"\begin{tabular}{lcccc}")
    latex.append(r"\toprule")
    latex.append(r"\textbf{System Configuration} & \textbf{Correct / Total} & \textbf{Accuracy (\%)} & \textbf{Relative Gain} & \textbf{Avg. Latency (s)} \\")
    latex.append(r"\midrule")

    baseline_acc = None
    for cfg_id, cfg_data in results["configurations"].items():
        name = cfg_data["name"]
        correct = cfg_data["correct_count"]
        total = cfg_data["total_evaluated"]
        acc = cfg_data["accuracy"]
        lat = f"{cfg_data.get('avg_latency', 0.0):.1f} s"

        if baseline_acc is None:
            baseline_acc = acc
            gain_str = "---"
        else:
            rel_gain = ((acc - baseline_acc) / baseline_acc) * 100 if baseline_acc > 0 else 0.0
            gain_str = f"+{rel_gain:.1f}\\%" if rel_gain >= 0 else f"{rel_gain:.1f}\\%"

        bold_p = r"\textbf{" if cfg_id == "full_4path" else ""
        bold_s = "}" if cfg_id == "full_4path" else ""

        latex.append(f"{bold_p}{name}{bold_s} & {correct} / {total} & {bold_p}{acc:.1f}\\%{bold_s} & {gain_str} & {lat} \\\\")

    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table}")
    return "\n".join(latex)


def main():
    parser = argparse.ArgumentParser(description="Multimodal Retrieval Ablation Suite for AgriBench MK.")
    parser.add_argument("--limit", type=int, default=50, help="Number of questions to evaluate (default: 50).")
    parser.add_argument("--dataset", type=str, default="", help="Path to custom dataset JSON.")
    parser.add_argument("--configs", type=str, default="", help="Comma-separated configs to evaluate (default: all).")
    parser.add_argument("--top-k", type=int, default=3, help="Top-K context chunks to retrieve.")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_PATH, help="Results output JSON path.")
    parser.add_argument("--cache", type=str, default=DEFAULT_CACHE_PATH, help="VLM cache path.")
    parser.add_argument("--ollama-url", type=str, default=OLLAMA_BASE_URL, help=f"Ollama server URL (default: {OLLAMA_BASE_URL})")
    parser.add_argument("--retrieval-only", action="store_true", help="Inspect retrieval path overlap without running final LLM generation.")
    parser.add_argument("--start", type=int, default=0, help="Index of the first question (use separate ranges for tuning and reporting).")
    parser.add_argument("--query-mode", choices=["question", "question_image"], default="question_image",
                        help="Retrieval query: MK question only, or question + MK image description (default).")
    parser.add_argument("--gate-threshold", type=float, default=None,
                        help="Relevance gate for full_4path_gated: min bge-m3 similarity of the best chunk.")
    parser.add_argument("--sweep-gate", action="store_true",
                        help="Only print a gate-threshold sweep from the vlm_only and full_4path results in --output.")
    args = parser.parse_args()

    if args.sweep_gate:
        with open(args.output, "r", encoding="utf-8") as f:
            sweep_gate(json.load(f))
        return

    full_dataset = load_dataset(args.dataset if args.dataset else None)
    active_dataset = full_dataset[args.start:args.start + args.limit]
    print(f"Total Questions in Dataset: {len(full_dataset)}, Active Evaluation Subset: "
          f"{len(active_dataset)} (questions {args.start}-{args.start + len(active_dataset) - 1})")
    print(f"Retrieval query mode: {args.query_mode} | Gate threshold: {args.gate_threshold}")
    print(f"Remote Ollama Host: {args.ollama_url}")
    print("=" * 80)

    # 1. Load VLM Cache
    vlm_cache = load_json(args.cache, {})
    print(f"[*] Loaded VLM cache with {len(vlm_cache)} processed images.")

    # Check for missing images and compute on-the-fly if needed
    missing_items = [item for item in active_dataset if item.get("images") not in vlm_cache]
    if missing_items:
        print(f"Generating VLM descriptions for {len(missing_items)} missing images via {args.ollama_url}...")
        qp = QueryProcessor(llm_model=LLM_MODEL, vlm_model=VLM_MODEL, base_url=args.ollama_url)
        for idx, item in enumerate(missing_items, 1):
            img_name = item.get("images")
            resolved_img_path = resolve_image_path(img_name)
            q_mk = item.get("question_mk", item.get("question", ""))
            opts_mk = item.get("options_mk", item.get("options", []))

            if not resolved_img_path:
                print(f"  [!] [{idx}/{len(missing_items)}] Image not found, skipping: {img_name}")
                continue
            print(f"  [+] [{idx}/{len(missing_items)}] Processing VLM for {img_name}...", end="", flush=True)

            # The app's Phase 1, with the land-cover prompts. The answer options are given to
            # keyword extraction (only) as extra text.
            full_context, desc, kw_dict = with_retries(
                qp.process,
                q_mk,
                img_path=resolved_img_path,
                vlm_task="land_cover",
                keyword_task="land_cover",
                keyword_extra=f"Опции: {format_options(opts_mk, sep=', ')}",
                raise_errors=True,
            )

            vlm_cache[img_name] = {
                "question_mk": q_mk,
                "img_desc": desc,
                "full_context": full_context,
                "keywords": kw_dict
            }
            # Save after every image so a crash does not lose the descriptions already generated.
            save_json(args.cache, vlm_cache)
            print(" Done")
        del qp

    # HyDE texts and MK translations are built from the descriptions, so they live next to
    # the VLM cache they came from: a new --cache never reuses ones made from old descriptions.
    hyde_cache_path = derived_cache_path(args.cache, "hyde")
    desc_mk_cache_path = derived_cache_path(args.cache, "desc_mk")

    # 2. HyDE Cache
    hyde_cache = load_json(hyde_cache_path, {})

    # 3. Determine Configurations
    selected_configs = list(CONFIGURATIONS.keys())
    if args.configs:
        selected_configs = [c.strip() for c in args.configs.split(",") if c.strip() in CONFIGURATIONS]

    # Initialize Retriever & LLM
    print(f"Initializing PGVector Retriever (via {args.ollama_url})...")
    retriever = Retriever(llm_model=LLM_MODEL, top_k=args.top_k, base_url=args.ollama_url)

    text_llm = None
    if not args.retrieval_only:
        print(f"Initializing Shennong-8B generator (via {args.ollama_url})...")
        text_llm = OllamaLLM(
            model=LLM_MODEL,
            temperature=0.0,
            num_ctx=3072,
            num_predict=1024,
            base_url=args.ollama_url,
            **llm_options(),
        )

    # 4. Checkpoint / Existing Results Loading
    # Results from a run with other settings must not be resumed into this one.
    settings = {
        "dataset": os.path.basename(args.dataset) if args.dataset else "default",
        "start": args.start,
        "limit": args.limit,
        "top_k": args.top_k,
        "query_mode": args.query_mode,
        "vlm_cache": os.path.basename(args.cache),
        "collection": COLLECTION_NAME,
        "llm_thinking": LLM_THINKING,
    }
    all_results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_evaluated": len(active_dataset),
        "top_k": args.top_k,
        "settings": settings,
        "configurations": {}
    }
    saved = load_json(args.output, None)
    if saved is not None:
        if isinstance(saved, dict) and "configurations" in saved:
            if saved.get("settings") != settings:
                sys.exit(f"[!] {args.output} was produced with different settings "
                         f"({saved.get('settings')}); pass a different --output.")
            all_results["configurations"] = saved["configurations"]
            gated = all_results["configurations"].get("full_4path_gated")
            if gated and gated.get("gate_threshold") != args.gate_threshold:
                print("[*] Gate threshold changed; full_4path_gated will be re-run.")
                del all_results["configurations"]["full_4path_gated"]
            print(f"[*] Loaded existing progress for: {list(all_results['configurations'].keys())}")

    # 4b. MK translation of image descriptions (for the question_image retrieval query)
    desc_mk_cache = load_json(desc_mk_cache_path, {})
    if args.query_mode == "question_image":
        to_translate = [it.get("images") for it in active_dataset
                        if it.get("images") in vlm_cache and it.get("images") not in desc_mk_cache]
        if to_translate:
            print(f"\n--- Translating {len(to_translate)} image descriptions to Macedonian ---")
            translator = OllamaLLM(model=LLM_MODEL, temperature=0.0, num_ctx=2048, num_predict=1024,
                                   base_url=args.ollama_url, **llm_options())
            for img_name in to_translate:
                print(f"  [+] {img_name}...", end="", flush=True)
                desc_mk_cache[img_name] = with_retries(translate_to_mk, translator, vlm_cache[img_name]["img_desc"])
                print(" Done" if desc_mk_cache[img_name] else " (fallback to English)")
                save_json(desc_mk_cache_path, desc_mk_cache)

    # Pre-generate HyDE where needed
    print("\n--- Pre-warming Multimodal HyDE representations ---")
    for item in active_dataset:
        img_name = item.get("images")
        if img_name not in hyde_cache and img_name in vlm_cache:
            q_mk = item.get("question_mk", item.get("question", ""))
            cached = vlm_cache[img_name]
            # Same HyDE input as the app: the full_context from QueryProcessor.process.
            full_context = cached.get("full_context") or build_full_context(q_mk, cached["img_desc"])
            print(f"  [+] HyDE for {img_name}...", end="", flush=True)
            h_doc = with_retries(retriever.generate_hyde, full_context, raise_errors=True)
            hyde_cache[img_name] = h_doc
            save_json(hyde_cache_path, hyde_cache)  # after every item, like the other caches
            print(" Done")

    # 5. Run Evaluation Loop across Configurations
    print("\n--- Running Multimodal Ablation Experiments ---")
    for cfg_id in selected_configs:
        cfg = CONFIGURATIONS[cfg_id]
        print(f"\n{'=' * 80}")
        print(f"🔬 Configuration: {cfg['name']} [{cfg_id}]")
        print(f"{'=' * 80}")

        if cfg.get("gate") and args.gate_threshold is None:
            print("  [-] Skipping: needs --gate-threshold (pick one with --sweep-gate on a tuning split).")
            continue

        # Check if already completed
        if cfg_id in all_results["configurations"]:
            existing_cfg = all_results["configurations"][cfg_id]
            if len(existing_cfg.get("details", [])) == len(active_dataset):
                print(f"  [✓] Configuration already fully completed ({existing_cfg['correct_count']}/{existing_cfg['total_evaluated']} = {existing_cfg['accuracy']:.1f}%). Skipping...")
                continue

        correct_count = 0
        total_latencies = []
        details = []

        existing_details_map = {}
        if cfg_id in all_results["configurations"]:
            for d in all_results["configurations"][cfg_id].get("details", []):
                existing_details_map[d["image"]] = d

        for idx, item in enumerate(active_dataset, 1):
            img_name = item.get("images")
            gold_answer = item.get("answer", "").upper()
            q_mk = item.get("question_mk", item.get("question", ""))
            opts_mk = item.get("options_mk", item.get("options", []))

            cached_vlm = vlm_cache.get(img_name, {})
            img_desc = cached_vlm.get("img_desc", "")
            kw_dict = cached_vlm.get("keywords", {})
            hyde_doc = hyde_cache.get(img_name, "")

            # Check if this item was already processed
            if img_name in existing_details_map:
                saved_d = existing_details_map[img_name]
                if saved_d.get("model_answer") == gold_answer:
                    correct_count += 1
                total_latencies.append(saved_d.get("latency_seconds", 0.0))
                details.append(saved_d)
                curr_acc = (correct_count / len(details)) * 100
                print(f"  [{idx:2d}/{len(active_dataset):2d}] {img_name:15s} | [Cached] Correct: {gold_answer} | Pred: {saved_d.get('model_answer')} | Acc: {curr_acc:.1f}%")
                continue

            start_t = time.time()
            retrieved_sources = []
            context_text = ""
            top_sim = None
            gated_out = False

            # Execute Retrieval if not VLM-only
            if cfg["use_rag"]:
                retrieval_query = build_retrieval_query(
                    q_mk, desc_mk_cache.get(img_name, ""), img_desc, args.query_mode
                )
                ranked_docs = with_retries(
                    retriever.retrieve,
                    original_query=retrieval_query,
                    weighted_phrase=kw_dict,
                    pregenerated_hyde=hyde_doc,
                    use_dense=cfg["use_dense"],
                    use_hyde=cfg["use_hyde"],
                    use_keyword=cfg["use_keyword"],
                    use_metadata=cfg["use_metadata"],
                    use_bm25=cfg["use_bm25"],
                    top_k=args.top_k
                )
                retrieved_sources = [os.path.basename(doc.metadata.get("source", "")) for _, doc in ranked_docs]
                context_text = "\n".join([doc.page_content for _, doc in ranked_docs])

                # Relevance of the best chunk, recorded for every RAG config so the gate can be tuned offline.
                sims = with_retries(retriever.relevance_scores, retrieval_query, [doc for _, doc in ranked_docs])
                top_sim = round(max(sims), 4) if sims else 0.0

                # Relevance gate: answer without context when nothing retrieved is relevant enough.
                if cfg.get("gate") and top_sim < args.gate_threshold:
                    context_text = ""
                    gated_out = True

            # Generate Prediction
            model_answer = "ERROR"
            raw_reply = ""
            if not args.retrieval_only:
                prompt = build_mcq_prompt(
                    img_desc=img_desc,
                    question=q_mk,
                    options=opts_mk,
                    context=context_text,
                )
                # A failed call is retried, then stops the run (resumable); it is never scored as wrong.
                raw_reply = with_retries(text_llm.invoke, prompt)
                model_answer = extract_answer_letter(raw_reply)

            latency = round(time.time() - start_t, 2)
            total_latencies.append(latency)

            is_correct = (model_answer == gold_answer)
            if is_correct:
                correct_count += 1

            curr_acc = (correct_count / idx) * 100.0
            match_str = "✓ CORRECT" if is_correct else f"✗ WRONG (Gold: {gold_answer})"
            if not cfg["use_rag"]:
                sources_preview = "No RAG"
            elif gated_out:
                sources_preview = f"Gated out (sim {top_sim:.3f})"
            else:
                sources_preview = f"sim {top_sim:.3f} | {', '.join(retrieved_sources[:2])}"
            print(f"  [{idx:2d}/{len(active_dataset):2d}] {img_name:15s} | Pred: {model_answer} {match_str:20s} | {sources_preview[:60]:60s} | Acc: {curr_acc:5.1f}% ({latency}s)")

            details.append({
                "image": img_name,
                "gold_answer": gold_answer,
                "model_answer": model_answer,
                "is_correct": is_correct,
                "retrieved_sources": retrieved_sources,
                "top_sim": top_sim,
                "gated_out": gated_out,
                "latency_seconds": latency,
                "raw_reply": raw_reply
            })

            # Checkpoint update
            all_results["configurations"][cfg_id] = {
                "name": cfg["name"],
                "correct_count": correct_count,
                "total_evaluated": len(details),
                "accuracy": (correct_count / len(details)) * 100.0,
                "avg_latency": sum(total_latencies) / len(total_latencies) if total_latencies else 0.0,
                "details": details
            }
            if cfg.get("gate"):
                all_results["configurations"][cfg_id]["gate_threshold"] = args.gate_threshold
                all_results["configurations"][cfg_id]["rag_used"] = sum(1 for d in details if not d.get("gated_out"))
            save_json(args.output, all_results)

    # 6. Comparative Summary
    print("\n" + "=" * 80)
    print(" MULTIMODAL ABLATION SUMMARY (FOR PROFESSOR & ELSEVIER)")
    print("=" * 80)
    header = f"{'Configuration':34s} | {'Correct':>9s} | {'Accuracy':>9s} | {'Avg Latency':>11s}"
    print(header)
    print("-" * len(header))

    for cfg_id, cfg_data in all_results["configurations"].items():
        row = f"{cfg_data['name']:34s} | {cfg_data['correct_count']:3d}/{cfg_data['total_evaluated']:3d} | {cfg_data['accuracy']:8.1f}% | {cfg_data.get('avg_latency', 0.0):9.1f} s"
        print(row)
    print("=" * 80)

    # 7. Print Generated LaTeX Table
    print("\n GENERATED LATEX TABLE (COPY DIRECTLY TO OVERLEAF):\n")
    print(generate_latex_table(all_results))
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
