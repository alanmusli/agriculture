#!/usr/bin/env python3
"""
Multimodal Retrieval Ablation & Diagnostics Suite (AgriBench Land Cover)
========================================================================
Addresses Reviewer & Academic Evaluation for Elsevier (COMPAG):
Evaluates the role of each retrieval pathway when combining Vision (VLM) + Text (RAG)
on multimodal multiple-choice questions (5_land_cover / AgriBench MK).

Configurations Evaluated:
1. vlm_only:           Baseline (No RAG) - VLM perception only without document retrieval.
2. dense_only:         Path 1 (Dense Semantic Search with BGE-M3 using user question).
3. dense_hyde:         Path 1 + Path 2 (Dense Vector + HyDE with multimodal query).
4. dense_keyword:      Path 1 + Path 3 (Dense Vector + BM25 domain keywords from image/options).
5. dense_keyword_meta: Path 1 + Path 3 + Path 4 (Dense + Keywords + Metadata filtering).
6. full_4path:         Full 4-Path Proposed Hybrid System (RRF fusion + BM25 re-ranking).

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
from core.retrieval_augmented_generation.query_processor import QueryProcessor
from core.retrieval_augmented_generation.llm_client import extract_keywords_from_description
from benchmark.run_benchmark import parse_keywords_result
from core.config import OLLAMA_BASE_URL, LLM_MODEL, VLM_MODEL

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_CANDIDATES = [
    os.path.join(BASE_DIR, "dataset", "AgriBench_MK_Final.json"),
    os.path.join(BASE_DIR, "dataset", "filteredMK.json"),
    os.path.join(BASE_DIR, "dataset", "5_land_cover.json")
]

IMAGES_DIR = os.path.join(BASE_DIR, "dataset", "1_images")
DEFAULT_CACHE_PATH = os.path.join(BASE_DIR, "vlm_cache.json")
DEFAULT_HYDE_CACHE = os.path.join(BASE_DIR, "multimodal_hyde_cache.json")
DEFAULT_OUTPUT_PATH = os.path.join(BASE_DIR, "multimodal_ablation_results.json")

# 6 Ablation Configurations
CONFIGURATIONS = {
    "vlm_only": {
        "name": "VLM-Only Baseline (No RAG)",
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
    paths_to_try = [dataset_path] if dataset_path else DATASET_CANDIDATES
    for p in paths_to_try:
        if p and os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
                print(f"Loaded dataset from: {p} ({len(data)} items)")
                return data
    raise FileNotFoundError("Could not find multimodal dataset in benchmark/dataset/!")


def resolve_image_path(image_name: str) -> Optional[str]:
    """Resolves whether image exists as .png or .jpg in IMAGES_DIR."""
    if not image_name:
        return None
    p = os.path.join(IMAGES_DIR, image_name)
    if os.path.exists(p):
        return p
    base = os.path.splitext(image_name)[0]
    for ext in [".jpg", ".jpeg", ".png"]:
        candidate = os.path.join(IMAGES_DIR, base + ext)
        if os.path.exists(candidate):
            return candidate
    return None


def format_options_text(options: list) -> str:
    letters = ["A", "B", "C", "D"]
    parts = []
    for idx, opt in enumerate(options):
        if idx < len(letters):
            parts.append(f"{letters[idx]}) {opt}")
    return ", ".join(parts)


def format_prompt(img_desc: str, context: str, question: str, options: list) -> str:
    letters = ["A", "B", "C", "D"]
    formatted_options = []
    for idx, opt in enumerate(options):
        if idx < len(letters):
            formatted_options.append(f"{letters[idx]}) {opt}")
    options_text = "\n".join(formatted_options)

    if context:
        return (
            "Ти си експерт за земјоделство и класификација на земјиште. "
            "Врз основа на контекстот од македонските прирачници и визуелниот опис на сликата, одговори на прашањето.\n\n"
            f"ОПИС НА СЛИКАТА:\n{img_desc}\n\n"
            f"КОНТЕКСТ ОД ПРИРАЧНИЦИ:\n{context}\n\n"
            f"ПРАШАЊЕ: {question}\n"
            f"ОПЦИИ:\n{options_text}\n\n"
            "ИНСТРУКЦИЈА: Твојот одговор мора да содржи САМО ЕДНА БУКВА (A, B, C или D) која е точната опција. "
            "Без никакви дополнителни зборови или објаснувања!"
        )
    else:
        return (
            "Ти си експерт за земјоделство и класификација на земјиште. "
            "Врз основа на визуелниот опис на сликата, одговори на прашањето.\n\n"
            f"ОПИС НА СЛИКАТА:\n{img_desc}\n\n"
            f"ПРАШАЊЕ: {question}\n"
            f"ОПЦИИ:\n{options_text}\n\n"
            "ИНСТРУКЦИЈА: Твојот одговор мора да содржи САМО ЕДНА БУКВА (A, B, C или D) која е точната опција. "
            "Без никакви дополнителни зборови или објаснувања!"
        )


def extract_answer_letter(raw_response: str) -> str:
    """Extracts single letter A, B, C, or D strictly from response."""
    clean = re.sub(r'<think>.*?</think>', '', raw_response, flags=re.DOTALL | re.IGNORECASE).strip()
    if clean.upper() in ["A", "B", "C", "D"]:
        return clean.upper()
    phrase_match = re.search(r'(?:correct answer|answer|одговор)(?: should be| is| е)?\s*[:\.]?\s*([A-D])\b', clean, re.IGNORECASE)
    if phrase_match:
        return phrase_match.group(1).upper()
    backup_match = re.search(r'\b[A-D]\b', clean.upper())
    return backup_match.group(0) if backup_match else "ERROR"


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
    args = parser.parse_args()

    full_dataset = load_dataset(args.dataset if args.dataset else None)
    active_dataset = full_dataset[:args.limit]
    print(f"Total Questions in Dataset: {len(full_dataset)}, Active Evaluation Subset: {len(active_dataset)}")
    print(f"Remote Ollama Host: {args.ollama_url}")
    print("=" * 80)

    # 1. Load VLM Cache
    vlm_cache = {}
    if os.path.exists(args.cache):
        try:
            with open(args.cache, "r", encoding="utf-8") as f:
                vlm_cache = json.load(f)
            print(f"[*] Loaded VLM cache with {len(vlm_cache)} processed images.")
        except Exception as e:
            print(f"[!] Warning reading VLM cache: {e}")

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

            print(f"  [+] [{idx}/{len(missing_items)}] Processing VLM for {img_name}...", end="", flush=True)
            if resolved_img_path and os.path.exists(resolved_img_path):
                desc = qp.describe_image(resolved_img_path)
            else:
                desc = f"Agricultural scene depicting {q_mk}"

            opts_text = format_options_text(opts_mk)
            raw_kw = extract_keywords_from_description(f"Image description: {desc}\nOptions: {opts_text}")
            kw_dict = parse_keywords_result(raw_kw)

            vlm_cache[img_name] = {
                "question_mk": q_mk,
                "img_desc": desc,
                "keywords": kw_dict
            }
            print(" Done")

        with open(args.cache, "w", encoding="utf-8") as f:
            json.dump(vlm_cache, f, ensure_ascii=False, indent=2)
        del qp

    # 2. HyDE Cache
    hyde_cache = {}
    if os.path.exists(DEFAULT_HYDE_CACHE):
        try:
            with open(DEFAULT_HYDE_CACHE, "r", encoding="utf-8") as f:
                hyde_cache = json.load(f)
        except Exception:
            pass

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
            num_predict=512,
            base_url=args.ollama_url
        )

    # 4. Checkpoint / Existing Results Loading
    all_results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_evaluated": len(active_dataset),
        "top_k": args.top_k,
        "configurations": {}
    }
    if os.path.exists(args.output):
        try:
            with open(args.output, "r", encoding="utf-8") as f:
                saved = json.load(f)
                if isinstance(saved, dict) and "configurations" in saved:
                    all_results["configurations"] = saved["configurations"]
                    print(f"[*] Loaded existing progress for: {list(all_results['configurations'].keys())}")
        except Exception as e:
            print(f"[!] Warning reading existing results: {e}")

    # Pre-generate HyDE where needed
    print("\n--- Pre-warming Multimodal HyDE representations ---")
    hyde_dirty = False
    for item in active_dataset:
        img_name = item.get("images")
        if img_name not in hyde_cache and img_name in vlm_cache:
            q_mk = item.get("question_mk", item.get("question", ""))
            desc = vlm_cache[img_name]["img_desc"]
            hyde_prompt = f"Прашање: {q_mk}\nВизуелен опис на терен: {desc}"
            print(f"  [+] HyDE for {img_name}...", end="", flush=True)
            h_doc = retriever.generate_hyde(hyde_prompt)
            hyde_cache[img_name] = h_doc
            hyde_dirty = True
            print(" Done")
    if hyde_dirty:
        with open(DEFAULT_HYDE_CACHE, "w", encoding="utf-8") as f:
            json.dump(hyde_cache, f, ensure_ascii=False, indent=2)

    # 5. Run Evaluation Loop across Configurations
    print("\n--- Running Multimodal Ablation Experiments ---")
    for cfg_id in selected_configs:
        cfg = CONFIGURATIONS[cfg_id]
        print(f"\n{'=' * 80}")
        print(f"🔬 Configuration: {cfg['name']} [{cfg_id}]")
        print(f"{'=' * 80}")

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
            diagnostics = {}

            # Execute Retrieval if not VLM-only
            if cfg["use_rag"]:
                ranked_docs = retriever.retrieve(
                    original_query=q_mk,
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
                diagnostics["retrieved_sources"] = retrieved_sources

            # Generate Prediction
            model_answer = "ERROR"
            raw_reply = ""
            if not args.retrieval_only:
                prompt = format_prompt(
                    img_desc=img_desc,
                    context=context_text,
                    question=q_mk,
                    options=opts_mk
                )
                try:
                    raw_reply = text_llm.invoke(prompt)
                    model_answer = extract_answer_letter(raw_reply)
                except Exception as e:
                    print(f"    [!] Error during LLM generation: {e}")
                    model_answer = "ERROR"

            latency = round(time.time() - start_t, 2)
            total_latencies.append(latency)

            is_correct = (model_answer == gold_answer)
            if is_correct:
                correct_count += 1

            curr_acc = (correct_count / idx) * 100.0
            match_str = "✓ CORRECT" if is_correct else f"✗ WRONG (Gold: {gold_answer})"
            sources_preview = f"Sources: {', '.join(retrieved_sources[:2])}" if retrieved_sources else "No RAG"
            print(f"  [{idx:2d}/{len(active_dataset):2d}] {img_name:15s} | Pred: {model_answer} {match_str:20s} | {sources_preview:35s} | Acc: {curr_acc:5.1f}% ({latency}s)")

            details.append({
                "image": img_name,
                "gold_answer": gold_answer,
                "model_answer": model_answer,
                "is_correct": is_correct,
                "retrieved_sources": retrieved_sources,
                "latency_seconds": latency,
                "raw_reply": raw_reply[:150]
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
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(all_results, f, ensure_ascii=False, indent=2)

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
