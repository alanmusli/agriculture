"""
Benchmark: VLM + LLM without retrieval on the AgriBench MK photo questions.

Shortcut for:  python benchmark/evaluate_multimodal_ablation.py --configs vlm_only [other options]
The VLM describes the image (QueryProcessor.process), then shennong_agri answers from the
description and its own knowledge, with the same prompt as the RAG configurations minus the
context block.

The original standalone version, which produced vlm_llm_no_rag_results.json (July 2026), is in
git history (commit f7d5d68).
"""

import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

from benchmark.evaluate_multimodal_ablation import main

if __name__ == "__main__":
    if "--configs" not in sys.argv:
        sys.argv += ["--configs", "vlm_only"]
    main()
