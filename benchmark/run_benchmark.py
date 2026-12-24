"""
Benchmark: VLM + full 4-path RAG on the AgriBench MK photo questions.

Shortcut for:  python benchmark/evaluate_multimodal_ablation.py --configs full_4path [other options]
That script runs the app's pipeline classes (QueryProcessor, Retriever); see its docstring.

The original standalone version, which produced benchmark_results.json (July 2026), is in git
history (commit f7d5d68).
"""

import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

from benchmark.evaluate_multimodal_ablation import main

if __name__ == "__main__":
    if "--configs" not in sys.argv:
        sys.argv += ["--configs", "full_4path"]
    main()
