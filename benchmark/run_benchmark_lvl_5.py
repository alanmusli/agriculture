"""
Benchmark: Level 5 open-ended farmer scenarios, without and with retrieval, scored by an LLM judge.

Shortcut for:
  python benchmark/evaluate_retrieval_ablation.py --dataset benchmark/dataset/level5.json \
      --configs no_rag,full_4path --output benchmark/v2/level5_results.json --cache benchmark/v2/ablation_cache.json
Answers come from the app's ContextBuilder; see evaluate_retrieval_ablation.py.
Other options (e.g. --judge-model) are passed through.

The original standalone version, which produced level5_results_*.json (July 2026), is in git
history (commit f7d5d68).
"""

import os, sys

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(BENCH_DIR, "..")))

from benchmark.evaluate_retrieval_ablation import main

DEFAULTS = {
    "--dataset": os.path.join(BENCH_DIR, "dataset", "level5.json"),   # all 35 scenarios (lvl5_short.json has 3)
    "--configs": "no_rag,full_4path",
    "--output": os.path.join(BENCH_DIR, "v2", "level5_results.json"),
    "--cache": os.path.join(BENCH_DIR, "v2", "ablation_cache.json"),
}

if __name__ == "__main__":
    for flag, value in DEFAULTS.items():
        if flag not in sys.argv:
            sys.argv += [flag, value]
    main()
