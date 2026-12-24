"""Builds test.json, tune.json and train_seed.jsonl from source/*.txt.

Run from the project root:  python benchmark/v2/datasets/build_datasets.py
Edit the questions in source/, never in the generated files.
  test/tune line:  style|question|gold;;gold;;gold|quote from the manual[|other manuals that also answer it]
  train line:      yes or no|question|answer|quote   ("no" = the manuals do not say)
A line starting with @ sets the manual (start of its file name) for the lines below it.
The build stops if a quote is not in its manual or a manual is in the wrong set.
"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
INGEST = os.path.join(HERE, "../../../data/ingest")
norm = lambda s: re.sub(r"\s+", " ", s.replace("‐", "-").replace("–", "-")).lower()
rows = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
name = lambda r: os.path.basename(r["source"])

split = json.load(open(f"{HERE}/split.json", encoding="utf-8"))
titles = json.load(open(f"{INGEST}/titles.json", encoding="utf-8"))
manual = {name(r): norm(" ".join(r["pages"])) for r in rows(f"{INGEST}/ocr/pages.jsonl")}
chunks = [r for r in rows(f"{INGEST}/ocr/chunks.jsonl")]
stems = lambda s: {w[:5] for w in re.findall(r"\w{4,}", s.lower())}


def find(prefix, only=None):
    hits = [f for f in manual if f.startswith(prefix) and (only is None or split[f]["set"] == only)]
    assert len(hits) == 1, f"{prefix!r} matches {hits}"
    return hits[0]


def lines(which):
    current = None
    for line in open(f"{HERE}/source/{which}.txt", encoding="utf-8").read().splitlines():
        if line.startswith("@"):
            current = find(line[1:], which)
        elif line.strip():
            yield current, [p.strip() for p in line.split("|")]


def build_questions(which):
    out = []
    for i, (src, p) in enumerate(lines(which), 1):
        gold = p[2].split(";;")
        assert len(gold) == 3, p
        assert norm(p[3]) in manual[src], f"quote not in {src}: {p[3]}"
        others = [find(x) for x in p[4].split(",")] if len(p) > 4 else []
        out.append({"id": f"{which}-{i:03d}", "task_type": split[src]["topic"], "style": p[0],
                    "scenario_mk": p[1], "gold_advice": gold, "source_pdf": src,
                    "source_pdfs": [src] + others, "evidence": p[3], "reviewed": False})
    assert len({norm(q["scenario_mk"]) for q in out}) == len(out), "duplicate question"
    json.dump(out, open(f"{HERE}/{which}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return out


def build_train():
    pool = [c for c in chunks if split[name(c)]["set"] == "train"]
    show = lambda c: {"source_pdf": name(c), "text": f"[Документ: {titles[name(c)]}]\n{c['text']}"}
    out = []
    for i, (src, p) in enumerate(lines("train"), 1):
        q = stems(p[1] + " " + p[2])
        rank = lambda cs: sorted(cs, key=lambda c: -len(q & stems(c["text"])))
        own = [c for c in pool if name(c) == src]
        if p[0] == "yes":
            assert norm(p[3]) in manual[src], f"quote not in {src}: {p[3]}"
            hit = [c for c in own if norm(p[3]) in norm(c["text"])]
            assert hit, f"quote split across chunks: {p[3]}"
            picked = hit[:1]
        else:
            picked = rank(own)[:2]
        picked += rank([c for c in pool if name(c) != src])[: 3 - len(picked)]
        picked = picked[i % 3:] + picked[: i % 3]  # the right passage is not always first
        out.append({"id": f"train-{i:03d}", "question": p[1], "passages": [show(c) for c in picked],
                    "answer": p[2], "answerable": p[0] == "yes", "source_pdf": src, "reviewed": False})
    with open(f"{HERE}/train_seed.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    with open(f"{HERE}/train_passages.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(show(c), ensure_ascii=False) + "\n" for c in pool)
    allowed = {f for f, s in split.items() if s["set"] == "train"}
    assert all(x["source_pdf"] in allowed for r in out for x in r["passages"])
    return out, pool


if __name__ == "__main__":
    test, tune = build_questions("test"), build_questions("tune")
    train, pool = build_train()
    print(f"test {len(test)} | tune {len(tune)} | train seed {len(train)} "
          f"({sum(not r['answerable'] for r in train)} unanswerable) | training passages {len(pool)}")
