"""
Ingestion v2: builds a new knowledge-base collection next to the original one.

The original pipeline (core/ingestion.py, cleaner.py, extractor.py) is left unchanged, so it can
still be shown and re-run. Differences in v2:
  - Each PDF's text layer is checked. PDFs whose text layer is broken (о->п font mapping,
    Cyrillic stored as Latin letters, or no text at all) are OCR'd with Tesseract (Macedonian),
    instead of being repaired with substitution rules.
  - Repair rules are not applied to healthy PDFs (they turned "кое" into "кње").
  - Whitespace is collapsed instead of deleted (the original glued words and paragraphs together).
  - Chunk keywords keep words containing ј, њ, љ, ќ, ѓ, ѕ, џ (the original regex dropped them).
  - Embeddings use the same embedder and Ollama server as the retriever (from .env).
  - Each chunk gets a fixed ID (collection + source + page + index), so re-running replaces
    chunks instead of duplicating them.
  - Each chunk can start with its document's title, so chunks keep their topic.

Two steps:
  1) extract  (local: PyMuPDF + Tesseract, no Ollama, no database)
       python -m core.ingestion_v2 extract --mode ocr
     Writes data/ingest/<mode>/: chunks.jsonl, pages.jsonl, text/<pdf>.txt (cleaned text to read),
     report.json (per-PDF diagnosis); titles go to data/ingest/titles.json (shared; edit wrong ones).
  2) index    (Ollama for keywords + embeddings, PostgreSQL)
       python -m core.ingestion_v2 index --mode ocr --collection agriculture_knowledge_v2
     Then point the app and benchmarks at it: COLLECTION_NAME=agriculture_knowledge_v2 in .env.

Modes (for comparing text repair approaches; chunking and keywords are identical across modes):
  ocr    broken PDFs OCR'd, healthy PDFs from their text layer, no repair rules   (proposed)
  rules  every PDF from its text layer + the original TextCleaner repair rules  (original approach)
  raw    every PDF from its text layer, no repair at all                         (no-repair baseline)
"""

import os, re, sys, json, time, uuid, argparse, subprocess
from typing import Dict, List, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)

import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.cleaner import TextCleaner
from core.extractor import MacedonianExtractor

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUT_ROOT = os.path.join(DATA_DIR, "ingest")
TITLES_PATH = os.path.join(OUT_ROOT, "titles.json")   # shared by all modes: they differ only in body text
ORIGINAL_COLLECTION = "agriculture_knowledge"   # built by core/ingestion.py; never written by v2
OCR_LANG = "mkd"
OCR_DPI = 300
CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_CHARS = 1000, 200, 50   # same as core/ingestion.py
ID_NAMESPACE = uuid.UUID("5b7f6a1e-3c2d-4e8f-9a0b-1c2d3e4f5a6b")


# =============================================================== text-layer diagnosis
def diagnose(doc: fitz.Document) -> str:
    """'ok', 'o_to_p' (о rendered as п), 'latin' (Cyrillic stored as Latin letters) or 'no_text'."""
    text = "".join(page.get_text() for page in doc)
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 200:
        return "no_text"
    if sum(ord(c) < 128 for c in letters) / len(letters) > 0.6:
        return "latin"
    cyr = [c.lower() for c in letters if "\u0400" <= c <= "\u04FF"]
    if cyr:
        o, p = cyr.count("о") / len(cyr), cyr.count("п") / len(cyr)
        if o < 0.04 and p > 0.06:   # normal Macedonian: о ≈ 9%, п ≈ 3%
            return "o_to_p"
    return "ok"


# =============================================================== OCR
def ocr_image(png_bytes: bytes) -> str:
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", OCR_LANG, "--psm", "3"],
        input=png_bytes, capture_output=True, check=True,
    )
    return result.stdout.decode("utf-8", errors="replace")


def ocr_page(page: fitz.Page, clip: Optional[fitz.Rect] = None) -> str:
    return ocr_image(page.get_pixmap(dpi=OCR_DPI, clip=clip).tobytes("png"))


# =============================================================== cleaning
def clean_no_repair(cleaner: TextCleaner, text: str) -> str:
    """The original TextCleaner steps minus the two encoding-repair steps, with whitespace
    collapsed (the original _remove_spaces deletes runs of spaces and blank lines outright)."""
    if not text:
        return ""
    text = text.replace("\u00a0", " ")
    text = cleaner._remove_toc_enhanced(text)
    text = cleaner._remove_headers_footers(text)
    text = cleaner._remove_figure_table_markers(text)
    if cleaner.merge_broken_paragraphs:
        text = cleaner._merge_broken_paragraphs(text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# =============================================================== titles
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\u00a0", " ")).strip()


def detect_title(page: fitz.Page, kind: str) -> str:
    """The largest-font line(s) at the top of page 1; OCR'd from that area when the text layer is broken."""
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            txt = _norm("".join(s["text"] for s in line["spans"]))
            if len(re.sub(r"\W", "", txt)) >= 3:
                lines.append((max(s["size"] for s in line["spans"]), fitz.Rect(line["bbox"]), txt))

    if not lines: 
        ocr_lines = [_norm(l) for l in ocr_page(page).splitlines() if len(re.sub(r"\W", "", l)) >= 3]
        return ocr_lines[0][:150] if ocr_lines else ""

    lines.sort(key=lambda x: (round(x[1].y0), x[1].x0))
    top = max(size for size, _, _ in lines)
    if len({round(size) for size, _, _ in lines}) == 1:
        picked = [lines[0]]   # one font size on the page: the first line
    else:
        picked, started = [], False
        for size, rect, txt in lines:
            if size >= top - 0.5:
                picked.append((size, rect, txt)); started = True
            elif started:
                break

    if kind == "ok":
        return _norm(" ".join(t for _, _, t in picked))[:150]
    area = fitz.Rect(picked[0][1])
    for _, rect, _ in picked[1:]:
        area |= rect
    area = fitz.Rect(area.x0 - 4, area.y0 - 4, area.x1 + 4, area.y1 + 4) & page.rect
    return _norm(ocr_page(page, clip=area))[:150]


# =============================================================== step 1: extract
def extract(mode: str, out_dir: str) -> None:
    os.makedirs(os.path.join(out_dir, "text"), exist_ok=True)
    titles_path = TITLES_PATH
    titles = json.load(open(titles_path, encoding="utf-8")) if os.path.exists(titles_path) else {}
    cleaner = TextCleaner()
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    pdfs = sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf"))
    report, all_chunks, all_pages = [], [], []
    print(f"[extract] mode={mode}, {len(pdfs)} PDFs -> {out_dir}")

    for n, fname in enumerate(pdfs, 1):
        doc = fitz.open(os.path.join(DATA_DIR, fname))
        kind = diagnose(doc)
        use_ocr = mode == "ocr" and kind != "ok"
        t0 = time.time()

        if fname not in titles:
            titles[fname] = detect_title(doc[0], kind)

        pages = []
        for i, page in enumerate(doc):
            if use_ocr:
                text = clean_no_repair(cleaner, ocr_page(page))
            elif mode == "rules":
                text = cleaner.clean(page.get_text())          # original behaviour, repair included
            else:
                text = clean_no_repair(cleaner, page.get_text())
            pages.append(Document(page_content=text, metadata={"page": i}))
        all_pages.append({"source": f"data/{fname}", "pages": [p.page_content for p in pages]})

        # Same chunking as core/ingestion.py: split per page, merge short pieces, drop tiny ones.
        chunks = splitter.split_documents(pages)
        merged = []
        for ch in chunks:
            if len(ch.page_content.strip()) < MIN_CHUNK_CHARS and merged:
                merged[-1].page_content += " " + ch.page_content
            else:
                merged.append(ch)
        merged = [ch for ch in merged if len(ch.page_content.strip()) >= MIN_CHUNK_CHARS]

        for idx, ch in enumerate(merged):
            all_chunks.append({
                "source": f"data/{fname}", "page": ch.metadata["page"], "chunk_index": idx,
                "pdf_kind": kind, "text_source": "ocr" if use_ocr else "text_layer",
                "text": ch.page_content,
            })

        with open(os.path.join(out_dir, "text", fname + ".txt"), "w", encoding="utf-8") as f:
            f.write(f"# {fname}\n# kind={kind} text_source={'ocr' if use_ocr else 'text_layer'}\n")
            f.write(f"# title: {titles[fname]}\n\n")
            f.write("\n\n".join(f"===== page {p.metadata['page'] + 1} =====\n{p.page_content}" for p in pages))

        report.append({"file": fname, "kind": kind, "ocr": use_ocr, "pages": len(doc),
                       "chunks": len(merged), "title": titles[fname]})
        print(f"  [{n:3d}/{len(pdfs)}] {kind:7s} {'OCR ' if use_ocr else '    '}{len(doc):3d} p "
              f"{len(merged):3d} chunks {time.time() - t0:5.1f}s  {fname[:60]}")

    with open(os.path.join(out_dir, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "pages.jsonl"), "w", encoding="utf-8") as f:
        for d in all_pages:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    os.makedirs(OUT_ROOT, exist_ok=True)
    json.dump(report, open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(titles, open(titles_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    kinds = {}
    for r in report:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"[extract] done: {len(all_chunks)} chunks from {sum(r['chunks'] > 0 for r in report)} PDFs; "
          f"text layers: {kinds}; OCR'd: {sum(r['ocr'] for r in report)}")
    print(f"[extract] read the text in {out_dir}/text/; fix wrong titles in {TITLES_PATH} "
          f"(used by every mode at index time, no re-extract needed).")


# =============================================================== step 2: index
class FixedMacedonianExtractor(MacedonianExtractor):
    """The original keyword extractor with the tokenizer fixed: [а-ш] stopped before the
    Macedonian letters ј, љ, њ, ќ, ѓ, ѕ, џ, so every word containing one was dropped."""
    def _tokenize(self, text: str) -> List[str]:
        return [w.lower() for w in re.findall(r"\b[^\W\d_]{2,}\b", text)]


EMBED_BATCH = 32


def batched_embedder(model: str, base_url: str):
    """OllamaEmbeddings that sends at most EMBED_BATCH texts per request. One request with hundreds
    of texts (a 36-page PDF gives ~1,700 keyword candidates) crashes the Ollama embedding runner."""
    from langchain_ollama import OllamaEmbeddings

    class BatchedOllamaEmbeddings(OllamaEmbeddings):
        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            out: List[List[float]] = []
            for i in range(0, len(texts), EMBED_BATCH):
                out.extend(with_retries(super().embed_documents, texts[i:i + EMBED_BATCH]))
            return out

    return BatchedOllamaEmbeddings(model=model, base_url=base_url)


def with_retries(fn, *args, attempts: int = 3, wait: float = 20, **kwargs):
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if attempt == attempts:
                raise
            print(f"\n    [!] {type(e).__name__}: {str(e)[:120]} - retry {attempt}/{attempts - 1} in {wait:.0f}s")
            time.sleep(wait)


def chunk_id(collection: str, ch: Dict) -> str:
    # The vector store upserts by id across ALL collections, so the collection is part of the id.
    return str(uuid.uuid5(ID_NAMESPACE, f"{collection}|{ch['source']}|{ch['page']}|{ch['chunk_index']}"))


def index(mode: str, out_dir: str, collection: str, replace: bool, resume: bool, headers: bool) -> None:
    from sqlalchemy import create_engine, text as sql
    from langchain_postgres import PGVector
    from core.config import DATABASE_URL, EMBEDDING_MODEL, OLLAMA_BASE_URL

    if collection == ORIGINAL_COLLECTION:
        sys.exit(f"[!] '{ORIGINAL_COLLECTION}' is the original knowledge base; choose another --collection.")
    chunks_path = os.path.join(out_dir, "chunks.jsonl")
    if not os.path.exists(chunks_path):
        sys.exit(f"[!] {chunks_path} not found; run: python -m core.ingestion_v2 extract --mode {mode}")
    chunks = [json.loads(l) for l in open(chunks_path, encoding="utf-8")]
    pages_by_doc = {d["source"]: d["pages"] for d in map(json.loads, open(os.path.join(out_dir, "pages.jsonl"), encoding="utf-8"))}
    titles = json.load(open(TITLES_PATH, encoding="utf-8"))

    embedder = batched_embedder(EMBEDDING_MODEL, OLLAMA_BASE_URL)
    extractor = FixedMacedonianExtractor(embedding_cli=embedder)
    store = PGVector(embeddings=embedder, collection_name=collection, connection=DATABASE_URL, use_jsonb=True)

    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        existing = {r[0] for r in conn.execute(sql(
            "SELECT e.id FROM langchain_pg_embedding e JOIN langchain_pg_collection c "
            "ON e.collection_id = c.uuid WHERE c.name = :n"), {"n": collection})}
    if existing and not (replace or resume):
        sys.exit(f"[!] Collection '{collection}' already has {len(existing)} chunks. "
                 f"Use --resume to finish an interrupted run, or --replace to rebuild it.")
    if existing and replace:
        print(f"[index] --replace: deleting {len(existing)} chunks of '{collection}'")
        store.delete_collection()
        store.create_collection()
        existing = set()

    by_doc: Dict[str, List[Dict]] = {}
    for ch in chunks:
        by_doc.setdefault(ch["source"], []).append(ch)
    print(f"[index] {len(chunks)} chunks from {len(by_doc)} PDFs -> collection '{collection}' "
          f"(embeddings: {EMBEDDING_MODEL} @ {OLLAMA_BASE_URL}, headers={'on' if headers else 'off'})")

    done = 0
    for n, (source, doc_chunks) in enumerate(by_doc.items(), 1):
        ids = [chunk_id(collection, ch) for ch in doc_chunks]
        if resume and all(i in existing for i in ids):
            done += len(ids)
            continue
        t0 = time.time()
        fname = os.path.basename(source)
        title = titles.get(fname, "")

        # Chunk keywords (Path 4): profile built on the whole document's pages, as in core/ingestion.py.
        pages = pages_by_doc[source]
        profile = with_retries(extractor.build_doc_profile, " ".join(pages),
                               max_candidates=len(pages) * 50, debug=False)
        keywords = [with_retries(extractor.extract_keywords_for_chunk, ch["text"], profile, top_k=5)
                    for ch in doc_chunks]

        texts = [(f"[Документ: {title}]\n{ch['text']}" if headers and title else ch["text"]) for ch in doc_chunks]
        vectors = with_retries(embedder.embed_documents, texts)
        metadatas = [{
            "source": ch["source"], "page": ch["page"], "chunk_index": ch["chunk_index"], "title": title,
            "pdf_kind": ch["pdf_kind"], "text_source": ch["text_source"], "ingest_mode": mode,
            "keywords": {k: float(v) for k, v in kw.items()},
        } for ch, kw in zip(doc_chunks, keywords)]
        with_retries(store.add_embeddings, texts=texts, embeddings=vectors, metadatas=metadatas, ids=ids)

        done += len(ids)
        print(f"  [{n:3d}/{len(by_doc)}] {len(ids):3d} chunks {time.time() - t0:5.1f}s  {fname[:60]}")

    print(f"[index] done: {done} chunks in '{collection}'. "
          f"To use it: set COLLECTION_NAME={collection} in .env")


# =============================================================== CLI
def main():
    parser = argparse.ArgumentParser(description="Ingestion v2 (see module docstring).")
    sub = parser.add_subparsers(dest="step", required=True)
    for name in ("extract", "index"):
        p = sub.add_parser(name)
        p.add_argument("--mode", choices=["ocr", "rules", "raw"], default="ocr")
        p.add_argument("--out", default="", help="Output folder (default: data/ingest/<mode>).")
        if name == "index":
            p.add_argument("--collection", default="agriculture_knowledge_v2",
                           help="Collection to build (default: agriculture_knowledge_v2).")
            p.add_argument("--replace", action="store_true", help="Delete this collection's chunks first.")
            p.add_argument("--resume", action="store_true", help="Skip PDFs already fully indexed.")
            p.add_argument("--no-headers", action="store_true", help="Do not prefix chunks with the document title.")
    args = parser.parse_args()
    out_dir = args.out or os.path.join(OUT_ROOT, args.mode)

    if args.step == "extract":
        extract(args.mode, out_dir)
    else:
        index(args.mode, out_dir, args.collection, args.replace, args.resume, headers=not args.no_headers)


if __name__ == "__main__":
    main()
