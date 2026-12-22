"""Build the index: metadata documents and chunks, each with vectors (FAISS) and keyword tokens (BM25).

Run from the repository root:
    python -m search_model.index                             # data/records + data/sources -> data/index
    python -m search_model.index --documents source_text     # ablation -> data/index_source_text
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import faiss
import numpy as np

from search_model import documents
from search_model.config import load_config, load_yaml
from search_model.embed import DOCUMENT, embed

# Kiwi part-of-speech tags kept as keywords: nouns, verb and adjective stems, roots, foreign words, Chinese, numbers.
KEEP_TAGS = ("NN", "NR", "NP", "VV", "VA", "XR", "SL", "SH", "SN")
_kiwi = None


def tokenize(text: str, cfg: dict) -> list[str]:
    """Lower-cased keywords of a Korean or English text without the stop words in config/search.yaml."""
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi = Kiwi()
    k = cfg["keyword"]
    stop = {str(w).lower() for w in k["stopwords_en"] + k["stopwords_ko"]}
    out = []
    for t in _kiwi.tokenize(text):
        if not t.tag.startswith(KEEP_TAGS):
            continue
        w = t.form.lower()
        if k["fold_plural_en"] and t.tag == "SL" and len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if w not in stop:
            out.append(w)
    return out


def index_dir(cfg: dict, kind: str) -> Path:
    base = cfg["paths"]["index"]
    return base if kind == "metadata" else base.with_name(f"{base.name}_{kind}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--documents", choices=["metadata", "source_text"], default="metadata")
    kind = ap.parse_args().documents
    cfg = load_config()
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))     # noqa: E731
    ids = sorted((p.stem for p in cfg["paths"]["sources"].glob("*.json")), key=int)
    if not ids:
        raise SystemExit(f"no source files in {cfg['paths']['sources']}; see README.md for the format")
    subjects, tasks = load_yaml("subjects.yaml")["subjects"], load_yaml("tasks.yaml")["tasks"]
    docs, pieces = [], []
    for i in ids:
        source = read(cfg["paths"]["sources"] / f"{i}.json")
        pieces += documents.chunks(source, cfg["chunk"])
        text = (documents.source_text_document(source) if kind == "source_text" else
                documents.metadata_document(read(cfg["paths"]["records"] / f"{i}.json"), subjects, tasks))
        docs.append({"dataset_id": i, "title": source["title"], "text": text})
    out = index_dir(cfg, kind)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("documents", docs), ("chunks", pieces)):
        texts = [r["text"] for r in rows]
        vecs = embed(texts, DOCUMENT, cfg, progress=True)
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(np.ascontiguousarray(vecs))
        # bytes are written in Python because FAISS cannot open non-ASCII Windows paths
        (out / f"{name}.faiss").write_bytes(faiss.serialize_index(index).tobytes())
        for r, text in zip(rows, texts):
            r["tokens"] = tokenize(text, cfg)
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{name}: {len(rows)} -> {out.name}/{name}.*")


if __name__ == "__main__":
    main()
