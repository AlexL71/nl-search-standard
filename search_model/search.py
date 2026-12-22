"""Hybrid search (requirements P2 and P3).

Four ranked lists are combined with weighted reciprocal rank fusion, score = sum of w / (k + rank):
    metadata documents by vector, chunks by vector, metadata documents by keyword, chunks by keyword.
A dataset takes the rank of its best chunk. The keyword weight depends on the number of query words.

Run from the repository root:
    python -m search_model.search "어린이 한국어 목소리 녹음" --top 5
    python -m search_model.search "폐수" --method keyword
"""
from __future__ import annotations

import argparse
import json

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from search_model.config import load_config
from search_model.embed import QUERY, embed
from search_model.index import index_dir, tokenize

METHODS = ("proposed", "keyword", "vector", "fixed_weights")


class _Unit:
    """One kind of search unit (metadata documents or chunks) with its vector and keyword index."""

    def __init__(self, rows: list[dict], vecs: np.ndarray):
        self.ids = [r["dataset_id"] for r in rows]
        self.vectors = faiss.IndexFlatIP(vecs.shape[1])
        self.vectors.add(np.ascontiguousarray(vecs))
        self.bm25 = BM25Okapi([r["tokens"] for r in rows])

    def by_vector(self, q: np.ndarray, n: int) -> list[str]:
        _, idx = self.vectors.search(q, min(n, len(self.ids)))
        return [self.ids[j] for j in idx[0]]

    def by_keyword(self, tokens: list[str], n: int) -> list[str]:
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        return [self.ids[j] for j in np.argsort(-scores)[:n] if scores[j] > 0]


class SearchIndex:
    def __init__(self, documents: str = "metadata", chunk_kinds: tuple[str, ...] = ("page", "manual")):
        """`documents` and `chunk_kinds` are changed only for the ablation (requirement E4)."""
        self.cfg = load_config()
        d = index_dir(self.cfg, documents)

        def load(name: str, keep) -> tuple[list[dict], np.ndarray]:
            rows = [json.loads(x) for x in (d / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
            index = faiss.deserialize_index(np.frombuffer((d / f"{name}.faiss").read_bytes(), dtype=np.uint8))
            sel = [j for j, r in enumerate(rows) if keep(r)]
            return [rows[j] for j in sel], index.reconstruct_n(0, index.ntotal)[sel]

        docs, vecs = load("documents", lambda r: True)
        self.titles = {r["dataset_id"]: r["title"] for r in docs}
        self.documents = _Unit(docs, vecs)
        self.chunks = _Unit(*load("chunks", lambda r: r["kind"] in chunk_kinds))

    def search(self, query: str, top_k: int | None = None, method: str = "proposed") -> list[tuple[str, float]]:
        """[(dataset id, score)], best first."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        f = self.cfg["fusion"]
        tokens, n = tokenize(query, self.cfg), f["candidates"]
        single = len(tokens) <= 1 and method == "proposed"
        w_vec, w_key = f["vector_weight"], f["keyword_weight_single_word"] if single else f["keyword_weight"]
        lists: list[tuple[float, list[str]]] = []
        if method != "keyword":
            q = embed([query], QUERY, self.cfg)
            lists += [(w_vec, self.documents.by_vector(q, n)), (w_vec, self.chunks.by_vector(q, n))]
        if method != "vector":
            lists += [(w_key, self.documents.by_keyword(tokens, n)), (w_key, self.chunks.by_keyword(tokens, n))]
        score: dict[str, float] = {}
        for w, ranked in lists:
            for rank, i in enumerate(dict.fromkeys(ranked), 1):       # best place of each dataset
                score[i] = score.get(i, 0.0) + w / (f["k"] + rank)
        return sorted(score.items(), key=lambda x: -x[1])[:top_k or f["top_k"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--method", choices=METHODS, default="proposed")
    a = ap.parse_args()
    index = SearchIndex()
    for rank, (i, score) in enumerate(index.search(a.query, a.top, a.method), 1):
        print(f"{rank:2d}. {score:.4f}  {i:>6}  {index.titles[i]}")


if __name__ == "__main__":
    main()
