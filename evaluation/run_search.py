"""Run every search method on the evaluation queries (needs an index, see README.md).

    python evaluation/run_search.py                       # -> evaluation/results/my_rankings.jsonl
    python evaluation/run_search.py --check               # also compare with the published rankings
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from search_model.config import load_config            # noqa: E402
from search_model.embed import QUERY, embed            # noqa: E402
from search_model.index import index_dir               # noqa: E402
from search_model.search import METHODS, SearchIndex   # noqa: E402

TOP = 20


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "results/my_rankings.jsonl")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    with open(HERE / "queries.csv", encoding="utf-8", newline="") as f:
        queries = list(dict.fromkeys(r["query"] for r in csv.DictReader(f)))
    cfg = load_config()
    embed(queries, QUERY, cfg, progress=True)             # all query vectors in a few batched requests
    out: dict[str, dict] = {q: {"query": q} for q in queries}

    def run(name: str, index: SearchIndex, method: str) -> None:
        for q in queries:
            out[q][name] = [i for i, _ in index.search(q, TOP, method)]
        print(name, "done", flush=True)

    index = SearchIndex()
    for method in METHODS:
        run(method, index, method)
    run("without_manuals", SearchIndex(chunk_kinds=("page",)), "fixed_weights")
    if index_dir(cfg, "source_text").exists():
        run("source_text_document", SearchIndex(documents="source_text"), "fixed_weights")
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out.values()), encoding="utf-8")
    print("saved", args.out.name)
    if args.check:
        published = [json.loads(x) for x in (HERE / "results/rankings.jsonl").read_text(encoding="utf-8").splitlines()]
        for name in [k for k in out[queries[0]] if k != "query"]:
            same = sum(out[p["query"]][name] == p[name] for p in published)
            print(f"{name:22} same top {TOP} for {same} of {len(published)} queries")


if __name__ == "__main__":
    main()
