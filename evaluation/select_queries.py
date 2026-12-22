"""Evaluation stage, E1 and E2: turn 781 candidate queries into the final set by the votes of five judges.

    python evaluation/select_queries.py            # check: the result equals evaluation/queries.csv
    python evaluation/select_queries.py --write    # rewrite evaluation/queries.csv

Rules, fixed before the votes were read ("majority" = more than half of the judges who answered the item):
    everyday, sentence      majority O: keep. Majority X: drop. Otherwise the judges vote on the revised
                            versions they proposed; a version with a majority is used, else the query is dropped.
    title_word              majority O: keep.
    intro_word, manual_word the candidate word chosen by a majority is used, else the dataset is dropped.
An item needs answers from at least three judges. Prompts: evaluation/prompts.md.
Agreement is Fleiss' kappa over the items that every judge answered.

The votes of one judge, K-EXAONE, are not published (see README.md). Without them the script checks what
the four published judges settle on their own: decisions that no fifth vote could change. The full
selection runs when the missing file is present at data/votes/k_exaone.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
UNPUBLISHED = HERE.parent / "data" / "votes" / "k_exaone.jsonl"
MIN_JUDGES = 3
NONE = "없음"


def read_csv(name: str) -> list[dict]:
    with open(HERE / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_votes() -> dict[str, dict[tuple[str, str], dict]]:
    """judge -> {(task, item key): answer}"""
    out = {}
    files = [*(HERE / "votes").glob("*.jsonl"), *([UNPUBLISHED] if UNPUBLISHED.exists() else [])]
    for p in sorted(files, key=lambda x: x.name):
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
        out[p.stem] = {(r["task"], r["key"]): r for r in rows}
    return out


def label(value) -> str:
    """O, X or 수정, whatever symbol the judge used."""
    t = str(value or "").strip().strip('"').upper()
    return {"○": "O", "0": "O", "YES": "O", "×": "X", "NO": "X", "FIX": "수정"}.get(t, t)


def majority(labels: list[str]) -> str | None:
    if len(labels) < MIN_JUDGES:
        return None
    best, count = Counter(labels).most_common(1)[0]
    return best if count > len(labels) / 2 else None


def fleiss_kappa(table: list[list[str]]) -> float:
    n = len(table[0])
    counts = [Counter(row) for row in table]
    share = Counter()
    for c in counts:
        share.update(c)
    observed = sum((sum(x * x for x in c.values()) - n) / (n * (n - 1)) for c in counts) / len(table)
    expected = sum((x / (len(table) * n)) ** 2 for x in share.values())
    return (observed - expected) / (1 - expected)


def select() -> tuple[list[dict], dict[str, tuple[int, int, float]]]:
    """(final queries, {type: (candidates, kept, kappa)})"""
    votes = load_votes()
    answers = lambda task, key: [v[task, key] for v in votes.values() if (task, key) in v]   # noqa: E731
    final: list[dict] = []
    stats: dict[str, tuple[int, int, float]] = {}

    def finish(kind: str, n: int, kept: list[dict], table: list[list[str]]) -> None:
        final.extend({"type": kind, **k} for k in kept)
        stats[kind] = (n, len(kept), fleiss_kappa([t for t in table if len(t) == len(votes)]))

    written = read_csv("candidates/written_queries.csv")
    for kind in ("everyday", "sentence"):
        kept, table = [], []
        for item in written:
            i, query = item["dataset_id"], item[kind]
            got = answers("written_queries", i)
            labels = [label(a.get(kind)) for a in got]
            table.append(labels)
            if len(got) < MIN_JUDGES:
                continue
            decision = majority(labels)
            if decision not in ("O", "X"):
                revised = {str(a.get(f"{kind}_fix") or "").strip() for a in got} - {"", query}
                picks = [str(a.get("pick", "")).strip() for a in answers("revised_queries", f"{i}|{kind}")]
                query = majority([p if p in revised else NONE for p in picks])
                decision = "O" if query and query != NONE else "X"
            if decision == "O":
                kept.append({"query": query, "expected_id": i})
        finish(kind, len(written), kept, table)

    words = read_csv("candidates/title_words.csv")
    table = [[label(a.get("verdict")) for a in answers("title_words", w["word"])] for w in words]
    finish("title_word", len(words), [{"query": w["word"], "expected_id": w["dataset_ids"]}
                                      for w, t in zip(words, table) if majority(t) == "O"], table)

    for kind in ("intro_word", "manual_word"):
        items = read_csv(f"candidates/{kind}s.csv")
        kept, table = [], []
        for item in items:
            choice = item["words"].split("|")
            picks = [str(a.get("pick", "")).strip() for a in answers(f"{kind}s", item["dataset_id"])]
            table.append([p if p in choice else NONE for p in picks])
            word = majority(table[-1])
            if word and word != NONE:
                kept.append({"query": word, "expected_id": item["dataset_id"]})
        finish(kind, len(items), kept, table)
    return final, stats


def settled(labels: list[str]) -> str | None:
    """The majority that stands whatever one more judge says, else None."""
    if len(labels) < MIN_JUDGES:
        return None
    best, count = Counter(labels).most_common(1)[0]
    return best if count > (len(labels) + 1) / 2 else None


def check_published() -> dict[str, tuple[int, int, int]]:
    """{type: (candidates, settled by the published votes, settled but different from queries.csv)}"""
    votes = load_votes()
    answers = lambda task, key: [v[task, key] for v in votes.values() if (task, key) in v]   # noqa: E731
    final = {(q["type"], q["expected_id"], q["query"]) for q in read_csv("queries.csv")}
    ids = {(kind, i) for kind, i, _ in final}
    words = {q for kind, _, q in final if kind == "title_word"}
    out = {}

    def count(kind: str, results: list[bool | None]) -> None:
        out[kind] = (len(results), sum(r is not None for r in results), sum(r is False for r in results))

    written = read_csv("candidates/written_queries.csv")
    for kind in ("everyday", "sentence"):
        res: list[bool | None] = []
        for item in written:
            i = item["dataset_id"]
            decision = settled([label(a.get(kind)) for a in answers("written_queries", i)])
            res.append({"O": (kind, i, item[kind]) in final, "X": (kind, i) not in ids}.get(decision))
        count(kind, res)

    res = []
    for w in read_csv("candidates/title_words.csv"):
        decision = settled([label(a.get("verdict")) for a in answers("title_words", w["word"])])
        res.append(None if decision is None else (decision == "O") == (w["word"] in words))
    count("title_word", res)

    for kind in ("intro_word", "manual_word"):
        res = []
        for item in read_csv(f"candidates/{kind}s.csv"):
            i, choice = item["dataset_id"], item["words"].split("|")
            picks = [str(a.get("pick", "")).strip() for a in answers(f"{kind}s", i)]
            word = settled([p if p in choice else NONE for p in picks])
            res.append(None if word is None else (kind, i) not in ids if word == NONE else (kind, i, word) in final)
        count(kind, res)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="rewrite evaluation/queries.csv")
    args = ap.parse_args()
    if not UNPUBLISHED.exists():
        if args.write:
            raise SystemExit("--write needs the votes of all five judges")
        checked = check_published()
        for kind, (n, fixed, wrong) in checked.items():
            print(f"{kind:12} candidates {n:3}  settled by the four published judges {fixed:3}  different {wrong}")
        n, fixed, wrong = (sum(x) for x in zip(*checked.values()))
        print(f"{'total':12} candidates {n}  settled {fixed}  different {wrong}")
        print("the other decisions also depend on the unpublished votes of the fifth judge")
        if wrong:
            raise SystemExit("a settled decision differs from evaluation/queries.csv")
        return
    final, stats = select()
    for kind, (n, kept, kappa) in stats.items():
        print(f"{kind:12} candidates {n:3}  kept {kept:3}  Fleiss' kappa {kappa:.2f}")
    print(f"{'total':12} candidates {sum(s[0] for s in stats.values())}  kept {len(final)}")
    if args.write:
        with open(HERE / "queries.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, ["type", "query", "expected_id"], lineterminator="\n")
            w.writeheader()
            w.writerows(final)
    elif final != read_csv("queries.csv"):
        raise SystemExit("the selection differs from evaluation/queries.csv")
    else:
        print("same as evaluation/queries.csv")


if __name__ == "__main__":
    main()
