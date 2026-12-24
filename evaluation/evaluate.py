"""Evaluation stage, E3 and E4: recompute the results in the paper from the published rankings.

    python evaluation/evaluate.py                             # prints and writes evaluation/results/report.md
    python evaluation/evaluate.py --rankings my.jsonl         # the same report for your own rankings

Needs only the standard library, no API key and no index. Measures:
    title_word         Hit@1:  the first result is correct
    all other types    Hit@10: a correct dataset is among the first ten
    A word query can have several correct datasets; one of them is enough.
    significance                            two-sided exact McNemar test on paired queries
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TYPES = {"everyday": "일상어", "sentence": "문장", "title_word": "제목 단어", "intro_word": "소개 글 단어",
         "manual_word": "설명서 단어"}
MAIN = {"aihub": "AI Hub 검색", "keyword": "키워드 검색", "vector": "벡터 검색", "proposed": "제안 모델"}
ABLATION = {"proposed": "제안 모델", "fixed_weights": "단어 수에 따른 조정 없음", "without_manuals": "설명서 제외",
            "source_text_document": "메타데이터 문서를 원문 정보로 대체"}
EXAMPLES = ["어린이 한국어 목소리 녹음", "농작물 밭 벌레 사진", "스트레칭", "궁서"]


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path: Path) -> dict[str, dict]:
    return {r["query"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """(only a correct, only b correct, two-sided exact p)"""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    return only_a, only_b, p


class Results:
    def __init__(self, rankings: Path):
        self.queries = read_csv(HERE / "queries.csv")
        self.ranked = read_jsonl(rankings)
        self.aihub = read_jsonl(HERE / "results/aihub_search.jsonl")

    def ids(self, system: str, query: str) -> list[str]:
        return self.aihub[query]["ids"] if system == "aihub" else self.ranked[query][system]

    def hits(self, system: str, kind: str | None = None, rows: list[dict] | None = None,
             only: set[str] | None = None) -> list[bool]:
        """One True or False per query. `only` keeps just these dataset ids in the ranking."""
        out = []
        for r in self.queries if rows is None else rows:
            if kind and r["type"] != kind:
                continue
            got = [i for i in self.ids(system, r["query"]) if only is None or i in only]
            k = 1 if r["type"] == "title_word" else 10
            out.append(bool(set(got[:k]) & set(r["expected_id"].split("|"))))
        return out

    def rates(self, system: str, **kw) -> list[float]:
        """Hit rate per query type, then the plain mean of the five types."""
        v = [sum(h) / len(h) for h in (self.hits(system, t, **kw) for t in TYPES)]
        return v + [sum(v) / len(v)]


def p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows]] + [""]


def report(res: Results) -> str:
    n = {t: len(res.hits("proposed", t)) for t in TYPES}
    out = ["# 평가 결과", "", f"질의 {sum(n.values())}개. 제목 단어는 Hit@1, 나머지는 Hit@10.", "",
           "## 검색 방식별 성능 (논문 표 6)", ""]
    rate = {s: res.rates(s) for s in MAIN}
    out += table(["질의 유형", "질의 수", *MAIN.values()],
                 [[name, str(n.get(t, "")), *(f"{rate[s][j]:.0%}" for s in MAIN)]
                  for j, (t, name) in enumerate([*TYPES.items(), ("", "평균")])])
    zero = [(name, [not res.ids("aihub", r["query"]) for r in res.queries if r["type"] == t]) for t, name in TYPES.items()]
    out += ["AI Hub 검색에서 결과가 없었던 질의: " + ", ".join(f"{a} {sum(b) / len(b):.0%}" for a, b in zero) + ".", ""]

    out += ["## 유의성 (McNemar 검정)", ""]
    rows = [(f"{TYPES[t]}: 제안 모델과 AI Hub 검색", mcnemar(res.hits("proposed", t), res.hits("aihub", t))) for t in TYPES]
    rows += [(f"{TYPES[t]}: 제안 모델과 {MAIN[s]}", mcnemar(res.hits("proposed", t), res.hits(s, t)))
             for t in ("title_word", "intro_word", "manual_word") for s in ("keyword", "vector")]
    rows += [(f"전체 질의: 제안 모델과 {MAIN[s]}", mcnemar(res.hits("proposed"), res.hits(s))) for s in ("aihub", "keyword", "vector")]
    out += table(["비교", "앞만 정답", "뒤만 정답", "p"], [[a, str(x), str(y), p_text(p)] for a, (x, y, p) in rows])

    out += ["## 구성 요소를 바꾼 비교", ""]
    rate = {s: res.rates(s) for s in ABLATION}
    out += table(["구성", *TYPES.values(), "평균"], [[name, *(f"{x:.0%}" for x in rate[s])] for s, name in ABLATION.items()])
    # Manuals and metadata documents were removed from the version with fixed weights, so that version is the reference.
    for s in ("without_manuals", "source_text_document"):
        a, b, p = mcnemar(res.hits("fixed_weights"), res.hits(s))
        out += [f"단어 수에 따른 조정이 없는 모델과 '{ABLATION[s]}'의 비교(전체 질의): 앞만 정답 {a}, 뒤만 정답 {b}, {p_text(p)}.", ""]

    a, b, p = mcnemar(res.hits("fixed_weights", "manual_word"), res.hits("without_manuals", "manual_word"))
    out += [f"같은 모델과 '{ABLATION['without_manuals']}'의 비교(설명서 단어): 앞만 정답 {a}, 뒤만 정답 {b}, {p_text(p)}.", ""]

    out += ["## 정답 순위 예시 (논문 표 2)", ""]
    want = {r["query"]: set(r["expected_id"].split("|")) for r in res.queries}
    place = lambda s, q: next((str(k) for k, i in enumerate(res.ids(s, q), 1) if i in want[q]), "20위 밖")   # noqa: E731
    out += table(["질의", "키워드 검색", "벡터 검색", "제안 모델"],
                 [[q, *(place(s, q) for s in ("keyword", "vector", "proposed"))] for q in EXAMPLES])

    out += ["## 확인", ""]
    known = set((HERE.parent / "metadata/dataset_ids.txt").read_text(encoding="utf-8").split())
    a, b = res.rates("aihub"), res.rates("aihub", only=known)
    out += [f"AI Hub 결과에서 수집 이후 공개된 데이터셋을 제외하면 가장 크게 바뀌는 값은 {max(abs(x - y) for x, y in zip(a, b)) * 100:.1f}%p이다.", ""]
    dev = read_csv(HERE / "development/word_count_rule.csv")
    used = {r["query"] for r in dev} | {r["expected_id"] for r in dev}
    rows = [r for r in res.queries if r["type"] == "title_word" or not {r["query"], *r["expected_id"].split("|")} & used]
    gone = {TYPES[t]: n[t] - len(res.hits("proposed", t, rows=rows)) for t in TYPES}
    out += ["개발용 질의와 단어나 정답 데이터셋이 겹치는 질의(" + ", ".join(f"{k} {v}개" for k, v in gone.items() if v) + ")를 제외한 평균: "
            + ", ".join(f"{name} {res.rates(s, rows=rows)[-1]:.0%}" for s, name in MAIN.items()) + ".", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rankings", type=Path, default=HERE / "results/rankings.jsonl")
    args = ap.parse_args()
    text = report(Results(args.rankings))
    print(text)
    out = HERE / "results/report.md" if args.rankings == HERE / "results/rankings.jsonl" else args.rankings.with_suffix(".report.md")
    out.write_text(text, encoding="utf-8", newline="\n")
    print("saved", out.name)


if __name__ == "__main__":
    main()
