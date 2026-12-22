"""Offline checks: no API key, no index and no portal text needed.  python -m pytest -q"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "evaluation")]
import evaluate                                             # noqa: E402
import pytest                                               # noqa: E402
import select_queries                                       # noqa: E402
from search_model import documents                          # noqa: E402
from search_model.config import load_config, load_yaml      # noqa: E402


def test_published_votes_agree_with_the_queries(monkeypatch):
    monkeypatch.setattr(select_queries, "UNPUBLISHED", ROOT / "data/votes/absent.jsonl")
    assert len(select_queries.load_votes()) == 4
    n, settled, wrong = (sum(x) for x in zip(*select_queries.check_published().values()))
    assert (n, settled, wrong) == (781, 692, 0)


@pytest.mark.skipif(not select_queries.UNPUBLISHED.exists(), reason="the votes of one judge are not published")
def test_all_votes_give_the_published_queries():
    final, stats = select_queries.select()
    assert final == select_queries.read_csv("queries.csv")
    assert {k: (n, kept, round(kappa, 2)) for k, (n, kept, kappa) in stats.items()} == {
        "everyday": (150, 148, 0.12), "sentence": (150, 147, 0.46), "title_word": (212, 122, 0.72),
        "intro_word": (149, 78, 0.55), "manual_word": (120, 19, 0.36)}


def test_rankings_give_the_paper_table():
    res = evaluate.Results(ROOT / "evaluation/results/rankings.jsonl")
    table = {s: [f"{x:.0%}" for x in res.rates(s)] for s in evaluate.MAIN}
    assert table == {"aihub": ["14%", "0%", "15%", "100%", "5%", "27%"],
                     "keyword": ["93%", "86%", "90%", "96%", "89%", "91%"],
                     "vector": ["99%", "100%", "84%", "83%", "58%", "85%"],
                     "proposed": ["99%", "100%", "96%", "100%", "74%", "94%"]}


def test_mcnemar_exact():
    assert evaluate.mcnemar([True] * 5, [False] * 5) == (5, 0, 0.0625)
    assert evaluate.mcnemar([True], [True]) == (0, 0, 1.0)


def test_example_record_follows_the_schema():
    schema = json.loads((ROOT / "metadata/schema.json").read_text(encoding="utf-8"))
    record = json.loads((ROOT / "metadata/examples/74.json").read_text(encoding="utf-8"))
    assert set(record) == set(schema["required"]) == set(schema["properties"])
    subjects, tasks = load_yaml("subjects.yaml")["subjects"], load_yaml("tasks.yaml")["tasks"]
    assert len(subjects) == 53
    text = documents.metadata_document(record, subjects, tasks)
    assert text.startswith(record["title_ko"]) and "객체" not in subjects


def test_chunks_respect_the_size_limit_and_drop_contacts():
    c = load_config()["chunk"]
    source = {"dataset_id": "1", "title": "시험", "manual": "",
              "page": {"개요": "\n".join(["데이터 개요", "문의 02-1234-5678", *(f"{i}번째 줄의 내용입니다." for i in range(400))]),
                       "저작도구": "검색하지 않는 부분입니다."}}
    got = documents.chunks(source, c)
    assert len(got) > 1 and all(len(x["text"]) <= c["max_chars"] + 20 for x in got)
    assert not any("1234" in x["text"] or "검색하지 않는" in x["text"] for x in got)
