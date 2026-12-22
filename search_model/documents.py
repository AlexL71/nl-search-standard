"""Turn metadata records and source texts into search units (requirement P1).

  metadata document   one text per dataset: title, description, subjects, tasks, keywords, class examples ...
  chunk               a piece (about 1,200 characters) of the detail page or the data manual

Lines are collected until `target_chars`. A table (consecutive lines with " | ") is kept whole when it fits
`max_chars`; a longer one is split by rows with its header row repeated.
"""
from __future__ import annotations

import re

# Change-history rows and "... 다운로드" button labels: no search value.
_NOISE = re.compile(
    r"^(데이터 변경이력|데이터 히스토리|버전 \| 일자 \| 변경내용.*|일자 \| 변경내용.*"
    r"|v?\d+\.\d+(\.\d+)? \| \d{4}-\d{2}-\d{2}.*|\d{4}-\d{2}-\d{2} \| .*(개방|변경|삭제|추가|수정).*"
    r"|.{0,30}다운로드)$")
# Lines with an email address or a phone number (contact details of the builders) are dropped.
_CONTACT = re.compile(r"[A-Za-z][\w.-]*\s*@\s*[A-Za-z][\w-]{2,}|\b0\d{1,2}[\s.)-]*\d{3,4}[\s.-]*\d{4}\b")
_EMPTY_CELLS = re.compile(r"(\|\s*){2,}")


def _clean_lines(text: str, seen: set[str]) -> list[str]:
    """Drop 1-2 character fragments, contact lines, noise and lines already used for this dataset."""
    out = []
    for line in dict.fromkeys(x.strip() for x in text.splitlines()):
        if len(line) <= 2:
            continue
        line = _EMPTY_CELLS.sub("| ", line).strip()
        if line in seen or _CONTACT.search(line):
            continue
        seen.add(line)
        out.append(line)
    return [x for x in out if not _NOISE.match(x)]


def _is_table_row(line: str) -> bool:
    return line.startswith("|") or " | " in line


def _blocks(lines: list[str]) -> list[tuple[bool, list[str]]]:
    """Group lines into (is_table, lines) blocks."""
    out: list[tuple[bool, list[str]]] = []
    for line in lines:
        table = _is_table_row(line)
        if out and out[-1][0] == table:
            out[-1][1].append(line)
        else:
            out.append((table, [line]))
    return out


def split_lines(lines: list[str], c: dict) -> list[str]:
    """Cut a list of lines into chunk texts."""
    target, cap, overlap = c["target_chars"], c["max_chars"], c["overlap_lines"]
    chunks: list[list[str]] = []
    cur: list[str] = []
    n_new = 0                                       # lines in `cur` that are not overlap from the last chunk

    def size(ls: list[str]) -> int:
        return sum(len(x) + 1 for x in ls)

    def close(keep_tail: bool = False) -> None:
        nonlocal cur, n_new
        if n_new:
            chunks.append(cur)
        cur = [x for x in cur[-overlap:] if not _is_table_row(x)] if keep_tail and overlap else []
        n_new = 0

    piece = cap // 2                                # very long lines are cut into pieces of this size
    lines = [x[i:i + piece] for x in lines for i in range(0, len(x), piece)]
    for is_table, block in _blocks(lines):
        if is_table:
            if size(block) <= cap:
                if size(cur) + size(block) > cap:
                    close()
                cur.extend(block)
                n_new += len(block)
            else:                                   # long table: rows in parts, short header repeated
                close()
                head = [block[0]] if len(block[0]) <= cap // 4 else []
                part = list(head)
                for row in block[len(head):]:
                    if size(part) + len(row) + 1 > target and len(part) > len(head):
                        chunks.append(part)
                        part = list(head)
                    part.append(row)
                if len(part) > len(head):
                    chunks.append(part)
            if size(cur) >= target:
                close()
            continue
        for line in block:
            if size(cur) + len(line) + 1 > cap:
                close()
            cur.append(line)
            n_new += 1
            if size(cur) >= target:
                close(keep_tail=True)
    close()
    merged: list[str] = []                          # fold tiny leftovers into the previous chunk
    for text in ("\n".join(x) for x in chunks):
        if merged and len(text) < c["min_chars"] and len(merged[-1]) + len(text) + 1 <= cap:
            merged[-1] += "\n" + text
        else:
            merged.append(text)
    return merged


def chunks(source: dict, c: dict) -> list[dict]:
    """Chunks of one dataset: page sections first, then the manual. `kind` is "page" or "manual"."""
    seen: set[str] = set()
    out: list[dict] = []

    def add(kind: str, section: str, lines: list[str]) -> None:
        for text in split_lines(lines, c):
            out.append({"dataset_id": source["dataset_id"], "kind": kind, "section": section,
                        "text": f"{source['title']} | {section}\n{text}"})

    for name, text in source["page"].items():
        if name in c["skip_sections"]:
            continue
        lines = _clean_lines(text, seen)
        if sum(len(x) for x in lines[1:]) >= c["min_chars"]:       # lines[0] is the section heading
            add("page", name, lines)
    if source.get("manual"):
        add("manual", "데이터 설명서", _clean_lines(source["manual"], seen))
    return out


def metadata_document(record: dict, subjects: dict, tasks: dict) -> str:
    """One search text per dataset, built from its metadata record."""
    both = lambda items: ", ".join(f"{x['ko']} ({x['en']})" for x in items)   # noqa: E731
    parts = [
        f"{record['title_ko']} / {record['title_en']}",
        record["description_ko"], record["description_en"], record["sample_ko"],
        "분야 / domains: " + both(subjects[s] for s in record["subjects"]),
        "할 수 있는 일 / tasks: " + both(tasks[t] for t in record["tasks"]),
        "데이터 종류 / modalities: " + ", ".join(record["modalities"]),
        "키워드: " + ", ".join(record["keywords_ko"]), "keywords: " + ", ".join(record["keywords_en"]),
        "주제 / topics: " + both(record["free_topics"]),
    ]
    if record["class_examples"]:
        parts.append("클래스 예시 / classes: " + ", ".join(record["class_examples"]))
    if record["label_types"]:
        parts.append("라벨 / labels: " + ", ".join(record["label_types"]))
    return "\n".join(p for p in parts if p)


def source_text_document(source: dict) -> str:
    """The portal's own title, tags and intro in place of the metadata document (used only in the ablation)."""
    return "\n".join([source["title"], "태그: " + ", ".join(source["tags"]), "분야: " + source["field"],
                      "데이터 유형: " + source["data_type"], source["intro"]])
