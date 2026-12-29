from pathlib import Path
import json
import os
import statistics

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
import tiktoken

DOC_PATH = Path(os.environ.get(
    "SOURCE_DOCX",
    r"D:\workCode\发版文档2026\09财政部资料\02技术标准\预算管理一体化系统技术标准V2.0（20240809版-带修订说明）\3.下册.docx",
))
OUT_PATH = Path(__file__).parent / "data" / "chunks.json"

MAX_TOKENS = 800
OVERLAP_TOKENS = 100
enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(enc.encode(text))


def iter_blocks(document):
    """Yield Paragraph and Table objects in the original document order."""
    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def normalized_cells(row) -> list[str]:
    return [cell.text.strip().replace("\n", " ") for cell in row.cells]


def make_path(current: dict, group: str = "") -> str:
    parts = [current[level] for level in range(1, 5) if current.get(level)]
    if group:
        parts.append(group)
    return " > ".join(parts)


doc = Document(DOC_PATH)
current = {1: "", 2: "", 3: "", 4: ""}
started = False
records = []

# 1. Convert paragraphs and table rows to small records, keeping their heading path.
for block in iter_blocks(doc):
    if isinstance(block, Paragraph):
        text = block.text.strip()
        style = block.style.name

        if style.startswith("Heading "):
            level = int(style.split()[-1])
            current[level] = text
            for lower in range(level + 1, 5):
                current[lower] = ""
            started = True
            continue

        if not started or not text:
            continue
        if style.startswith("toc") or style.startswith("footnote"):
            continue

        records.append({
            "kind": "paragraph",
            "path": make_path(current),
            "text": text,
        })

    else:
        if not started:
            continue

        rows = [normalized_cells(row) for row in block.rows]
        if not rows:
            continue

        header = rows[0]
        group = ""

        for row in rows[1:]:
            if not any(row):
                continue

            # Rows where every cell is the same are merged group headings,
            # e.g. "一、单位信息要素". They describe the following rows.
            if len(set(row)) == 1 and row[0]:
                group = row[0]
                continue

            if row == header:
                continue

            parts = [f"{name}：{value}" for name, value in zip(header, row) if value]
            if not parts:
                continue

            prefix = f"分组：{group}；" if group else ""
            records.append({
                "kind": "table_row",
                "path": make_path(current, group),
                "text": prefix + "；".join(parts),
            })

for index, record in enumerate(records, start=1):
    record["id"] = f"r{index:05d}"


def render(record_ids) -> str:
    """Build chunk text and insert a source heading whenever the path changes."""
    parts = []
    last_path = None
    for index in record_ids:
        record = records[index]
        if record["path"] != last_path:
            parts.append(f"【来源：{record['path']}】")
            last_path = record["path"]
        parts.append(record["text"])
    return "\n".join(parts)


# 2. Greedily combine records into chunks <= 800 tokens.
#    Start each next chunk with as many tail records of the previous chunk
#    as fit in ~100 tokens; if even the last record is >100 tokens, include
#    that last record so adjacent chunks still overlap.
chunks = []
start = 0
n = len(records)

while start < n:
    end = start
    while end < n:
        if count_tokens(render(range(start, end + 1))) > MAX_TOKENS:
            break
        end += 1

    if end == start:  # Safety for a single oversized record (not hit on this document)
        end = start + 1

    ids = list(range(start, end))
    text = render(ids)
    chunks.append({
        "id": f"chunk-{len(chunks) + 1:04d}",
        "text": text,
        "sources": list(dict.fromkeys(records[i]["path"] for i in ids)),
        "record_ids": [records[i]["id"] for i in ids],
        "token_count": count_tokens(text),
        "source_file": DOC_PATH.name,
    })

    if end >= n:
        break

    overlap_start = end
    for j in range(end - 1, start - 1, -1):
        if count_tokens(render(range(j, end))) <= OVERLAP_TOKENS:
            overlap_start = j
        else:
            break
    if overlap_start == end:
        overlap_start = end - 1

    start = overlap_start

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

token_counts = [chunk["token_count"] for chunk in chunks]
overlap_pairs = sum(
    bool(set(a["record_ids"]) & set(b["record_ids"]))
    for a, b in zip(chunks, chunks[1:])
)

print("records:", len(records))
print("chunks:", len(chunks))
print("token min / median / max:", min(token_counts), statistics.median(token_counts), max(token_counts))
print("chunks in 500~800:", sum(500 <= value <= 800 for value in token_counts))
print("adjacent chunks with overlap:", overlap_pairs, "/", len(chunks) - 1)
print("saved:", OUT_PATH)
print("\nFirst chunk preview:")
print(chunks[0]["text"][:500])
print("\nFirst chunk sources:")
for source in chunks[0]["sources"]:
    print("-", source)
print("\nFirst chunk record overlap with chunk 2:")
print(sorted(set(chunks[0]["record_ids"]) & set(chunks[1]["record_ids"])))
