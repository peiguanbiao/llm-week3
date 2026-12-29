from pathlib import Path

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

DOC_PATH = Path(
    r"D:\workCode\发版文档2026\09财政部资料\02技术标准\预算管理一体化系统技术标准V2.0（20240809版-带修订说明）\3.下册.docx"
)

doc = Document(DOC_PATH)


def iter_blocks(document):
    """按文档正文的原始顺序，依次产出段落或表格。"""
    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


current = {1: "", 2: "", 3: ""}
paragraphs = 0
tables = 0
shown_par = 0

for block in iter_blocks(doc):
    if isinstance(block, Paragraph):
        text = block.text.strip()
        if not text:
            continue

        style = block.style.name
        if style in ("Heading 1", "Heading 2", "Heading 3"):
            level = int(style.split()[-1])
            current[level] = text
            for lower in range(level + 1, 4):
                current[lower] = ""
            path = " > ".join(x for x in current.values() if x)
            print(f"[H{level}] {text} | path: {path}")
        else:
            paragraphs += 1
            if shown_par < 6:
                path = " > ".join(x for x in current.values() if x)
                print(f"[P] ({path}) {text[:120]}")
                shown_par += 1

    else:
        tables += 1
        if tables <= 2:
            header = [c.text.strip() for c in block.rows[0].cells]
            first = [c.text.strip() for c in block.rows[1].cells] if len(block.rows) > 1 else []
            path = " > ".join(x for x in current.values() if x)
            print(f"[T{tables}] rows={len(block.rows)} cols={len(block.columns)} path={path}")
            print(" header:", header)
            print(" row1:", first)

print("paragraphs:", paragraphs, "tables:", tables)