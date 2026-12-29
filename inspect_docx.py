from pathlib import Path

from docx import Document

DOC_PATH = Path(
    r"D:\workCode\发版文档2026\09财政部资料\02技术标准\预算管理一体化系统技术标准V2.0（20240809版-带修订说明）\3.下册.docx"
)

doc = Document(DOC_PATH)
paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

print("段落总数:", len(doc.paragraphs))
print("非空段落数:", len(paragraphs))
print("表格数量:", len(doc.tables))
print("\n前 15 段:")

for i, text in enumerate(paragraphs[:15], start=1):
    print(i, repr(text[:120]))

first_table = doc.tables[0]
print("\n第一张表:")
print("行数:", len(first_table.rows), "列数:", len(first_table.columns))
for row in first_table.rows[:3]:
    print([cell.text.strip()[:60] for cell in row.cells])