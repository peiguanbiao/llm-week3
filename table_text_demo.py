from pathlib import Path

from docx import Document

DOC_PATH = Path(
    r"D:\workCode\发版文档2026\09财政部资料\02技术标准\预算管理一体化系统技术标准V2.0（20240809版-带修订说明）\3.下册.docx"
)
doc = Document(DOC_PATH)


def normalize_cells(row):
    return [cell.text.strip().replace("\n", " ") for cell in row.cells]


def row_to_text(header, row):
    cells = normalize_cells(row)
    parts = []
    for column_name, value in zip(header, cells):
        if value:
            parts.append(f"{column_name}：{value}")
    return "；".join(parts)


for table_index, table in enumerate(doc.tables[:2], start=1):
    header = normalize_cells(table.rows[0])
    print(f"\n=== 表 {table_index}：{len(table.rows)} 行 x {len(table.columns)} 列 ===")
    for row_index, row in enumerate(table.rows[1:5], start=1):
        cells = normalize_cells(row)
        # 这一行所有单元格都一样：通常是合并的分组标题，如“一、单位信息要素”
        if len(set(cells)) == 1 and cells[0]:
            print(f"[分组标题] {cells[0]}")
        else:
            print(f"[第{row_index}行] {row_to_text(header, row)}")