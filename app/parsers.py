"""多格式文档解析：PDF（版面/表格）/ Word / Excel / CSV / TXT / Markdown。"""
from __future__ import annotations

import csv
import io
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".xlsx", ".csv", ".txt", ".md", ".markdown"}


def _table_to_md(rows: list[list]) -> str:
    """表格转 Markdown 管道行，保留行列结构，切片时整表不拆散。"""
    clean = [[("" if c is None else str(c)).strip().replace("\n", " ") for c in row]
             for row in rows]
    clean = [r for r in clean if any(r)]
    if not clean:
        return ""
    width = max(len(r) for r in clean)
    lines = ["| " + " | ".join(r + [""] * (width - len(r))) + " |" for r in clean]
    if len(lines) > 1:
        lines.insert(1, "| " + " | ".join(["---"] * width) + " |")
    return "\n".join(lines)


def _parse_pdf(content: bytes) -> str:
    """PDF 版面解析：pdfplumber 按版面抽文本并还原表格为 Markdown；
    失败时降级 pypdf 纯文本抽取。"""
    try:
        import pdfplumber
        parts: list[str] = []
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                if text.strip():
                    parts.append(text)
                for table in page.extract_tables() or []:
                    md = _table_to_md(table)
                    if md:
                        parts.append(md)
        if parts:
            return "\n".join(parts)
    except Exception:
        pass
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(content))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _parse_xlsx(content: bytes) -> str:
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    parts: list[str] = []
    for ws in wb.worksheets:
        rows = [list(row) for row in ws.iter_rows(values_only=True)]
        md = _table_to_md(rows)
        if md:
            parts.append(f"# 工作表：{ws.title}\n{md}")
    return "\n\n".join(parts)


def _parse_csv(content: bytes) -> str:
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("CSV 编码无法识别（已尝试 UTF-8 / GB18030）")
    rows = list(csv.reader(io.StringIO(text)))
    return _table_to_md(rows)


def parse_document(filename: str, content: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(
            f"不支持的文件格式：{ext}，仅支持 PDF/Word/Excel/CSV/TXT/Markdown")
    if ext == ".pdf":
        return _parse_pdf(content)
    if ext == ".xlsx":
        return _parse_xlsx(content)
    if ext == ".csv":
        return _parse_csv(content)
    if ext == ".docx":
        from docx import Document
        doc = Document(io.BytesIO(content))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            md = _table_to_md([[c.text for c in row.cells] for row in table.rows])
            if md:
                parts.append(md)
        return "\n".join(parts)
    for encoding in ("utf-8", "gb18030"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("文本文件编码无法识别（已尝试 UTF-8 / GB18030）")
