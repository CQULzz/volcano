#!/usr/bin/env python3
"""Convert the teacher project report Markdown into a Word document."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "teacher_project_report.md"
OUTPUT = ROOT / "volcano_project_teacher_report.docx"
BODY_FONT = "Microsoft YaHei"
LATIN_FONT = "Arial"
CODE_FONT = "Consolas"


IMAGE_RE = re.compile(r"^!\[(?P<caption>.*)]\((?P<path>.+)\)$")
HEADING_RE = re.compile(r"^(?P<marks>#{1,6})\s+(?P<text>.+)$")


def set_run_fonts(run, east_asia_font: str = BODY_FONT, latin_font: str = LATIN_FONT) -> None:
    run.font.name = latin_font
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), latin_font)
    rfonts.set(qn("w:hAnsi"), latin_font)
    rfonts.set(qn("w:eastAsia"), east_asia_font)
    rfonts.set(qn("w:cs"), latin_font)


def set_paragraph_fonts(paragraph, east_asia_font: str = BODY_FONT, latin_font: str = LATIN_FONT) -> None:
    for run in paragraph.runs:
        set_run_fonts(run, east_asia_font, latin_font)


def set_default_fonts(document: Document) -> None:
    styles = document.styles
    for style_name in ("Normal", "Title", "Heading 1", "Heading 2", "Heading 3", "List Bullet", "List Number"):
        if style_name in styles:
            style = styles[style_name]
            style.font.name = LATIN_FONT
            style.font.size = Pt(10.5)
            rpr = style.element.get_or_add_rPr()
            rfonts = rpr.get_or_add_rFonts()
            rfonts.set(qn("w:ascii"), LATIN_FONT)
            rfonts.set(qn("w:hAnsi"), LATIN_FONT)
            rfonts.set(qn("w:eastAsia"), BODY_FONT)
            rfonts.set(qn("w:cs"), LATIN_FONT)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def add_page_setup(document: Document) -> None:
    section = document.sections[0]
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.72)
    section.left_margin = Inches(0.78)
    section.right_margin = Inches(0.78)


def parse_table(lines: list[str], start: int) -> tuple[list[list[str]], int]:
    rows: list[list[str]] = []
    index = start
    while index < len(lines) and lines[index].strip().startswith("|") and lines[index].strip().endswith("|"):
        raw = lines[index].strip().strip("|")
        cells = [cell.strip() for cell in raw.split("|")]
        if not all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells):
            rows.append(cells)
        index += 1
    return rows, index


def add_table(document: Document, rows: list[list[str]]) -> None:
    if not rows:
        return

    column_count = max(len(row) for row in rows)
    table = document.add_table(rows=len(rows), cols=column_count)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    for row_index, row in enumerate(rows):
        for col_index in range(column_count):
            text = row[col_index] if col_index < len(row) else ""
            cell = table.cell(row_index, col_index)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell.text = text
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if row_index == 0 else WD_ALIGN_PARAGRAPH.LEFT
                set_paragraph_fonts(paragraph)
                for run in paragraph.runs:
                    run.font.size = Pt(9.5)
                    if row_index == 0:
                        run.bold = True
            if row_index == 0:
                set_cell_shading(cell, "EDEDED")

    document.add_paragraph()


def add_code_block(document: Document, code_lines: list[str]) -> None:
    text = "\n".join(code_lines)
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.left_indent = Inches(0.18)
    paragraph.paragraph_format.space_before = Pt(3)
    paragraph.paragraph_format.space_after = Pt(6)
    run = paragraph.add_run(text)
    run.font.name = CODE_FONT
    run.font.size = Pt(9)
    set_run_fonts(run, CODE_FONT, CODE_FONT)


def add_inline_text(paragraph, text: str) -> None:
    # Keep Markdown emphasis/backticks readable in Word without a heavy parser.
    parts = re.split(r"(`[^`]+`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = CODE_FONT
            run.font.size = Pt(9.5)
            set_run_fonts(run, CODE_FONT, CODE_FONT)
        else:
            run = paragraph.add_run(part)
            set_run_fonts(run)


def add_regular_paragraph(document: Document, text: str) -> None:
    stripped = text.strip()
    if not stripped:
        return

    number_match = re.match(r"^\d+\.\s+(.*)$", stripped)
    if number_match:
        paragraph = document.add_paragraph(style="List Number")
        add_inline_text(paragraph, number_match.group(1))
        return

    bullet_match = re.match(r"^[-*]\s+(.*)$", stripped)
    if bullet_match:
        paragraph = document.add_paragraph(style="List Bullet")
        add_inline_text(paragraph, bullet_match.group(1))
        return

    paragraph = document.add_paragraph()
    paragraph.paragraph_format.first_line_indent = Inches(0.26)
    paragraph.paragraph_format.line_spacing = 1.18
    add_inline_text(paragraph, stripped)


def add_image(document: Document, caption: str, image_path: Path) -> None:
    if not image_path.exists():
        paragraph = document.add_paragraph(f"图片文件不存在：{image_path}")
        paragraph.runs[0].italic = True
        set_paragraph_fonts(paragraph)
        return

    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Inches(6.15))

    caption_paragraph = document.add_paragraph(caption)
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_paragraph.paragraph_format.space_after = Pt(8)
    set_paragraph_fonts(caption_paragraph)
    for run in caption_paragraph.runs:
        run.font.size = Pt(9)
        run.italic = True


def add_heading(document: Document, level: int, text: str) -> None:
    paragraph = document.add_heading(text, level=level if level <= 3 else 3)
    set_paragraph_fonts(paragraph)
    for run in paragraph.runs:
        if level == 1:
            run.font.size = Pt(20)
        elif level == 2:
            run.font.size = Pt(15)
        else:
            run.font.size = Pt(12.5)
        run.bold = True
    if level == 1:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def build_document(markdown_path: Path, output_path: Path) -> None:
    lines = markdown_path.read_text(encoding="utf-8").splitlines()
    document = Document()
    set_default_fonts(document)
    add_page_setup(document)

    index = 0
    in_code = False
    code_lines: list[str] = []

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                add_code_block(document, code_lines)
                code_lines = []
                in_code = False
            else:
                in_code = True
            index += 1
            continue

        if in_code:
            code_lines.append(line)
            index += 1
            continue

        if not stripped:
            index += 1
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            rows, next_index = parse_table(lines, index)
            add_table(document, rows)
            index = next_index
            continue

        heading_match = HEADING_RE.match(stripped)
        if heading_match:
            level = len(heading_match.group("marks"))
            add_heading(document, level, heading_match.group("text"))
            index += 1
            continue

        image_match = IMAGE_RE.match(stripped)
        if image_match:
            image_path = ROOT / image_match.group("path")
            add_image(document, image_match.group("caption"), image_path)
            index += 1
            continue

        add_regular_paragraph(document, stripped)
        index += 1

    if code_lines:
        add_code_block(document, code_lines)

    for section in document.sections[1:]:
        section.start_type = WD_SECTION.CONTINUOUS

    document.save(output_path)


def main() -> None:
    build_document(INPUT, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
