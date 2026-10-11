from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "report.md"
OUTPUT = ROOT / "report.pdf"
FONT = ROOT / "_report_font.ttf"
FONT.write_bytes(Path("C:/Windows/Fonts/simhei.ttf").read_bytes())
pdfmetrics.registerFont(TTFont("SimHei", str(FONT)))

PAGE_W, PAGE_H = A4
CONTENT_W = PAGE_W - 36 * mm
ANCHOR_RE = re.compile(r'<a\s+id="([^"]+)"\s*></a>')
LINK_RE = re.compile(r'\[([^\]]+)\]\(([^)]+)\)')
IMAGE_RE = re.compile(r'^!\[([^]]*)\]\(([^)]+)\)$')

styles = getSampleStyleSheet()
body = ParagraphStyle("BodyCN", parent=styles["BodyText"], fontName="SimHei", fontSize=9.3, leading=14.5, spaceAfter=6, wordWrap="CJK", textColor=colors.HexColor("#252422"))
small = ParagraphStyle("SmallCN", parent=body, fontSize=7.8, leading=10.5, textColor=colors.HexColor("#52616D"))
h1 = ParagraphStyle("H1CN", parent=body, fontSize=18, leading=23, spaceBefore=16, spaceAfter=9, textColor=colors.HexColor("#17324D"), keepWithNext=True)
h2 = ParagraphStyle("H2CN", parent=body, fontSize=13, leading=18, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#2D6A9F"), keepWithNext=True)
h3 = ParagraphStyle("H3CN", parent=body, fontSize=10.5, leading=15, spaceBefore=9, spaceAfter=4, textColor=colors.HexColor("#3E596E"), keepWithNext=True)
h4 = ParagraphStyle("H4CN", parent=body, fontSize=9.8, leading=14, spaceBefore=7, spaceAfter=4, textColor=colors.HexColor("#52616D"), keepWithNext=True)
code = ParagraphStyle("CodeCN", parent=body, fontName="SimHei", fontSize=7.2, leading=10.2, backColor=colors.HexColor("#F1F4F6"), leftIndent=7, rightIndent=7, borderPadding=5, wordWrap="CJK")
formula = ParagraphStyle("FormulaCN", parent=body, fontName="SimHei", fontSize=8.2, leading=12, alignment=TA_CENTER, backColor=colors.HexColor("#F7F9FA"), borderColor=colors.HexColor("#D5E0E8"), borderWidth=.4, borderPadding=7, spaceBefore=3, spaceAfter=8)
caption = ParagraphStyle("CaptionCN", parent=small, alignment=TA_CENTER, spaceBefore=3, spaceAfter=10)


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def normalize_cjk(text: str) -> str:
    text = re.sub(r'([，。；：！？、）】》”’])([A-Za-z0-9])', lambda m: m.group(1) + '\u200b' + m.group(2), text)
    text = re.sub(r'([A-Za-z0-9])([，。；：！？、（【《“‘])', lambda m: m.group(1) + '\u200b' + m.group(2), text)
    return text


def math_plain(text: str) -> str:
    replacements = {
        r'\\sum': 'sum', r'\\max': 'max', r'\\min': 'min', r'\\cup': ' union ',
        r'\\setminus': ' minus ', r'\\in': ' in ', r'\\ceil': 'ceil', r'\\floor': 'floor',
        r'\\alpha': 'alpha', r'\\beta': 'beta', r'\\leq': '<=', r'\\geq': '>=',
        r'\\times': '*', r'\\cdot': '*', r'\\mid': '|', r'\\quad': ' ',
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    text = re.sub(r'\\[A-Za-z]+', '', text)
    text = text.replace('^', '**').replace('_', '_')
    text = re.sub(r'[{}]', '', text)
    return text


def inline(text: str) -> str:
    text = re.sub(r'<!--.*?-->', '', text)
    text = re.sub(r'\$\$?([^$]+)\$\$?', lambda m: math_plain(m.group(1)), text)
    text = math_plain(text)
    text = normalize_cjk(text)
    text = esc(text)
    text = re.sub(r'`([^`]+)`', r'<font name="Courier">\1</font>', text)
    text = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'\*([^*]+)\*', r'<i>\1</i>', text)

    def link(match: re.Match[str]) -> str:
        label, target = match.group(1), match.group(2)
        if target.startswith('#'):
            return f'<link href="{target}" color="#2D6A9F"><u>{label}</u></link>'
        target_path = (ROOT / target).resolve()
        return f'<link href="{target_path.as_uri()}" color="#2D6A9F"><u>{label}</u></link>'

    return LINK_RE.sub(link, text)


def image_flow(alt: str, rel_path: str):
    path = (ROOT / rel_path).resolve()
    if not path.exists():
        return [Paragraph(f"[图片缺失：{esc(rel_path)}]", small)]
    img = Image(str(path))
    max_w, max_h = CONTENT_W * .94, 150 * mm
    scale = min(max_w / img.imageWidth, max_h / img.imageHeight, 1)
    img.drawWidth = img.imageWidth * scale
    img.drawHeight = img.imageHeight * scale
    return [KeepTogether([img, Paragraph(esc(alt), caption)])]


def table_flow(lines: list[str]):
    rows = []
    for line in lines:
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if all(set(c) <= set('-: ') for c in cells):
            continue
        rows.append([Paragraph(inline(c), small) for c in cells])
    if not rows:
        return []
    n = max(len(row) for row in rows)
    rows = [row + [Paragraph('', small)] * (n - len(row)) for row in rows]
    widths = [CONTENT_W / n] * n
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign='CENTER')
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2D6A9F')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('GRID', (0, 0), (-1, -1), .25, colors.HexColor('#B8C5CF')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F1F4F6')]),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 5), ('RIGHTPADDING', (0, 0), (-1, -1), 5),
        ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    return [table, Spacer(1, 8)]


def build_story():
    lines = SOURCE.read_text(encoding='utf-8').splitlines()
    story = []
    i = 0
    pending_anchors: list[str] = []
    while i < len(lines):
        line = lines[i]
        anchors = ANCHOR_RE.findall(line)
        if anchors:
            pending_anchors.extend(anchors)
            line = ANCHOR_RE.sub('', line).strip()
        if not line.strip():
            i += 1
            continue
        heading = re.match(r'^(#{1,4})\s+(.*)', line)
        if heading:
            level = len(heading.group(1))
            story.append(Paragraph((''.join(f'<a name="{anchor}"/>' for anchor in pending_anchors) if pending_anchors else '') + inline(heading.group(2)), [h1, h2, h3, h4][level - 1]))
            pending_anchors.clear()
            i += 1
            continue
        image = IMAGE_RE.match(line)
        if image:
            story.extend(image_flow(image.group(1), image.group(2)))
            i += 1
            continue
        if line.startswith('```'):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith('```'):
                buf.append(lines[i]); i += 1
            i += 1
            story.append(Preformatted('\n'.join(buf), code)); story.append(Spacer(1, 5)); continue
        if line.strip() == '$$':
            i += 1; buf = []
            while i < len(lines) and lines[i].strip() != '$$':
                buf.append(lines[i]); i += 1
            i += 1
            story.append(Paragraph(math_plain(' '.join(buf)), formula)); continue
        if line.startswith('|'):
            block = []
            while i < len(lines) and lines[i].startswith('|'):
                block.append(lines[i]); i += 1
            story.extend(table_flow(block)); continue
        if re.match(r'^[-*]\s+', line):
            story.append(Paragraph('• ' + inline(re.sub(r'^[-*]\s+', '', line)), body)); i += 1; continue
        if re.match(r'^\d+\.\s+', line):
            story.append(Paragraph(inline(line), body)); i += 1; continue
        buf = [line]; i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r'^(#{1,4}\s|```|\$\$|\||!\[|[-*]\s+|\d+\.\s+|<a\s+id=)', lines[i]):
            buf.append(lines[i]); i += 1
        story.append(Paragraph(inline(' '.join(buf)), body))
    return story


def footer(canvas: Canvas, doc):
    canvas.saveState(); canvas.setFont('SimHei', 7); canvas.setFillColor(colors.HexColor('#6B7C8A'))
    canvas.drawCentredString(PAGE_W / 2, 9 * mm, f'广义五子棋实验报告 · {doc.page}')
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=16*mm, bottomMargin=16*mm, title='广义五子棋游戏与对抗搜索实验报告', author='何沐（hemu）', subject='BME1322 Assignment 1')
doc.build(build_story(), onFirstPage=footer, onLaterPages=footer)
print(OUTPUT)
