"""Stable paragraph anchors with indivisible math, fences, and tables."""
from pathlib import Path
import re

from ..schemas import ParagraphChunk

_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_DOLLARS = re.compile(r"(?<!\\)\$\$")
_TABLE = re.compile(r"(?<!\\)\|")
_MATH = re.compile(r"(?<!\\)\$|\\(?:\[|\(|[A-Za-z]+)")


def chunk_markdown(markdown: str) -> list[ParagraphChunk]:
    """PIDs are stable for identical input (1-based inclusive source lines).

    Blank lines delimit paragraphs only outside protected blocks. Headings and
    tables receive their own chunks. Unclosed fences/display math raise errors.
    """
    chunks = []
    buffer = []
    start = 0
    fence_char = None
    fence_length = 0
    display_math = False
    bracket_math = False
    table = False

    def flush():
        nonlocal buffer
        if buffer:
            text = "\n".join(buffer)
            chunks.append(ParagraphChunk(
                pid=f"P{len(chunks) + 1:02d}", text=text,
                has_math=bool(_MATH.search(text)), line_start=start,
                line_end=start + len(buffer) - 1,
            ))
            buffer = []

    for number, line in enumerate(markdown.splitlines(), 1):
        match = _FENCE.match(line)
        if fence_char is not None:
            buffer.append(line)
            if (match and match[1][0] == fence_char and len(match[1]) >= fence_length
                    and not match[2].strip()):
                fence_char = None
            continue
        if display_math or bracket_math:
            buffer.append(line)
            if display_math and len(_DOLLARS.findall(line)) % 2:
                display_math = False
            if bracket_math and r"\]" in line:
                bracket_math = False
            continue
        if not line.strip():
            flush()
            table = False
            continue
        is_table = bool(_TABLE.search(line)) and not match
        heading = bool(re.match(r"^\s{0,3}#{1,6}\s", line))
        if heading or is_table != table or match:
            flush()
        if not buffer:
            start = number
        buffer.append(line)
        table = is_table
        if match:
            fence_char, fence_length = match[1][0], len(match[1])
        elif len(_DOLLARS.findall(line)) % 2:
            display_math = True
        elif r"\[" in line and r"\]" not in line:
            bracket_math = True
        elif heading:
            flush()
    if fence_char is not None or display_math or bracket_math:
        raise ValueError(f"Unclosed fenced code or display formula starting near line {start}")
    flush()
    return chunks


def chunk_file(path: Path) -> list[ParagraphChunk]:
    return chunk_markdown(Path(path).read_text(encoding="utf-8"))
