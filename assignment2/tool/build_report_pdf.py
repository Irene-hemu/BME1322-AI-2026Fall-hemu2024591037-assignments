"""Build report.pdf from report.md atomically using Pandoc and installed XeLaTeX.

Dependencies: Python 3, pypandoc_binary, PyMuPDF; TeX Live with xelatex,
ctex/xeCJK, longtable, booktabs and fvextra. Windows fonts: SimSun,
Microsoft YaHei and Consolas. Install Python packages with:
    python -m pip install pypandoc_binary pymupdf
Run from any directory: python assignment2/tool/build_report_pdf.py
Intermediate TeX, logs and the previous PDF live in assignment2/check (untracked).
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import quote
import pypandoc
import fitz

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'check'
REPO_URL = 'https://github.com/Irene-hemu/BME1322-AI-2026Fall-hemu2024591037-assignments/blob/main/assignment2/'

HEADER = r'''
\usepackage{float}
\usepackage{titlesec}
\titleformat{\paragraph}[block]{\normalsize\bfseries}{}{0pt}{}
\titlespacing*{\paragraph}{0pt}{8pt}{4pt}
\setmainfont{Times New Roman}
\setCJKmainfont{SimSun}[BoldFont=Microsoft YaHei]
\setCJKsansfont{Microsoft YaHei}
\setCJKmonofont{Microsoft YaHei}
\setmonofont{Consolas}
\xeCJKsetup{PunctStyle=quanjiao}
\setlength{\emergencystretch}{3em}
\setlength{\parskip}{5pt}
\setlength{\parindent}{0pt}
\linespread{1.25}
\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue,pdftitle={从条件独立到结构：手写数字分类中的朴素贝叶斯与手工设计贝叶斯网络},pdfauthor={何沐（hemu）},pdfsubject={BME1322 Assignment 2},pdfcreator={XeLaTeX}}
'''


def transform(ast):
    """Preserve Pandoc's parsed structure; resolve anchors and portable links."""
    pending = []
    blocks = []
    for block in ast['blocks']:
        if block['t'] == 'RawBlock' and block['c'][0] == 'html':
            pending.extend(re.findall(r'<a\s+id="([^"]+)"', block['c'][1]))
            continue
        if block['t'] == 'Header' and pending:
            block['c'][1][0] = pending.pop(0)
        blocks.append(block)
    ast['blocks'] = blocks
    def walk(node):
        if isinstance(node, dict):
            if node.get('t') == 'Link':
                target = node['c'][-1][0]
                if not target.startswith(('#', 'https://', 'http://')):
                    node['c'][-1][0] = REPO_URL + quote(target, safe='/')
            if node.get('t') == 'Image':
                node['c'][0][2].extend([['width', '100%']])
            for value in node.values(): walk(value)
        elif isinstance(node, list):
            for value in node: walk(value)
    walk(ast)
    return ast


def main():
    WORK.mkdir(exist_ok=True)
    output = ROOT / 'report.pdf'
    if output.exists():
        backup = WORK / 'report-before-repair.pdf'
        if not backup.exists(): shutil.copy2(output, backup)
    source = (ROOT / 'report.md').read_text(encoding='utf-8')
    assert '\u200b' not in source
    source = re.sub(r'<a\s+id="([^"]+)"\s*></a>\s*\n(#{1,6}[^\n]+)', lambda m: m.group(2) + ' {#' + m.group(1) + '}', source)
    ast = json.loads(pypandoc.convert_text(source, 'json', format='markdown+tex_math_dollars', extra_args=['--standalone']))
    ast = transform(ast)
    tex = pypandoc.convert_text(json.dumps(ast), 'latex', format='json', extra_args=['--standalone', '-V', 'documentclass=ctexart', '-V', 'fontsize=10pt', '-V', 'geometry:margin=19mm', '-V', 'colorlinks=true', '--top-level-division=section'])
    tex = tex.replace('\r\n', '\n').replace('\r', '\n')
    tex = tex.replace(r'\begin{figure}', r'\begin{figure}[H]')
    tex = re.sub(r'\\label\{([^}]+)\}', lambda m: r'\phantomsection\label{' + m.group(1) + '}', tex)
    # Pandoc drops leading numbering from header identifiers ("1.1 任务…" -> 任务…)
    # while TOC links keep it ("#11-任务…"), so \hyperref keys miss their labels.
    # Realign every dangling \hyperref key to the label of the matching section title.
    titles = {}
    for m in re.finditer(r'\\(?:sub){0,2}section\{(.+?)\}\s*\\phantomsection\\label\{([^}]+)\}', tex, re.S):
        titles[re.sub(r'\s+', ' ', m.group(1)).strip()] = m.group(2)
    def fix_hyperref(m):
        key, text = m.group(1), m.group(2)
        if key not in set(titles.values()):
            target = titles.get(re.sub(r'\s+', ' ', text).strip())
            if target:
                key = target
        return '\\hyperref[' + key + ']{' + text + '}'
    tex = re.sub(r'\\hyperref\[([^\]]+)\]\{([^{}]*)\}', fix_hyperref, tex)
    # Long \texttt feature names cannot hyphenate; allow line breaks after underscores.
    # Skip \href link text, where \allowbreak is rejected by hyperref's catcode regime.
    parts = re.split(r'(\\href\{[^{}]*\}\{(?:[^{}]|\{[^{}]*\})*\})', tex)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r'\\texttt\{([^{}]*)\}',
                          lambda m: '\\texttt{' + m.group(1).replace('\\_', '\\_\\allowbreak ') + '}',
                          parts[i])
    tex = ''.join(parts)
    tex = tex.replace(r'\begin{document}', HEADER + '\n' + r'\begin{document}')
    with tempfile.TemporaryDirectory(prefix='pdf-build-', dir=WORK) as directory:
        build = Path(directory)
        path = build / 'report.tex'
        path.write_text(tex, encoding='utf-8')
        shutil.copy2(path, WORK / 'report.tex')
        for _ in range(2):
            run = subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error', f'-output-directory={build}', str(path)], cwd=ROOT, capture_output=True)
            (WORK / 'build.log').write_bytes(run.stdout + run.stderr)
            if run.returncode: raise RuntimeError('XeLaTeX failed; see assignment2/check/build.log')
        candidate = build / 'report.pdf'
        with fitz.open(candidate) as doc:
            assert len(doc) > 0 and all(page.get_text().strip() for page in doc)
        shutil.copy2(path, WORK / 'report.tex')
        shutil.copy2(candidate, WORK / 'report-candidate.pdf')
        os.replace(candidate, output)
    print(f'{output} ({output.stat().st_size:,} bytes)')

if __name__ == '__main__':
    main()
