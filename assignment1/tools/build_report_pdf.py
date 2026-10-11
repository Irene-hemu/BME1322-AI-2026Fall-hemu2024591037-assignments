"""Build report.pdf atomically using Pandoc and installed XeLaTeX.

Dependencies: Python 3, pypandoc_binary, PyMuPDF; TeX Live with xelatex,
ctex/xeCJK, longtable, booktabs and fvextra. Windows fonts: SimSun,
Microsoft YaHei and Consolas. Install Python packages with:
    python -m pip install pypandoc_binary pymupdf
Run from any directory: python assignment1/tools/build_report_pdf.py
Intermediate TeX, logs and previous PDF live in assignment1/check (untracked).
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
REPO_URL = 'https://github.com/Irene-hemu/BME1322-AI-2026Fall-hemu2024591037-assignments/blob/assignment1/assignment1/'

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
\linespread{1.12}
\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue,pdftitle={广义五子棋的结构化评价与威胁驱动搜索},pdfauthor={何沐（hemu）},pdfsubject={BME1322 Assignment 1},pdfcreator={XeLaTeX}}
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
    # Give the references their own page so the final page is balanced and the
    # reproduction paragraph stays with the bibliography.
    tex = tex.replace(r'\subsection{参考资料与复现入口}', r'\clearpage\subsection{参考资料与复现入口}')
    tex = tex.replace(r'\begin{document}', HEADER + '\n' + r'\begin{document}')
    with tempfile.TemporaryDirectory(prefix='pdf-build-', dir=WORK) as directory:
        build = Path(directory)
        path = build / 'report.tex'
        path.write_text(tex, encoding='utf-8')
        shutil.copy2(path, WORK / 'report.tex')
        for _ in range(2):
            run = subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error', f'-output-directory={build}', str(path)], cwd=ROOT, capture_output=True)
            (WORK / 'build.log').write_bytes(run.stdout + run.stderr)
            if run.returncode: raise RuntimeError('XeLaTeX failed; see assignment1/check/build.log')
        candidate = build / 'report.pdf'
        with fitz.open(candidate) as doc:
            assert len(doc) > 0 and all(page.get_text().strip() for page in doc)
        shutil.copy2(path, WORK / 'report.tex')
        shutil.copy2(candidate, WORK / 'report-candidate.pdf')
        os.replace(candidate, output)
    print(f'{output} ({output.stat().st_size:,} bytes)')

if __name__ == '__main__':
    main()
