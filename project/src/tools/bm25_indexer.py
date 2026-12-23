"""In-memory, cross-section BM25. Never writes into or beside the corpus."""
from dataclasses import dataclass
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from rank_bm25 import BM25L

from ..config import load_config
from ..schemas import ParagraphChunk
from .markdown_chunker import chunk_file, chunk_markdown

# Preserve LaTeX commands and attached superscripts/subscripts as whole tokens.
_SYMBOL = re.compile(r"(?:\\[A-Za-z]+|[A-Za-z][A-Za-z0-9]*)(?:[_^](?:\{[^{}\s]+\}|\\[A-Za-z]+|[A-Za-z0-9]+))+")
_COMMAND = re.compile(r"\\[A-Za-z]+")
_ENGLISH = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-'][A-Za-z0-9]+)*")
_PHRASE = re.compile(r"\b[A-Za-z][A-Za-z0-9-]*(?:[ \t]+[A-Za-z][A-Za-z0-9-]*)+\b")
_CHINESE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")


def mixed_tokenize(text: str) -> list[str]:
    tokens = _SYMBOL.findall(text) + _COMMAND.findall(text)
    tokens.extend(word.casefold() for word in _ENGLISH.findall(text))
    for phrase in _PHRASE.findall(text):
        words = phrase.casefold().split()
        tokens.append(" ".join(words))
        tokens.extend(" ".join(words[i:i + 2]) for i in range(len(words) - 1))
    for span in _CHINESE.findall(text):
        tokens.extend(span[i:i + 2] for i in range(len(span) - 1))
        if len(span) == 1:
            tokens.append(span)
    return tokens


@dataclass(frozen=True)
class SearchHit:
    chapter_file: str
    pid: str
    text: str
    score: float
    line_start: int
    line_end: int


class BM25Indexer:
    @classmethod
    def from_markdown(cls, documents: dict[str, str]):
        """Build from caller-supplied historical text without writing a snapshot."""
        started = perf_counter()
        config = load_config()
        instance = cls.__new__(cls)
        instance.root = None
        instance.files = tuple(Path(name) for name in sorted(documents))
        instance.documents = []
        corpus = []
        for filename in sorted(documents):
            for chunk in chunk_markdown(documents[filename]):
                instance.documents.append((filename, chunk))
                corpus.append(mixed_tokenize(chunk.text))
        if not corpus or not any(corpus):
            raise ValueError("No searchable historical context")
        instance._index = BM25L(corpus, k1=config.bm25_k1, b=config.bm25_b)
        instance.build_ms = (perf_counter() - started) * 1000
        instance.paragraph_count = len(instance.documents)
        instance.chapter_count = len(documents)
        return instance

    def __init__(self, chapters_dir: Path):
        config = load_config()
        self.root = Path(chapters_dir).resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Missing chapter directory: {self.root}")
        self.files = tuple(sorted(self.root.rglob("*.md")))
        self.documents: list[tuple[str, ParagraphChunk]] = []
        corpus = []
        started = perf_counter()
        for path in self.files:
            if path.is_symlink() or not path.resolve().is_relative_to(self.root):
                raise ValueError(f"Corpus path escapes read-only chapter directory: {path}")
            for chunk in chunk_file(path):
                tokens = mixed_tokenize(chunk.text)
                self.documents.append((path.relative_to(self.root).as_posix(), chunk))
                corpus.append(tokens)
        if not corpus or not any(corpus):
            raise ValueError("No searchable Markdown paragraphs")
        # BM25L has positive IDF even for a tiny one-document offline fixture.
        self._index = BM25L(corpus, k1=config.bm25_k1, b=config.bm25_b)
        self.build_ms = (perf_counter() - started) * 1000
        self.paragraph_count = len(self.documents)
        self.chapter_count = len({path.relative_to(self.root).parts[0] for path in self.files
                                  if re.match(r"ch\d{2}(?:-|$)", path.relative_to(self.root).parts[0])})

    def search(self, query: str, top_k: int | None = None) -> list[SearchHit]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        if top_k is None:
            top_k = load_config().retrieval_top_k
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        tokens = mixed_tokenize(query)
        scores = self._index.get_scores(tokens)
        # Stable ties follow sorted relative file names and source paragraph order.
        positions = np.argsort(-scores, kind="stable")
        hits = []
        for position in positions:
            if scores[position] <= 0 or len(hits) >= top_k:
                break
            filename, chunk = self.documents[int(position)]
            hits.append(SearchHit(
                chapter_file=filename, pid=chunk.pid, text=chunk.text,
                score=float(scores[position]), line_start=chunk.line_start, line_end=chunk.line_end,
            ))
        return hits
