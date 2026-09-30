"""按课程 Gomoku AI Protocol v1 从文件加载 AI。"""

from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path

_MODULE_SEQUENCE = itertools.count(1)


def load_ai(path: str | Path) -> tuple[type, str]:
    """返回 AI 类和稳定显示名。"""
    ai_path = Path(path).resolve()
    if not ai_path.is_file():
        raise FileNotFoundError(f"AI 文件不存在：{ai_path}")
    module_name = f"_assignment1_ai_{next(_MODULE_SEQUENCE)}"
    spec = importlib.util.spec_from_file_location(module_name, ai_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法从文件加载 AI：{ai_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "GomokuAI"):
        raise AttributeError(f"{ai_path.name} 中未找到 GomokuAI 类")
    return module.GomokuAI, str(getattr(module, "NAME", ai_path.stem))
