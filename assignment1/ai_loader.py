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
    # 外部提交常把搜索或评估代码拆到同目录的其他 .py 文件。将该目录
    # 放到模块搜索路径前端，使这类 AI 在 GUI、命令行和评测器中一致加载。
    # 保留路径直到进程结束，因为部分 AI 会在 get_move 内延迟导入模块。
    ai_directory = str(ai_path.parent)
    if ai_directory not in sys.path:
        sys.path.insert(0, ai_directory)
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
