"""项目内可用 AI 的显示名称与稳定路径。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AIProfile:
    key: str
    label: str
    path: Path
    description: str


PROJECT_DIR = Path(__file__).resolve().parent
AI_PROFILES = (
    AIProfile("formal", "本文方法 F · 当前版本", PROJECT_DIR / "gomoku_ai.py", "课程协议 AI，支持 N/K 配置和时限搜索。"),
    AIProfile("random", "随机基线 AI", PROJECT_DIR / "random_ai.py", "用于功能验证和基线对战。"),
)
PROFILE_BY_LABEL = {profile.label: profile for profile in AI_PROFILES}


def profile_labels() -> tuple[str, ...]:
    return tuple(profile.label for profile in AI_PROFILES)


def resolve_profile(label: str) -> AIProfile:
    try:
        return PROFILE_BY_LABEL[label]
    except KeyError as exc:
        raise ValueError(f"未知 AI 配置：{label}") from exc
