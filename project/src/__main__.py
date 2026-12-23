"""Run with python -m src from project/ or python -m project.src from the repository root."""
import argparse
import json
from pathlib import Path

from .config import load_config
from .review import DATASETS, live_review, offline_example


def main():
    parser = argparse.ArgumentParser(description="Review Agent 与 Single-LLM 同节对照")
    parser.add_argument("--live", action="store_true", help="启用模型请求，需要 project/.env")
    parser.add_argument("--section", type=Path, help="待审小节 Markdown 文件")
    parser.add_argument("--preceding", type=Path, help="同版本前文 Markdown 文件")
    parser.add_argument("--dataset", choices=DATASETS, help="标记输入所属的报告数据集")
    args = parser.parse_args()
    if args.live != bool(args.section) or (not args.live and (args.preceding or args.dataset)):
        parser.error("审校新文本需要同时传入 --section 和 --live，离线示例不接受数据参数。")
    if not args.live:
        result, _ = offline_example()
    else:
        text = args.section.read_text(encoding="utf-8-sig")
        if not text.strip():
            parser.error("待审小节为空。")
        preceding = args.preceding.read_text(encoding="utf-8-sig") if args.preceding else ""
        result, _ = live_review("section", args.section.stem, text, preceding)
        cfg = load_config().model
        result["metadata"].update({
            "数据集": args.dataset or "自选小节",
            "跨角色调试": cfg.debug_strategy,
            "分角色深度思考": cfg.deepseek_thinking_nodes,
        })
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
