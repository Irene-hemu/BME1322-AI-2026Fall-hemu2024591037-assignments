"""D1：保留全部已验证 VCT 防守，再交给 Alpha-Beta 选择。

这是实验适配器，运行时加载冻结 BF；不能作为课程裁判的独立提交文件。
"""

from pathlib import Path


_FORMAL_AI = Path(__file__).resolve().parents[3] / "gomoku_ai.py"
_source = _FORMAL_AI.read_text(encoding="utf-8")

# 仅改写根节点 VCT 防守分支。D1 绝不修改正式 BF 文件，避免让冻结哈希失效。
_source = _source.replace(
    "            unrefuted_moves = []\n            try:\n",
    "            unrefuted_moves = []\n            verified_defences = []\n"
    "            checked_defences = set()\n            try:\n",
    1,
).replace(
    "                        self._check_tactical_deadline(defence_deadline)\n"
    "                        row, col = move\n",
    "                        self._check_tactical_deadline(defence_deadline)\n"
    "                        checked_defences.add(move)\n                        row, col = move\n",
    1,
).replace(
    "                            if status == VCT_LOSS:\n"
    "                                self.decision_reason = \"切断对手 VCT\"\n"
    "                                return move\n",
    "                            if status == VCT_LOSS:\n"
    "                                verified_defences.append(move)\n",
    1,
).replace(
    "                    if unrefuted_moves:\n"
    "                        candidates = unrefuted_moves\n"
    "                        fallback = unrefuted_moves[0]\n"
    "                        self._fallback = fallback\n"
    "                        self.decision_reason = \"排除已证明的 VCT 败着\"\n",
    "                    retained_moves = (verified_defences if verified_defences else\n"
    "                                      unrefuted_moves + [move for move in candidates\n"
    "                                                          if move not in checked_defences])\n"
    "                    if retained_moves:\n"
    "                        candidates = list(dict.fromkeys(retained_moves))\n"
    "                        fallback = candidates[0]\n"
    "                        self._fallback = fallback\n"
    "                        self.decision_reason = \"收集 VCT 防守后比较\"\n",
    1,
).replace(
    "                if unrefuted_moves:\n"
    "                    candidates = unrefuted_moves\n"
    "                    fallback = unrefuted_moves[0]\n"
    "                    self._fallback = fallback\n"
    "                    self.decision_reason = \"保留未被 VCT 证明击败的着法\"\n",
    "                retained_moves = (verified_defences if verified_defences else\n"
    "                                  unrefuted_moves + [move for move in candidates\n"
    "                                                      if move not in checked_defences])\n"
    "                if retained_moves:\n"
    "                    candidates = list(dict.fromkeys(retained_moves))\n"
    "                    fallback = candidates[0]\n"
    "                    self._fallback = fallback\n"
    "                    self.decision_reason = \"收集 VCT 防守后比较\"\n",
    1,
)
# BF 对单个防守只保留一次剩余层数；D1 要在多个防守之间比较，先以根级
# VCT 深度复核，避免较短证明把仍可被更长攻击击破的着法列为“已验证”。
_source = _source.replace(
    "max(1, self.vct_limit - 1))",
    "self.vct_limit)",
    1,
)
exec(compile(_source, str(_FORMAL_AI), "exec"))
NAME = "D1-vct-defence-selection"
