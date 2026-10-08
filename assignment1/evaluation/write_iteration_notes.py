"""从不可覆盖的原始汇总更新每轮说明，避免手抄结果错误。"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'experiments/archive/historical_runs'
ROUNDS = [
    ('E007_time_budget', '统一截止时间', 'quiet_paired', '预处理在截止时间设定之前执行，实际墙钟耗时可能超过搜索预算。', '从 get_move 入口计时，保留 10% 返回余量；在胜点扫描、候选生成和评估中检查时间，超时撤销试下。', '保留，属于协议可靠性改进；本轮未证明棋力提升。'),
    ('E008_root_alpha', '根节点共享 Alpha', 'paired', '每个根候选都用完整窗口搜索，没有利用已经找到的最好分数。', '后续根候选使用共享 Alpha；相等时保留先搜的着法。', '保留。固定深度 3 的 12 个局面均保持最佳着和分数一致，节点 11715→3834，减少 67.3%；对局收益不确定。'),
    ('E009_forcing_moves', '搜索内部强制着保障', 'paired', '普通候选上限可能排除直接胜点和必要防守。', '候选排序顺便收集胜点；优先己方直接胜着，否则保留对手全部直接胜点，不受 12/16 上限影响。', '保留作为后续基线。配置间收益不一致，15×15/K=5 的退步需要明确报告。'),
    ('E010_evaluation', '独立胜点评分', 'paired', '多个窗口可能指向同一个获胜空位，窗口数量不能代表独立威胁数。', '保留窗口基础分，按不同直接胜点计数并对至少两个胜点额外加权；K 自适应。', '不采用。六配置全部得分率 0.5；没有对局收益证据，增加叶点评估成本。candidate.py 保留供复现，第五轮从 E009 继续。'),
    ('E011_leaf_extension', '有限战术延伸与预检预算', 'paired_v3', '根节点双威胁预检耗尽短时预算；静态叶点可能停在强制攻防中间。', '预检最多额外使用总时限的 25%，随后继续主搜索；叶端最多延伸 4 个强制防守落子；只扫描新落子影响的 K 长方向和既有胜点。自我对弈后优先检查威胁点，保留后续超时前已完整验证的安全候选。', '选用 selected_v3.py 作为本次实验版本。保留 v1 和 v2；第二版延伸、预算分别做关闭消融，局部扫描单独做等价性与计时验证。第三版修正超时恢复，另做回归及最终检查。未完成旧规范 144 局、5 秒/步的正式晋级赛，不声称通过该门槛。'),
]


def main():
    for directory, title, paired, problem, method, decision in ROUNDS:
        root = RUNS / directory
        result = json.loads((root / paired / 'summary.json').read_text(encoding='utf-8'))
        manifest = json.loads((root / paired / 'manifest.json').read_text(encoding='utf-8'))
        groups = result['by_config']
        w, l, d = (sum(g[key] for g in groups.values()) for key in ('wins', 'losses', 'draws'))
        lines = [f'# {directory[:4]}：{title}', '', f'问题：{problem}', '', f'方法：{method}', '',
            '设置：串行运行，六组 N/K，每组两个不等价、无立即胜点的四手开局，交换黑白；0.1 秒/步。种子 20261004。', '',
            f'候选 SHA-256：`{manifest["candidate"]["sha256"]}`', f'对照 SHA-256：`{manifest["reference"]["sha256"]}`', '',
            '| N×K | 胜/负/和 | 得分率 | 平均每步秒 | 最长每步秒 |', '|---|---:|---:|---:|---:|']
        for key, g in groups.items():
            lines.append(f'| {key} | {g["wins"]}/{g["losses"]}/{g["draws"]} | {g["score_rate"]:.3f} | {g["mean_seconds"]:.6f} | {g["max_seconds"]:.6f} |')
        lines += ['', f'共 {w+l+d} 局，{w} 胜 {l} 负 {d} 和，得分率 {(w+.5*d)/(w+l+d):.3f}；违规 {sum(len(g["violations"]) for g in groups.values())}。', '',
            f'决定：{decision}', '', '局限：每组仅四局，同一开局交换颜色是配对样本；墙钟截止可能导致完整深度和着法随运行负载变化。没有显著性检验，不能将这一轮成绩解释为普遍棋力结论。', '',
            f'原始证据：`{paired}/manifest.json`、`games.json`、`summary.json`。manifest 保存命令、开局、环境和源码哈希；棋谱包含逐手耗时与搜索统计。']
        if directory.startswith('E007'):
            lines += ['', '初次 paired 试跑包含可一步获胜的开局，保留作为问题发现记录，不与 quiet_paired 合并。paired/probes.json 保存逐次战术采样。初始工作区快照为 baseline.py。']
        elif directory.startswith('E008'):
            lines += ['', '固定深度证据：fixed_depth.json；复现：`python assignment1/evaluation/check_root_alpha.py`。']
        elif directory.startswith('E011'):
            for folder in ('paired', 'paired_v2', 'ablation_extension', 'ablation_budget', 'holdout_vs_start', 'random_requirement', 'selfplay', 'holdout_v3', 'random_requirement_v3', 'selfplay_v3'):
                p = root / folder / 'summary.json'
                if p.exists():
                    groups2 = json.loads(p.read_text(encoding='utf-8'))['by_config']
                    x, y, z = (sum(g[key] for g in groups2.values()) for key in ('wins', 'losses', 'draws'))
                    lines += ['', f'补充 `{folder}`：{x} 胜 {y} 负 {z} 和，{x+y+z} 局。具体预算、开局和对手见该目录 manifest；自我对弈的 candidate/reference 是同算法的身份标签。']
            lines += ['', '局部扫描：32 个（局面、行棋方）对照通过全盘扫描等价测试；local_scan.json 保存七个局面各五次的计时与结果。', '', '所有结果均为本地实际运行；GPT 复盘说明与可计算的胜点证据分开保存，见 selfplay_review.json 和 review.md（生成后）。']
        (root / 'notes.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('updated five experiment notes')


if __name__ == '__main__':
    main()
