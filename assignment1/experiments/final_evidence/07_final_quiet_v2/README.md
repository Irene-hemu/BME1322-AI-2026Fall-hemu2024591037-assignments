# 正式算法复验：quiet-v2 开局与单变量消融

所有对局使用五秒预算、固定源码、种子 20261011，串行运行。

- 整体比较：F 对 B0，7×7/K=4、9×9/K=4、9×9/K=5 各五开局换色，共 30 局。
- 消融：11 项单变量，各测六道战术题与一个重型题，每题三次；基线在连续性能批次前后测量。
- 消融对局：每变体对 F 在 7×7/K=4、9×9/K=4 各一开局换色，共 44 局。
- 新开局：排除双方假设先行时五 ply 内的强制胜，旋转/镜像去重。战术局面不混入主得分。旧 E035 标签不用于判定。
- 每步保存协议、用时、深度、阶段信息；逐局独立重放。

整体比较与消融对局用途不同，不能把 74 局合并为同一胜率。短强制胜筛查不能保证理论均势。

源码与运行器哈希见 manifest.json。对局开局和精确命令见各子目录 manifest.json；固定题逐次结果见 ablation_performance.json；全部完成后生成 completed.json。

运行器：evaluation/run_final_report_study.py --output assignment1/experiments/final_evidence/07_final_quiet_v2。

旧开局批次保存在 06_final_algorithm_study，仅用于筛查方法复盘，不与新协议结果混合。
