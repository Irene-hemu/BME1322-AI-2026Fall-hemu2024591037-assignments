# Assignment 5

在仓库根执行，建议使用独立环境：

```powershell
python -m venv assignment5/.venv
assignment5/.venv/Scripts/python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
assignment5/.venv/Scripts/python.exe -m pip install -r assignment5/requirements.txt
assignment5/.venv/Scripts/python.exe assignment5/main.py --stage all
assignment5/.venv/Scripts/python.exe assignment5/main.py --stage infer
assignment5/.venv/Scripts/python.exe assignment5/audit.py
```

数据查找顺序为 `assignment5/assignment5-data/dermamnist_28.npz`、仓库根的 `assignment5-data/dermamnist_28.npz`、原始解压包内的数据。也可设置环境变量 `ASSIGNMENT5_DATA` 为数据文件的绝对路径。数据不随代码提交。

`all` 顺序运行三模型三个种子、13次额外训练、推理核验、校准、归因和报告生成。完整且可加载的已完成运行会复用。`infer` 只根据已保存的检查点重跑测试预测。`evaluate` 在九个主实验完成后生成其指标、核验、校准及主实验图，不要求消融先完成。其他入口为 `--stage train`、`--stage ablations` 和 `--stage report`。

正式实验保存在 `runs/03_reference_environment/`；其中权重和原始CSV训练日志不提交。精选配置、40轮训练历史、指标及核验结果导出至 `results/`，预测位于 `preds/`，图位于 `figures/`。已导入的工程规范和当前状态见 `harness/CONTEXT.md`。

中断后重跑会保留原attempt并使用下一个编号。评价选择编号最新、完整且与模型、种子、40轮训练及消融设置一致的运行；导出的config.json记录source_run，便于追溯。不同设置的短测试不会替代正式结果。

22次正式训练、报告和全部图像的视觉核验已完成。当前自查为92/100，唯一未通过项是发布参考值的逐种子容差，六次macro-F1超差。原始教师脚本的零改动对照已完成：MLP seed2的40轮打印损失和验证F1、最终混淆矩阵及六项测试指标均与本实现一致，测试F1为0.4280，同样超出发布参考0.4615的容差；详见 `results/01_pipeline/reference_unmodified_comparison.json`。自查采用本项目公开的验收尺度，分值不等同于教师评分，详见 `results/self_audit.json`。

逐图说明由检查实际图片后填写，脚本以图片哈希验证已有审阅记录；生成变化后的图片需要重新检查。

原始脚本对照的现有证据可独立重验，无需训练：

```powershell
assignment5/.venv/Scripts/python.exe assignment5/reference_audit.py --compare-unmodified
```

该命令核对原始脚本SHA256、完成状态、连续40轮打印损失和验证F1，以及混淆矩阵、六项测试指标和最优验证F1。逐轮日志仅打印四位小数，核验按相同精度比较；最终JSON指标按完整精度比较。原始运行命令和线程设置见 `results/01_pipeline/reference_unmodified_mlp_s2_cpu8.command.json`。进一步核实参考偏差需要教师生成 `baseline_scores.json` 时的操作系统、依赖版本、计算设备及逐轮验证日志。
