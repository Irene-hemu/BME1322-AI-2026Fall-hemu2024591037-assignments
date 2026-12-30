# Assignment 5 · DermaMNIST 七分类与热图归因

[实验报告](report.md) · [四题讨论](analysis.md) · [逐种子核对](results/reproduction_check.json)

## 复现结果

按 2026 年 12 月 27 日勘误，每组实测与参考的 macro-F1 绝对差须 ≤ 0.030，准确率绝对差须 ≤ 0.015。两项均用未舍入值判定。

- **Windows CPU 主实验（FP32）通过 8/9 组**。MLP 种子 2 的 macro-F1 为 0.428037，差值 −0.0335。同一 CPU 上的课程原脚本也得到 0.428037。报告第 4–7 节保留完整的 CPU 主实验，与消融、预测和图表对应。
- **GPU 独立复核（AMP）通过 9/9 组**。命令见[报告第 1.3 节](report.md)，逐组对照和环境差异见第 3 节。

在下述环境运行 `python assignment5/main.py --stage summary` 即可从归档指标核对两组结果，无需数据集或权重。该命令还会在 `assignment5/results/` 生成本地查看用的 `tables.md` 和 `main_results.csv`。

## 环境与数据

以下命令在仓库根目录的 PowerShell 中执行。主实验使用 Windows、Python 3.13.12、PyTorch 2.9.1 CPU 版和 8 个计算线程。

```powershell
python -m venv assignment5/.venv
.\assignment5\.venv\Scripts\Activate.ps1
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r assignment5/requirements.txt
```

将课程提供的 `dermamnist_28.npz` 放在以下任一目录，程序按列出的顺序查找。

- `assignment5/assignment5-data/`
- `assignment5-data/`
- `assignment5/BME1322-Assignment-5-2026F/assignment5-data/`

环境变量 `ASSIGNMENT5_DATA` 可直接指定数据文件的完整路径，优先于默认目录。原始数据、训练日志和权重保留在本地。

## 运行 CPU 主实验

首次训练或补齐缺失的实验时，运行以下命令。

```powershell
Remove-Item Env:ASSIGNMENT5_REUSE_ONLY -ErrorAction SilentlyContinue
python assignment5/main.py --stage all
```

只复用已有检查点时，在运行 `main.py` 前设置 `$env:ASSIGNMENT5_REUSE_ONLY = "1"`。缺少匹配的检查点时程序会停止。输出包括预测、图表和结构化结果，手写报告与讨论保持不变。汇总时直接读取 `results/reproduction_check.json` 中归档的 GPU 结果。重新训练 GPU 九组模型的独立命令见报告第 1.3 节。

| `--stage` | 功能 |
|---|---|
| `all` | 完成 9 组主实验、13 组消融与对照、1 组加权 CNN、3 组残差 CNN、评估和汇总 |
| `train` | 训练或复用 MLP、CNN、ViT 各 3 个种子的检查点 |
| `infer` | 导出 9 份测试预测并测量每秒处理图像数 |
| `evaluate` | 复核预测一致性，拟合温度参数，绘制数据分布、训练曲线、混淆矩阵和校准图 |
| `ablations` | 训练或复用数据量、宽度、位置编码和输入掩码对照 |
| `extensions` | 核对加权 CNN、筛查阈值和验证集遮挡结果 |
| `res_cnn` | 训练或复用种子 0、1、2 的残差 CNN，复算测试指标并仅更新 `extensions.json` 中的 `custom_res_cnn` |
| `summary` | 根据已保存的结果重建表格与逐种子核对，无需数据或权重 |

## 残差 CNN 对照

在上述 CPU 环境中执行 `python assignment5/main.py --stage res_cnn`。每组检查点和日志保存在 `assignment5/runs/res_cnn_s{种子}/`。单独训练时可用 `python assignment5/train.py --model res_cnn --seed 0`，已有同名目录时可用 `--out` 另存。

## 独立推理

```powershell
python assignment5/infer.py --ckpt assignment5/runs/cnn_s0/best.pt --split test --out assignment5/runs/cnn_s0.csv
python assignment5/infer.py --model res_cnn --ckpt assignment5/runs/res_cnn_s0/best.pt --split test --out assignment5/runs/res_cnn_s0/test.csv
```

三个基准模型的短路径自动定位对应模型和种子最近一次完整运行。结构和权重均从检查点读取，`--model` 可选，用于核对模型类型。可用 `--metrics-out` 指定指标文件。

## 结果文件

- `main_metrics.json` 和 `training_curves.csv` 保存九组主实验的指标与逐轮记录。
- `calibration.json` 和 `attribution.json` 保存校准、弃权与热图案例。
- `ablations.json` 和 `extensions.json` 保存消融、配对区间、筛查与遮挡结果。
- `environment.json` 记录 CPU 主实验环境，`diagnostics.json` 保存原脚本对照、选轮及 GPU 实测记录，`reproduction_check.json` 给出两组逐种子判定及 CNN 与 ViT 的差距。
