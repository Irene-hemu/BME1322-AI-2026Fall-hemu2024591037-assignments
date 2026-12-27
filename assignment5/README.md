# Assignment 5 · 皮肤镜七分类与归因

[实验报告](report.md) · [四题讨论](analysis.md) · [逐图判读](attribution_notes.md) · [复现核对](results/reproduction_check.json)

## 复现实验

在仓库根目录运行。正式实验使用 Windows、Python 3.13.12、PyTorch 2.9.1 CPU 版和 8 个计算线程。将课程数据文件放在 `assignment5/assignment5-data/dermamnist_28.npz`。也支持仓库根的 `assignment5-data/` 和原解压包目录。环境变量 `ASSIGNMENT5_DATA` 可指定文件绝对路径，优先于上述目录。

```powershell
python -m venv assignment5/.venv
$py = "assignment5/.venv/Scripts/python.exe"
& $py -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r assignment5/requirements.txt
& $py assignment5/main.py --stage all
& $py assignment5/audit.py
```

| 阶段 | 用途 | 所需本地文件 |
|---|---|---|
| `documents` | 直接从提交的结果重建报告和讨论 | 课程数据、仓库内的结果和图 |
| `all` | 完成九组主实验、十三组消融和一组加权训练，生成预测、指标、归因图与文档 | 课程数据，已有完整训练会复用 |
| `train` / `ablations` | 分别训练主模型或消融模型 | 课程数据 |
| `infer` | 只重跑九组主模型的测试预测 | 课程数据与主实验运行目录 |
| `evaluate` | 导出主实验记录，核验推理、校准并绘图 | 同上 |
| `weighted` | 单独训练逆频率加权 CNN，固定种子 0 | 课程数据 |
| `extensions` | 复用或训练加权 CNN，复算阈值和遮挡对照，更新文档 | 课程数据、主实验运行目录及已导出的原实验结果 |
| `report` | 重新生成全部分析和报告 | 课程数据与全部 23 组运行目录 |

只核对报告时，可将命令中的 `all` 改为 `documents` 并在该步结束。该模式读取存档数值，不执行训练或推理。完整自查 `audit.py` 需要本地运行目录。

本地训练目录为 `runs/03_reference_environment/`。程序按配置查找最近一次完整运行，检查权重、训练日志和预测，跳过中断记录并递增 attempt 编号。原始数据、权重和训练 CSV 均不提交。

- [主实验](results/02_main/)和[消融实验](results/03_ablations/)按运行保存指标、配置、训练历史、内存和权重哈希。`source_run` 相对 `assignment5/`。全量样本按 `range(start, stop, step)` 记录，子集保留抽样顺序。
- [逐图预测](preds/)中每份 CSV 对应一份推理指标。报告从这份指标读取吞吐量，单独重跑推理后用 `documents` 更新报告。
- 主实验目录还包含校准和推理核验。风险曲线在绘图时计算，掩码配对统计复用训练保存的测试预测。

[补充实验](results/04_extensions/)与原有 22 组分开保存。权重由训练集计数计算。黑色素瘤二分类在验证集选择敏感度至少 90% 的最高阈值，报告测试漏检、误报及总标阳数。热图遮挡使用全部验证图，比较等面积的随机、中央和翻转掩码。补充核验单列在自查结果中，不调整评分权重。

## 核对发布参考

Linux CPU 的独立对照与首批次检查见[运行环境核对](results/01_pipeline/linux_cpu.md)。训练入口 `train.py` 可用 `--threads` 指定计算线程数，默认仍为 8。非默认线程数未指定 `--out` 时，训练输出单独写入 `runs/cpu_threads_<线程数>/`，不参与正式实验的自动复用。

所有准确率均在 ±0.015 内。MLP 种子 2、CNN 种子 0 和 2、ViT 三个种子的 macro-F1 超差。按项目内部[自查表](results/self_audit.json)通过 12/13 项，共 92/100。课程成绩由教师评定。

把原始 `baselines.py` 放在课程数据旁，可分别验证原脚本的存档对照和重跑九次首轮对照。

```powershell
& $py assignment5/reference_audit.py --compare-unmodified
& $py assignment5/reference_audit.py --first-epochs
```

第一条命令核验课程脚本 SHA256、退出状态、MLP 种子 2 的 40 轮日志及最终指标。第二条使用原始模型、训练函数和 4 个非持久训练 worker，每组只跑一个预热轮，验证和末次预测都使用验证集。详见[完整对照](results/01_pipeline/reference_unmodified_comparison.json)和[首轮对照](results/01_pipeline/reference_first_epochs.json)。

如需进一步定位偏差，在已有九组主实验权重的环境中运行以下命令。存档对照使用 Python 3.12.10 和上述依赖版本。

```powershell
& $py assignment5/reference_audit.py --diagnose
& $py assignment5/reference_audit.py --model vit --seed 2 --device cpu --threads 8
& $py assignment5/main.py --stage documents
```

第一条命令用课程模型复算九组预测，比较 8 和 24 线程的一步更新，并在验证集上评估六模型等权平均。第二条用课程训练函数重跑 ViT 种子 2 的 40 轮，比较逐轮日志和最佳权重。该对照复用四个训练 worker，验证和测试使用主进程。诊断写入 `results/01_pipeline/`，保留原有训练目录和预测。

归因图判读对应已检查的图像版本。自查会核验全部 32 张图片的 SHA256。若重新训练改变了案例或图像，需重新检查相应图像和文字。
