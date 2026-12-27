# Linux CPU 复核

同一套 Linux 6 线程配置下，九组准确率全部达标，七组 macro-F1 达标。MLP 种子 0 高出目标 0.02966，种子 2 低于目标 0.03241。Windows 8 线程与 Linux 8 线程各有 3 组和 5 组同时达标。下表的 F1 均指测试集 macro-F1，判定使用未舍入数值。

判定使用课程发布的 [baseline_scores.json](../../references/baseline_scores.json)。每组固定 40 轮，取验证集 macro-F1 最高的首个检查点。测试集准确率与 macro-F1 的绝对偏差均不超过 0.015 才算通过。各环境分别核对，正式作业仍使用原 Windows 结果。

| 模型与种子 | 参考 F1 | Windows 8 线程 | Linux 8 线程 | Linux 6 线程 | 对方存档 F1 | 本机 6 线程准确率偏差 | 本机 6 线程 F1 偏差 | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| mlp_s0 | 0.4503 | 0.4527 | 0.4321 | 0.4800 | 0.4355 | +0.00501 | +0.02966 | 超差 |
| mlp_s1 | 0.4344 | 0.4432 | 0.4743 | 0.4367 | 0.4319 | +0.00303 | +0.00233 | 通过 |
| mlp_s2 | 0.4615 | 0.4280 | 0.4444 | 0.4291 | 0.4492 | -0.00695 | -0.03241 | 超差 |
| cnn_s0 | 0.5497 | 0.5304 | 0.5199 | 0.5429 | 0.5533 | +0.00497 | -0.00679 | 通过 |
| cnn_s1 | 0.5891 | 0.5924 | 0.5956 | 0.5946 | 0.5923 | +0.00195 | +0.00554 | 通过 |
| cnn_s2 | 0.5885 | 0.5676 | 0.5804 | 0.5744 | 0.5827 | -0.00095 | -0.01411 | 通过 |
| vit_s0 | 0.5425 | 0.5596 | 0.5493 | 0.5398 | 0.5502 | -0.00103 | -0.00271 | 通过 |
| vit_s1 | 0.5591 | 0.5826 | 0.5444 | 0.5470 | 0.5499 | -0.00902 | -0.01208 | 通过 |
| vit_s2 | 0.5650 | 0.5415 | 0.5627 | 0.5638 | 0.5580 | -0.00744 | -0.00117 | 通过 |

## 实验记录

[九组明细](linux_cpu/comparison.csv) 保留未舍入的指标、最佳轮次和本机 6 线程检查点的 SHA-256。另有两次早期试跑，均只把训练脚本中的线程数改为 6，未显式绑定 CPU 或设置三个线程环境变量。这两次结果不计入上表。

- [Python 3.12.16 的三组 MLP](linux_cpu/pilot_312.csv) 均超差。种子 1 当时选中第 27 轮，macro-F1 为 0.45276。这次完整复跑选中第 25 轮，得到 0.43673。
- [Python 3.13.12 的 MLP 种子 2](linux_cpu/pilot_313.csv) 得到 0.44739，单组达标，未在该配置下复跑其余八组。

[首轮对照](linux_cpu/paired_epoch.json)、[40 轮对照](linux_cpu/paired.json)和[首批数值差异](linux_cpu/numerics.json)分别记录两份实现的首轮轨迹、MLP 种子 2 的完整核对和跨环境差异。数值差异文件中的二元数组依次表示不同元素数和最大绝对差。文件名以 `first_` 开头的记录是独立首批检查，`repeat_1` 至 `repeat_3` 是对 `first_312_6` 的重复检查。

## 哪些差异影响训练

对照仓库固定在 [liuzhr666 的作业五，提交 17048c2](https://github.com/liuzhr666/BME1322-2026F-Assignments/tree/17048c2aeca267cfa7d2684a3449df541d73a182/assignment5)。对方的 [复核记录](https://github.com/liuzhr666/BME1322-2026F-Assignments/blob/17048c2aeca267cfa7d2684a3449df541d73a182/assignment5/reference_cpu.json) 和本机重跑结果分开列出。下列对照只使用本机训练的权重。

- **数据和模型。** 双方均按官方划分训练，使用相同的增强顺序和归一化参数。对方显式生成批次索引并手动消耗验证随机种子，本项目复用训练进程并用 DataLoader 验证。两边的 ReLU 原地操作、CNN 全局均值写法及 ViT 返回的注意力形状有区别。MLP 种子 2、CNN 和 ViT 种子 0 各比较两轮增强输入与标签，均完全相同。另行对照完整首轮，三组各 54 步损失、轮末模型状态、验证 logits 和父进程随机数状态均一致。注意力图与掩码消融不参与主实验，双方对遮挡区域使用的填充值不同。
- **检查点和推理。** 本机用双方训练入口各跑 MLP 种子 2，40 轮训练损失、验证准确率、验证 macro-F1 和学习率逐轮一致，均选第 24 轮。最佳权重与缓冲区共 16 个张量全部相等，FP32 与对方 FP64 方式的 2,005 个预测类别全部相同。对方 Xeon 存档选第 36 轮。没有该机器的逐轮日志，无法确定跨机器首次分歧。另将九个本机检查点改为双精度、每批 128 张推理，18,045 个分类结果均未改变。
- **版本和线程。** MLP 种子 2 的一组独立首轮对照中，Python 3.12.16 与 3.13.12 均使用 6 线程，54 步的输入、逐层输出、梯度和更新后权重哈希相同。在 3.13.12 下把线程配置从 6 改为 8，首批数据和初始权重相同，第一层全连接输出最大绝对差为 1.43 × 10⁻⁶，第一次 AdamW 更新后有 1,539 个参数值不同。另用 3.12.16、6 线程独立启动四次首批检查，梯度哈希相同，其中一次更新后的参数哈希不同。固定梯度在同一进程重放 60 次则全部一致。证据表明线程配置会影响数值，尚不足以将跨机差异归因到某一种硬件或软件。
- **少数类的影响。** 以 MLP 种子 0 为例，本机 6 线程比对方的 macro-F1 高 0.0444。其中 akiec 和 df 两类分别贡献约 0.0169 和 0.0110。df 共 23 张，两边各预测 3 张为 df，本机命中 2 张，[对方命中 1 张](https://github.com/liuzhr666/BME1322-2026F-Assignments/blob/17048c2aeca267cfa7d2684a3449df541d73a182/assignment5/preds/mlp_s0/metrics.json)。这是两次运行的差异，本仓库的课程参考文件没有逐种子混淆矩阵。

## 复查方法

本机为 WSL2 Ubuntu 24.04，i9-13900K，PyTorch 显示 AVX2。6 线程组用 Python 3.12.16、SciPy 1.18.1、Matplotlib 3.10.9，8 线程组用 Python 3.13.12 和原 requirements.txt。两组均为 PyTorch 2.9.1+cpu、torchvision 0.24.1+cpu、NumPy 2.5.4、Pillow 13.0.0、scikit-learn 1.9.1，训练用 4 个数据加载进程。6 线程组并行训练三个种子，分别绑定 8 个 WSL 逻辑处理器，不能保证与对方 Xeon Gold 6226R 的 8 个物理核等价。数据 SHA-256 为 `1a309fec2e33bb6aba88e7d078e5ccbb9736c84a0b415ac197eb3c8fa331e050`。

在仓库根目录用 Bash 运行。先按 README 放置数据，或将 ASSIGNMENT5_DATA 指向现有文件。首批检查仅读取训练图像和标签，输出可跨机器比较的哈希，不保存训练权重。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
python assignment5/cpu_probe.py --seed 2 --threads 6 > first.json
python assignment5/cpu_probe.py --seed 2 --threads 6 --compare first.json
python assignment5/train.py --model mlp --seed 2 --threads 6
```

完整复跑使用 [Python 3.12.16 依赖](linux_cpu/versions.txt)和[九组启动脚本](linux_cpu/rerun.sh)。先设置 `ASSIGNMENT5_DATA`，再从仓库根目录执行 `bash assignment5/results/01_pipeline/linux_cpu/rerun.sh assignment5/runs/linux_repeat`，目标目录需尚未创建，父目录需存在。脚本中的 CPU 编号适用于本机 32 个逻辑处理器，换机器时需按可用 CPU 调整。训练权重、原始数据和本地运行目录不随 Git 提交。
