# Assignment 4：医学数据分类与回归

使用 Cleveland 心脏病数据，在相同固定五折上比较 SVM 线性核与 RBF 核，以及回归树与岭回归；通过参数扫描、剪枝和消融分析模型表现。

- [实验报告](report.md)：实验设计、结果、机制分析和 AI 使用声明。
- [讨论题](analysis.md)：双核比较、两任务的联系与回归转分类。
- [实验结果](results/)与[图片](figures/)：报告所用的统计、折外预测和图表。

## 运行

将课程提供的数据目录放在本目录下的 `assignment4-data/`，其中需包含 `heart_cleveland.csv`、`splits.json` 和 `baselines.py`。课程数据不随仓库提交。

在本目录运行：

```bash
python -m pip install -r requirements.txt
python main.py
```

输出写入 `results/` 和 `figures/`。`classify.py`、`regress.py` 和 `ablations.py` 分别负责分类、回归及消融，`common.py` 提供共用的数据与评估流程。
