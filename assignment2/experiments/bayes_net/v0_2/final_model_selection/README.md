# V0.2 Final Model Selection

本目录比较冻结候选 H04 Feature-NB、D2d、D4b、D6b、D8a。先用固定 54,000/6,000 划分评价，再用完整 60,000 张官方训练集重新拟合，最后评价 10,000 张官方测试集。Q=4、T=64、alpha=1.0，`hole_count=0/1/2+`。

验证集 Macro-F1 最佳为 D6b：Accuracy 0.8173、Macro-F1 0.8140、Log Loss 0.5985，因此在查看测试集前冻结 D6b。正式测试结果：

| 模型 | Accuracy | Macro-F1 | Log Loss |
|---|---:|---:|---:|
| H04 Feature-NB | 0.8148 | 0.8126 | 0.6272 |
| D2d | 0.8173 | 0.8144 | 0.5931 |
| D4b | 0.8191 | 0.8161 | 0.5707 |
| D6b | 0.8199 | 0.8171 | 0.5663 |
| D8a | 0.8215 | 0.8188 | 0.5642 |

D8a 测试分数略高，但不能据此事后更换 D6b。6,000 张开发样本已参与开发流程，不能宣称完全独立。

| 文件 | 内容 |
|---|---|
| `config.json` | 候选 DAG、状态编码和数据协议 |
| `validation_metrics.csv` / `validation_confusion_*.csv` | 6,000 张验证结果 |
| `test_metrics.csv` / `test_confusion_*.csv` | 10,000 张官方测试结果 |
| `summary.json` | 选择和测试汇总 |

复现入口为 `run_final_model_selection_v0_2.py`。最终 D6b 额外边为 `H→A、H→L、G→Tu、G→Tl、Tu→U、Hb→Rv`。
