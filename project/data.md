# 数据来源与复现范围

## 教材与许可

| 来源 | 实验参考快照 | 用途与许可 |
|---|---|---|
| [BME1322 课程手册](https://github.com/BME1322-2026-ShanghaiTech/BME1322-2026F-ShanghaiTech) | `dc87a16`，全量开发快照 `6baec81` | [课程专用许可](https://github.com/BME1322-2026-ShanghaiTech/BME1322-2026F-ShanghaiTech/blob/dc87a16b5ca9ed4c70a1ac1639d42f177d23ec7a/LICENSE)。仅供 2026 秋季注册学生和教学团队学习，禁止公开分发、商业使用及向课程外人员共享。 |
| [D2L 中文版](https://github.com/d2l-ai/d2l-zh) | `e6b18cc` | 迁移评测。入选历史版本的 LICENSE 已核对为 Apache 2.0。 |

有课程访问权限时，可在作业仓库根目录运行 `python -m project.src.data_loader.fetch_readonly_manual` 获取只读手册，用于工作台全书搜索。D2L 可从上表的教材仓库获取。核查历史勘误时，选择修复前的自然小节，同时从同一版本提取前文。送入模型的内容不含 Issue、PR、修订差异或答案。

## 评测范围

课程手册开发集包含 29 个小节中的 30 个目标。含错版与修正版合计 58 份输入。课程手册泛化测试集包含 6 个已合并修复和 4 个开放问题。D2L 的 20 个目标分布在 19 个小节。三组均按开发回测报告。

[汇总结果](results/results.csv)取自[报告附表 A3](report.md#table-a3)。Recall 按目标计，Precision 按报警计。手册开发集的 Precision 只统计含错版。未随项目分发教材原文、推理请求或逐轮实验档案。离线示例用于验证程序流程，无法从示例重建三组评测成绩。
