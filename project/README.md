# Review Agent · 教材公式与算例审校

[项目计划书](proposal.md) · [书面报告](report.md) · [PDF](report.pdf) · [评测结果](results/results.csv) · [数据来源](data.md) · [AI 使用声明](ai-usage.md)

## 离线运行

以下命令在作业仓库根目录执行。建议使用 Python 3.11–3.13，测试环境为 Windows、Python 3.13.12。[配置文件](src/configs/audit.yaml)中固定随机种子 42，模型温度为 0。

```bash
python -m pip install -r project/src/requirements.txt
python -m project.src
python -m pytest -q project/src/tests
python -m project.src.web.server
```

命令行示例用脚本模拟模型角色，实际调用本地 Python 沙箱。Q-Learning 算例中，终止后原式得到 11，按题设应为 2，输出应包含 `ERROR` 和修订复验状态 `VERIFIED`。示例一般耗时数秒，本次在上述环境下运行 43 项离线测试，全部通过，用时 12.37 秒。

## 网页演示

启动本地服务后，浏览器打开[审校工作台](http://127.0.0.1:8765/)。网页使用已保存的开发实验结果。浏览、回放、改参验算和复验都无需模型账号。按 Ctrl+C 停止服务。

- [章节审阅](http://127.0.0.1:8765/chapter.html)默认定位到 9.3.4 ε 衰减策略。点击「看修正版」可对照含错版和修正版。左侧可切换手册的 29 对小节、19 份 D2L 记录以及 8 个演示小节。人工裁定保存在当前浏览器。
- [运行回放](http://127.0.0.1:8765/replay.html)可逐步查看 Q-Learning 的终止条件和[条件概率](http://127.0.0.1:8765/replay.html#probability)的舍入检查。也可以从章节审阅进入具体核查点的回放。
- [学习笔记](http://127.0.0.1:8765/learn.html)能对照各节的原文片段。[反例实验室](http://127.0.0.1:8765/review-room.html)中选「真正终止」，设 Q 为 10，预测「不同」后运行。进入人工裁定后，题目改为仅因计时暂停，此时应保留后续价值，再复验修订。

[网页回放数据](results/web_replay.json.gz)包含页面所需的审校记录及对应片段，限课程内使用。全书检索和部分演示的整章阅读需要按[数据说明](data.md)准备只读手册。没有本地手册也可查看审校小节与实验回放。

## 联网审校

在本机 `project/.env` 配置兼容 Chat Completions 的接口，填写 `API_KEY`、`BASE_URL` 和 `MODEL`。模型名须与配置中的 `deepseek-v4.1-flash-1214` 一致。提交问题或新小节会把相应输入发送至模型服务，可能产生费用。本地缓存位于 Git 忽略的 `project/_readonly_cache/`。

```bash
python -m project.src.web.server --live
```

也可以用以下命令比较 Review Agent 与 Single-LLM。把两个文件路径换成待审 Markdown 小节及同版本前文，缺少前文时省略 `--preceding`。数据集参数仅标记输入所属组别。

```bash
python -m project.src --live --section section.md --preceding preceding.md --dataset "课程手册开发集"
```

另外两组名称为“课程手册泛化测试集”和“跨教材迁移测试集（D2L）”。[附表 A5](report.md#table-a5)中的跨角色调试由 `model.debug_strategy` 选择执行器自行修复或审计器诊断后修复。分角色深度思考由 `model.deepseek_thinking_nodes` 控制，设为空列表可关闭所有角色的思考。报告中的完整配置每份输入平均调度约 100.5 秒，实际用时受网络、重试与缓存影响。
