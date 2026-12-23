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

命令行示例用脚本模拟模型角色，实际调用本地 Python 沙箱。Q-Learning 算例中，终止后原式得到 11，按题设应为 2，输出应包含 `ERROR` 和修订复验状态 `VERIFIED`。示例一般耗时数秒，42 项离线测试在上述环境下约需 15 秒。

启动服务后打开[审校工作台](http://127.0.0.1:8765/)，也可进入[学习笔记](http://127.0.0.1:8765/learn.html)或[反例实验室](http://127.0.0.1:8765/review-room.html)。在实验室选择真正终止，设 Q 为 10，选择预测后运行验算。按 Ctrl+C 停止服务。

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
