# BME1322-AI-2026Fall-hemu2024591037-assignments

本仓库用于提交何沐（2024591037）的 BME1322（人工智能）课程作业。

## 提交规则

`main` 分支按“一个作业一个文件夹”组织内容。作业目录使用固定编号命名：

```
assignment0/
assignment1/
assignment2/
```

目录名中的编号对应课程作业编号；目录内保存该作业的代码、报告、实验记录和运行说明。每个作业完成后，为 `main` 上的提交创建对应作业编号的 Git tag，例如 `assignment0`、`assignment1`。tag 指向整个仓库的某次提交，不是单独绑定一个目录；阅读该提交中的对应作业目录即可定位提交材料。

为便于按作业阅读和保留开发历史，每个作业仍可使用独立分支，分支命名规则保持不变：

```
assignment0_subject
```

其中 `assignment0` 替换为作业编号，`subject` 替换为该作业主题。作业分支与 `main` 中对应作业目录的内容保持一致；分支用于开发与历史阅读，`main` 的作业目录和 tag 用于统一提交入口与版本定位。

## Assignment 1：广义五子棋

- [报告](assignment1/report.md)：算法设计、迭代思考、实验结果与贡献。
- [运行说明](assignment1/README.md)：三种模式、参数配置与测试命令。
- [实验依据](assignment1/experiments/final_evidence/README.md)：最终比较与机制分析。

正式 AI 为 `assignment1/gomoku_ai.py`，当前方法记为 F。
