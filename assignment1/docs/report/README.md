# 初代实验报告

主文件是 `initial_experiment_report.tex`，推荐使用 XeLaTeX 编译：

```powershell
xelatex initial_experiment_report.tex
```

报告只陈述已有证据支持的事实。新增一次实验时，先在 `experiments/runs/E编号_名称/` 保存 `manifest.json`、原始数据和 `notes.md`；再向主报告补充“问题、方法、实验设置、结果、局限、结论”，并引用 E 编号和数据路径。

`figures/` 预留给由原始数据生成的图片；不把截图、临时文件或无法复现的图直接放入报告。主文件已经包含下一阶段小节模板，后续可以直接替换其中的占位文字。
