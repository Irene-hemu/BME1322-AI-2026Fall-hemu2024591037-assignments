# E057：VCT 防守审计与 D1 对照

版本说明：本目录记录基础搜索 B0、组合方法 BF 或其候选方案的历史实验。当前正式提交为本文方法 F；统一名称见[版本管理](../../../docs/VERSION_MANAGEMENT.md)。旧防守题标签按后续反击修复记录解释。

本实验分两部分：

1. 在 5×5、K=4、剩余 7 个空位的随机合法残局中，对 BF 返回 `VCT_WIN`
   的局面使用独立穷举求解器复核。参考求解器不调用正式 AI 的候选生成、窗口图或
   VCT 代码。
2. 对历史独立 VCT 防守题比较 BF 与 D1。D1 只取消“第一个已验证防守立即返回”，
   将以完整 VCT 深度复核后的全部防守保留给 Alpha-Beta 比较。若存在已验证防守，
   未知与未检查候选不参加这次比较。

运行：

```powershell
python assignment1/evaluation/run_vct_defense_experiments.py
```

结果写入 `results.json`。这批小盘残局只能检验所采样状态，不能证明任意棋盘和任意
K 下 VCT 防守集合完整。

本次运行结论见 [RESULTS.md](RESULTS.md)。
