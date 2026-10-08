# 实验整理总账

> 这是整理前的初步分类。尚未移动或删除任何实验。最终归类需要结合报告主线和原始结果逐项复核。

## 分类含义

- `final_evidence`：直接支撑正式报告核心结论。
- `key_iteration`：进入算法演进主线的代表性迭代。
- `failed_iteration`：有方法论价值的失败探索，正文只保留摘要。
- `archive`：暂不进入主要叙事，人工复核后归档。

## 初步数量

- $(@{Name=archive; Count=18}.Name): 18 个目录
- $(@{Name=failed_iteration; Count=10}.Name): 10 个目录
- $(@{Name=final_evidence; Count=10}.Name): 10 个目录
- $(@{Name=key_iteration; Count=17}.Name): 17 个目录

## 安全规则

1. 先复制精选证据到新位置并核验哈希。
2. 更新报告和索引链接。
3. 运行完整测试与证据检查。
4. 最后再删除被替代的旧位置。

完整字段与逐目录状态见 `EXPERIMENT_CATALOG.csv`。
