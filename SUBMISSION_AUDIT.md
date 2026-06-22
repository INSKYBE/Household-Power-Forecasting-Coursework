# 作业要求对照审计

本文件把题目 PDF 中的硬性要求逐项映射到当前仓库证据，便于最终提交前快速核验。

## 题目要求与当前证据

| 要求 | 当前证据 | 状态 |
| --- | --- | --- |
| 报告包含问题介绍、模型、结果与分析、讨论四部分 | `report/main.tex` 中四个同名 `\section{...}` | 已满足 |
| 使用 LSTM 模型 | `src/models.py` 中 `LSTMForecaster`；报告模型章节；`results/summary.csv` 中 `lstm` | 已满足 |
| 使用 Transformer 模型 | `src/models.py` 中 `TransformerForecaster`；报告模型章节；`results/summary.csv` 中 `transformer` | 已满足 |
| 使用自拟改进模型 | `src/models.py` 中 `ConvTransformerForecaster`；报告模型章节；`figures/model_diagram.png` | 已满足 |
| 基于过去 90 天预测未来 90 天和 365 天 | `results/run_config.json` 中 `input_length=90`、`horizons=[90,365]` | 已满足 |
| 90 天和 365 天任务分别训练 | `scripts/run_experiments.py` 对每个 `horizon` 重新构造窗口并独立训练模型 | 已满足 |
| 报告说明数据切分、窗口数量和训练配置 | `report/main.tex` 中 Table 1 和 Table 2 | 已满足 |
| 使用 MSE 和 MAE 两种指标 | `src/metrics.py`、`results/metrics.csv`、`results/summary.csv` | 已满足 |
| 至少五轮实验并报告均值和标准差 | `results/metrics.csv` 每个 horizon/model 有 5 个 run；`results/summary.csv` 有 mean/std | 已满足 |
| 结果以截图形式贴在报告中 | `figures/metrics_table.png` 被报告引用为 Figure 3 | 已满足 |
| 绘制 power 预测与 Ground Truth 对比曲线 | `figures/prediction_h90.png`、`figures/prediction_h365.png` 被报告引用 | 已满足 |
| 比较三种方法 | 报告“结果与分析”章节和 `RESULTS.md` | 已满足 |
| 判断结果是否合理 | `report/main.tex` 的 Table 3 和“结果合理性”段落；`RESULTS.md` 的 Sanity Check | 已满足 |
| 讨论结论边界和局限性 | 报告“讨论”章节说明数据来源、直接多步预测和平滑/峰值风险等限制 | 已满足 |
| 注明参考文献 | `report/main.tex` 的参考文献部分；`report/references.bib` | 已满足 |
| 注明 AI 工具辅助撰写 | 报告“讨论”章节说明使用 Codex 辅助整理文字 | 已满足 |
| PDF 中附上 GitHub 链接 | `report/metadata.tex` 的 `\githuburl` 字段 | 已满足 |
| 报告列明作者信息和贡献 | 报告标题区和 `report/metadata.tex` | 已满足 |
| 完整代码提交到 GitHub | 远程仓库 `https://github.com/INSKYBE/Household-Power-Forecasting-Coursework` | 已满足 |

## 自动检查

草稿检查允许个人信息和 GitHub 占位符：

```bash
make draft-check
```

最终检查不允许占位符：

```bash
make final-check
```

当前最终检查应通过；若后续修改报告或结果，请重新运行 `make final-check`。
