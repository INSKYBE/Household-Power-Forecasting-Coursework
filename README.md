# Household Power Forecasting Coursework

本仓库为机器学习课程大作业代码与报告，任务是根据过去 90 天的家庭用电日聚合特征，直接预测未来 90 天和 365 天的全局有功功率。

## 内容

- `report/main.pdf`：最终课程报告
- `report/main.tex`：报告 LaTeX 源文件
- `src/`：数据处理、窗口构造、指标和模型代码
- `scripts/prepare_data.py`：下载并构造 UCI 日级数据
- `scripts/run_experiments.py`：训练 LSTM、Transformer 和 Conv-Transformer
- `scripts/make_report_assets.py`：生成报告中的表格截图和预测曲线
- `data/processed/`：训练集、测试集和日聚合数据
- `results/`：五轮实验指标、汇总结果和预测曲线数据
- `figures/`：报告使用的图片

## 复现实验

```bash
make setup
make full
```

`make full` 会重新构造数据、运行五轮实验、生成图片并编译报告。若只想重新编译报告，可运行：

```bash
make report
```

## 主要结果

| Horizon | 最优模型 | MSE | MAE |
| --- | --- | ---: | ---: |
| 90 天 | LSTM | 147479.51 | 292.41 |
| 365 天 | Conv-Transformer | 158912.22 | 304.00 |

详细结果见 `RESULTS.md`，完整报告见 `report/main.pdf`。
