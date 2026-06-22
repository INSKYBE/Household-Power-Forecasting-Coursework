# 提交前检查清单

个人信息和 GitHub 仓库链接已经写入报告，下面步骤用于最终复核。

## 1. 填写个人信息和 GitHub 链接

推荐使用一条命令自动写入 `report/metadata.tex`：

```bash
make finalize NAME="范子昕" STUDENT_ID="20255227111" GITHUB_URL="https://github.com/INSKYBE/Household-Power-Forecasting-Coursework"
```

这条命令会自动完成三件事：

- 写入 `report/metadata.tex`
- 重新编译 `report/main.pdf`
- 运行严格检查 `make final-check`

也可以手动编辑 `report/metadata.tex`：

```tex
\newcommand{\studentname}{你的姓名}
\newcommand{\studentid}{你的学号}
\newcommand{\researcharea}{}
\newcommand{\githuburl}{https://github.com/你的用户名/你的仓库名}
```

## 2. 如需重跑实验

当前完整实验结果已经生成。只有在你想从头复现时才需要运行：

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/run_experiments.py --epochs 24 --runs 5 --device cpu
.venv/bin/python scripts/make_report_assets.py
tectonic -o report report/main.tex
```

也可以直接运行：

```bash
make full
```

## 3. 推送到 GitHub

创建空 GitHub 仓库后，在本地执行：

```bash
git add .gitignore Makefile README.md RESULTS.md SUBMISSION_AUDIT.md SUBMISSION_CHECKLIST.md requirements.txt src scripts report figures results data/processed
git commit -m "complete household power forecasting coursework"
git branch -M main
git remote add origin https://github.com/INSKYBE/Household-Power-Forecasting-Coursework.git
git push -u origin main
```

不要提交这些内容：

- `.venv/`
- `data/raw/`
- `dist/`
- 题目 PDF 文件

## 4. 最终检查

严格检查：

```bash
make final-check
```

本地备份打包：

```bash
make package
```

提交前打开 `report/main.pdf`，确认：

- 姓名、学号、GitHub 链接正确
- 四个必需章节都在：问题介绍、模型、结果与分析、讨论
- 结果截图和 90/365 天预测曲线都能正常显示
- 参考文献存在

同时可查看 `SUBMISSION_AUDIT.md`，逐项确认题目要求与仓库证据已经对应。
