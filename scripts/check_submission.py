from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    "report/main.tex",
    "report/metadata.tex",
    "report/main.pdf",
    "report/references.bib",
    "figures/daily_power_overview.png",
    "figures/model_diagram.png",
    "figures/metrics_table.png",
    "figures/prediction_h90.png",
    "figures/prediction_h365.png",
    "results/metrics.csv",
    "results/summary.csv",
    "results/predictions_h90.csv",
    "results/predictions_h365.csv",
    "data/processed/train.csv",
    "data/processed/test.csv",
    "src/data.py",
    "src/models.py",
    "Makefile",
    "README.md",
    "RESULTS.md",
    "SUBMISSION_AUDIT.md",
    "SUBMISSION_CHECKLIST.md",
    "requirements.txt",
    "scripts/run_experiments.py",
    "scripts/make_report_assets.py",
    "scripts/check_submission.py",
    "scripts/update_metadata.py",
    "scripts/package_submission.py",
]

REQUIRED_SECTIONS = ["问题介绍", "模型", "结果与分析", "讨论"]
REQUIRED_MODELS = ["lstm", "transformer", "conv_transformer"]
REQUIRED_HORIZONS = [90, 365]
PLACEHOLDER_PATTERNS = [
    "待补充",
    "USER/REPO",
    "你的姓名",
    "你的学号",
    "你的研究方向",
    "你的用户名",
    "你的仓库名",
]


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def parse_metadata(metadata_text: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for key in ["studentname", "studentid", "researcharea", "githuburl"]:
        match = re.search(rf"\\newcommand\{{\\{key}\}}\{{(.*?)\}}", metadata_text)
        if match:
            fields[key] = match.group(1).strip()
    return fields


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require_float(row: dict[str, str], column: str, label: str, failures: list[str]) -> None:
    value = row.get(column, "")
    try:
        float(value)
    except ValueError:
        failures.append(f"{label} has non-numeric {column}: {value!r}")


def check_experiment_outputs(failures: list[str]) -> None:
    metrics_path = ROOT / "results" / "metrics.csv"
    summary_path = ROOT / "results" / "summary.csv"
    run_config_path = ROOT / "results" / "run_config.json"

    if metrics_path.exists():
        metrics_rows = read_csv_rows(metrics_path)
        for horizon in REQUIRED_HORIZONS:
            for model in REQUIRED_MODELS:
                rows = [
                    row
                    for row in metrics_rows
                    if row.get("horizon") == str(horizon) and row.get("model") == model
                ]
                run_ids = {row.get("run") for row in rows if row.get("run")}
                if len(run_ids) < 5:
                    failures.append(
                        f"metrics.csv has fewer than 5 runs for horizon={horizon}, model={model}"
                    )
                for row in rows:
                    label = f"metrics.csv horizon={horizon}, model={model}, run={row.get('run')}"
                    require_float(row, "mse", label, failures)
                    require_float(row, "mae", label, failures)

    if summary_path.exists():
        summary_rows = read_csv_rows(summary_path)
        for horizon in REQUIRED_HORIZONS:
            for model in REQUIRED_MODELS:
                matches = [
                    row
                    for row in summary_rows
                    if row.get("horizon") == str(horizon) and row.get("model") == model
                ]
                if len(matches) != 1:
                    failures.append(f"summary.csv should contain exactly one row for {horizon},{model}")
                    continue
                label = f"summary.csv horizon={horizon}, model={model}"
                for column in ["mse_mean", "mse_std", "mae_mean", "mae_std"]:
                    require_float(matches[0], column, label, failures)

    if run_config_path.exists():
        config = json.loads(read_text(run_config_path))
        if int(config.get("input_length", -1)) != 90:
            failures.append("run_config.json should record input_length=90")
        if int(config.get("runs", 0)) < 5:
            failures.append("run_config.json should record at least 5 runs")
        if sorted(int(item) for item in config.get("horizons", [])) != REQUIRED_HORIZONS:
            failures.append("run_config.json should record horizons [90, 365]")
        if sorted(config.get("models", [])) != sorted(REQUIRED_MODELS):
            failures.append("run_config.json should record all three required models")

    for horizon in REQUIRED_HORIZONS:
        pred_path = ROOT / "results" / f"predictions_h{horizon}.csv"
        if not pred_path.exists():
            continue
        pred_rows = read_csv_rows(pred_path)
        if len(pred_rows) < horizon:
            failures.append(f"predictions_h{horizon}.csv has fewer than {horizon} prediction days")
        if pred_rows:
            missing = [
                column
                for column in ["date", "ground_truth", *REQUIRED_MODELS]
                if column not in pred_rows[0]
            ]
            if missing:
                failures.append(f"predictions_h{horizon}.csv missing columns: {', '.join(missing)}")


def check_compiled_pdf(
    fields: dict[str, str],
    failures: list[str],
    warnings: list[str],
) -> None:
    pdf_path = ROOT / "report" / "main.pdf"
    if not pdf_path.exists():
        return

    pdftotext = shutil.which("pdftotext")
    if pdftotext is None:
        warnings.append("pdftotext is not available; skipped compiled PDF text checks")
        return

    result = subprocess.run(
        [pdftotext, "-layout", str(pdf_path), "-"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        failures.append("pdftotext could not extract text from report/main.pdf")
        return

    pdf_text = result.stdout
    compact_text = re.sub(r"\s+", "", pdf_text)
    for section in REQUIRED_SECTIONS:
        if section not in compact_text:
            failures.append(f"compiled PDF text missing section: {section}")

    github_url = fields.get("githuburl", "")
    if github_url and github_url not in pdf_text:
        failures.append("compiled PDF text does not contain githuburl from metadata")

    for expected in [
        "Figure 3",
        "Figure 4",
        "Figure 5",
        "Ground Truth",
        "Table 3",
        "训练均值基线",
        "结果合理性",
        "参考文献",
        "Codex",
    ]:
        if expected not in pdf_text:
            failures.append(f"compiled PDF text missing expected content: {expected}")


def check(args: argparse.Namespace) -> int:
    failures: list[str] = []
    warnings: list[str] = []
    fields: dict[str, str] = {}

    for rel_path in REQUIRED_FILES:
        path = ROOT / rel_path
        if not path.exists():
            failures.append(f"missing required file: {rel_path}")
        elif path.stat().st_size == 0:
            failures.append(f"empty required file: {rel_path}")

    main_tex_path = ROOT / "report" / "main.tex"
    metadata_path = ROOT / "report" / "metadata.tex"
    if main_tex_path.exists():
        main_tex = read_text(main_tex_path)
        for section in REQUIRED_SECTIONS:
            if rf"\section{{{section}}}" not in main_tex:
                failures.append(f"missing report section: {section}")
        if "报告草稿" in main_tex:
            failures.append("report title still says draft")
        if "\\href{\\githuburl}" not in main_tex:
            failures.append("report does not render the githuburl metadata field")
        if "\\begin{thebibliography}" not in main_tex:
            failures.append("report does not include a reference section")
        if "Codex" not in main_tex:
            failures.append("report does not disclose Codex-assisted writing")
        for method_name in ["LSTM", "Transformer", "Conv-Transformer"]:
            if method_name not in main_tex:
                failures.append(f"report does not mention required method: {method_name}")
        for figure in [
            "../figures/metrics_table.png",
            "../figures/prediction_h90.png",
            "../figures/prediction_h365.png",
        ]:
            if figure not in main_tex:
                failures.append(f"report does not include required result figure: {figure}")
        for phrase in ["结果合理性", "训练均值基线", "窗口数量", "当前结果是可信"]:
            if phrase not in main_tex:
                failures.append(f"report missing quality-analysis phrase: {phrase}")

    if metadata_path.exists():
        metadata = read_text(metadata_path)
        fields = parse_metadata(metadata)
        for key in ["studentname", "studentid", "githuburl"]:
            if key not in fields:
                failures.append(f"metadata missing field: {key}")

        placeholder_hits = [pattern for pattern in PLACEHOLDER_PATTERNS if pattern in metadata]
        if placeholder_hits and not args.allow_placeholders:
            failures.append(
                "metadata still contains placeholders: " + ", ".join(sorted(set(placeholder_hits)))
            )
        elif placeholder_hits:
            warnings.append(
                "metadata placeholders remain for draft mode: " + ", ".join(sorted(set(placeholder_hits)))
            )

        github_url = fields.get("githuburl", "")
        if github_url and not github_url.startswith("https://github.com/"):
            failures.append("githuburl should start with https://github.com/")

    check_experiment_outputs(failures)
    check_compiled_pdf(fields, failures, warnings)

    readme_path = ROOT / "README.md"
    if readme_path.exists():
        readme = read_text(readme_path)
        for expected in [
            "report/main.pdf",
            "RESULTS.md",
            "SUBMISSION_AUDIT.md",
            "make finalize",
            "data/processed/",
        ]:
            if expected not in readme:
                failures.append(f"README.md missing expected project entry: {expected}")

    audit_path = ROOT / "SUBMISSION_AUDIT.md"
    if audit_path.exists():
        audit = read_text(audit_path)
        for expected in [
            "LSTM",
            "Transformer",
            "自拟改进模型",
            "MSE",
            "MAE",
            "五轮实验",
            "结果合理性",
            "GitHub 链接",
            "已满足",
        ]:
            if expected not in audit:
                failures.append(f"SUBMISSION_AUDIT.md missing expected audit text: {expected}")

    results_md_path = ROOT / "RESULTS.md"
    if results_md_path.exists():
        results_md = read_text(results_md_path)
        for expected in [
            "LSTM",
            "Transformer",
            "Conv-Transformer",
            "147479.51",
            "158912.22",
            "Sanity Check",
        ]:
            if expected not in results_md:
                failures.append(f"RESULTS.md missing expected result text: {expected}")

    checklist_path = ROOT / "SUBMISSION_CHECKLIST.md"
    if checklist_path.exists():
        checklist = read_text(checklist_path)
        for expected in [
            "make finalize",
            "git add",
            "SUBMISSION_AUDIT.md",
            "make final-check",
            "make package",
        ]:
            if expected not in checklist:
                failures.append(f"SUBMISSION_CHECKLIST.md missing expected checklist text: {expected}")

    if warnings:
        print("Warnings:")
        for item in warnings:
            print(f"  - {item}")

    if failures:
        print("Submission check failed:")
        for item in failures:
            print(f"  - {item}")
        return 1

    print("Submission check passed.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Check coursework report and generated artifacts.")
    parser.add_argument(
        "--allow-placeholders",
        action="store_true",
        help="Allow metadata placeholders while drafting. Omit this before final submission.",
    )
    raise SystemExit(check(parser.parse_args()))


if __name__ == "__main__":
    main()
