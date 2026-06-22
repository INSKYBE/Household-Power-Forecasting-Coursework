from __future__ import annotations

import argparse
import datetime as dt
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INCLUDE_PATHS = [
    ".gitignore",
    "Makefile",
    "README.md",
    "RESULTS.md",
    "SUBMISSION_AUDIT.md",
    "SUBMISSION_CHECKLIST.md",
    "requirements.txt",
    "src",
    "scripts",
    "report",
    "figures",
    "results",
    "data/processed",
]

EXCLUDE_PARTS = {
    "__pycache__",
    ".pytest_cache",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}


def should_include(path: Path) -> bool:
    rel_parts = set(path.relative_to(ROOT).parts)
    if rel_parts & EXCLUDE_PARTS:
        return False
    if path.suffix in EXCLUDE_SUFFIXES:
        return False
    return path.is_file()


def iter_files() -> list[Path]:
    files: list[Path] = []
    for rel in INCLUDE_PATHS:
        path = ROOT / rel
        if path.is_file() and should_include(path):
            files.append(path)
        elif path.is_dir():
            files.extend(file for file in path.rglob("*") if should_include(file))
    return sorted(files, key=lambda item: item.relative_to(ROOT).as_posix())


def build_package(output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    files = iter_files()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in files:
            zf.write(file, file.relative_to(ROOT).as_posix())
    return output


def main() -> None:
    today = dt.date.today().isoformat()
    parser = argparse.ArgumentParser(description="Package coursework files into a clean zip archive.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "dist" / f"household-power-coursework-{today}.zip",
        help="Output zip path.",
    )
    args = parser.parse_args()
    package_path = build_package(args.output)
    print(f"Created {package_path}")
    print(f"Included {len(iter_files())} files.")


if __name__ == "__main__":
    main()
