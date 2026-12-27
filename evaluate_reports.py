"""Compares the quality of saved reports. Free: makes no API calls.

All reports:  .venv\\Scripts\\python.exe evaluate_reports.py
Some:         .venv\\Scripts\\python.exe evaluate_reports.py reports\\<name>.json ...
"""

import sys
from pathlib import Path

from dashboard.data import load_report, saved_reports
from services.quality_service import score_report, usage_summary
from services.report_service import REPORTS_DIR

MOST_COLUMNS = 5


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows terminals may default to less
    paths = [Path(a) for a in sys.argv[1:]] or saved_reports(REPORTS_DIR)[:MOST_COLUMNS]
    reports = [(path, report) for path in paths if (report := load_report(path))]
    if not reports:
        print("[FIX]  No readable report found. Run research first.")
        return 1

    reports.reverse()  # oldest on the left, so improvement reads left to right
    print("Scores from 0 to 100. A dash means it could not be measured.\n")
    print(f"{'':24}" + "".join(f"{r.generated_at:%m-%d %H:%M}".rjust(15) for _, r in reports))
    scores = [score_report(report) for _, report in reports]
    for row in zip(*scores, strict=True):
        cells = ("-" if m.score is None else f"{m.score} {m.rating}" for m in row)
        print(f"{row[0].name:24}" + "".join(cell.rjust(15) for cell in cells))
    usage = [usage_summary(report) for _, report in reports]
    for name in usage[0]:
        print(f"{name:24}" + "".join(u[name].rjust(15) for u in usage))

    path, newest = reports[-1]
    print(f"\nDetails for {path.name}:")
    for metric in score_report(newest):
        print(f"- {metric.name}: {metric.detail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
