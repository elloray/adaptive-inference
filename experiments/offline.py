"""Self-contained benchmark reports usable without a server or a network."""
import csv
import json
from pathlib import Path


def write_report(root, template, payload, rows):
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)
    html = Path(__file__).with_name(template).read_text()
    css = Path(__file__).with_name("qwen_report.css").read_text()
    content = json.dumps(payload, allow_nan=False, ensure_ascii=False).replace("<", "\\u003c")
    (root / "index.html").write_text(html.replace("__STYLE__", css).replace("__DATA__", content))
