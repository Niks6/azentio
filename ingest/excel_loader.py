"""Load .xlsx / .csv financial statements.

Produces two things:
  * retrieval blocks  -> each sheet rendered as a markdown table (chunkable)
  * metric rows       -> best-effort (label, period, value) triples for the
                         structured metrics table, so exact numeric lookups
                         ("net income in Q3 2024") can bypass RAG entirely.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_NUM = re.compile(r"^-?\(?\$?[\d,]+(\.\d+)?\)?%?$")


def _looks_numeric(v) -> bool:
    if isinstance(v, (int, float)):
        return True
    if isinstance(v, str) and _NUM.match(v.strip()):
        return True
    return False


def _to_float(v):
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace("$", "").replace(",", "").replace("%", "")
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    try:
        f = float(s)
        return -f if neg else f
    except ValueError:
        return None


def load_excel(path: str | Path) -> tuple[list[dict], list[dict]]:
    """Return (retrieval_blocks, metric_rows)."""
    path = Path(path)
    blocks: list[dict] = []
    metrics: list[dict] = []

    if path.suffix.lower() == ".csv":
        sheets = {"data": pd.read_csv(path, header=None)}
    else:
        sheets = pd.read_excel(path, sheet_name=None, header=None)

    for sheet_name, df in sheets.items():
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            continue

        # retrieval block: whole sheet as markdown (agent can read the table)
        md = df.fillna("").astype(str).to_markdown(index=False)
        blocks.append(
            {
                "text": f"Sheet: {sheet_name}\n{md}",
                "page": None,
                "source": path.name,
                "kind": "table",
                "sheet": sheet_name,
            }
        )

        # metrics: assume col 0 = row label, remaining cols = periods (from top row)
        header = df.iloc[0].fillna("").astype(str).tolist()
        for _, row in df.iloc[1:].iterrows():
            label = str(row.iloc[0]).strip()
            if not label or label.lower() == "nan":
                continue
            for ci in range(1, len(row)):
                val = _to_float(row.iloc[ci]) if _looks_numeric(row.iloc[ci]) else None
                if val is None:
                    continue
                period = header[ci] if ci < len(header) else f"col{ci}"
                metrics.append(
                    {
                        "source": path.name,
                        "sheet": sheet_name,
                        "label": label,
                        "period": period.strip(),
                        "value": val,
                    }
                )
    return blocks, metrics
