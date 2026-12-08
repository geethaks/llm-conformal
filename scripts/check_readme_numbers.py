"""List every number with a decimal point in README.md that does not match a value in a saved results
file (CSV/JSON under results/) at the README's precision. A check for the rule "every number in the
README comes from a saved results file"; anything it prints must be explained or fixed. Percentages are
compared as fractions; signs are ignored (the README writes some differences as positive drops).

  python scripts/check_readme_numbers.py
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NUM = re.compile(r"-?\d+\.\d+(?:e-?\d+)?")


def values() -> set[float]:
    out: set[float] = set()
    for f in (ROOT / "results").rglob("*"):
        if "cache" in f.parts:
            continue
        if f.suffix == ".csv":
            df = pd.read_csv(f)
            for c in df.columns:
                out.update(pd.to_numeric(df[c], errors="coerce").dropna().tolist())
                if df[c].dtype == object:  # numbers inside text cells, e.g. "[0.0251, 0.0513]"
                    out.update(float(x) for x in NUM.findall(" ".join(df[c].dropna().astype(str))))
        elif f.suffix == ".json":
            out.update(float(x) for x in NUM.findall(f.read_text(encoding="utf-8")))
    return out


def main():
    vals = [abs(v) for v in values()]
    rounded = {d: {round(v, d) for v in vals} for d in range(0, 7)}
    text = (ROOT / "README.md").read_text(encoding="utf-8").replace("−", "-")
    text = re.sub(r"\]\([^)]*\)", "]", text)  # drop link targets (arXiv ids, file paths)
    text = re.sub(r"arXiv:\d+\.\d+", "arXiv", text)  # reference ids, not results
    missing = []
    for m in re.finditer(r"\d+\.\d+%?", text):
        tok = m.group()
        pct = tok.endswith("%")
        x = float(tok.rstrip("%"))
        dec = len(tok.rstrip("%").split(".")[1])
        if pct:
            x, dec = x / 100, dec + 2
        if round(x, dec) not in rounded[min(dec, 6)]:
            missing.append((text[:m.start()].count("\n") + 1, tok))
    for line, tok in missing:
        print(f"README.md:{line}: {tok} not found in results/")
    print(f"{len(missing)} unmatched numbers")


if __name__ == "__main__":
    main()
