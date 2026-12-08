"""Copy the generated tables (results/tables/*.md) into README.md between their markers, so the README
tables are always the saved files and never retyped.

  python scripts/update_readme_tables.py
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    readme = ROOT / "README.md"
    s = readme.read_text(encoding="utf-8")
    for name in re.findall(r"<!-- BEGIN (\w+) -->", s):
        table = (ROOT / "results" / "tables" / f"{name}.md").read_text(encoding="utf-8").strip()
        s, n = re.subn(rf"<!-- BEGIN {name} -->.*?<!-- END {name} -->",
                       lambda m: f"<!-- BEGIN {name} -->\n{table}\n<!-- END {name} -->", s, flags=re.S)
        assert n == 1, name
        print("inserted", name)
    readme.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    main()
