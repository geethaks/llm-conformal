"""Dataset download and loading for MMLU (English) and JMMLU (Japanese).

Sources (pinned; see DATA_NOTES.md for licences):
  MMLU : Hugging Face `cais/mmlu`, config "all" (MIT licence).
  JMMLU: GitHub `nlp-waseda/JMMLU` at a fixed commit. CSVs without header,
         columns = question, A, B, C, D, answer. Folder JMMLU/ is CC BY-SA 4.0,
         folder JMMLU_NC_ND/ is CC BY-NC-ND 4.0.

Raw files go to data/raw/ (git-ignored). Nothing is redistributed by this repo.
"""
from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

JMMLU_COMMIT = "762cbf192c9e4588b574d718f95afd64c96fcbf4"
JMMLU_RAW_URL = f"https://raw.githubusercontent.com/nlp-waseda/JMMLU/{JMMLU_COMMIT}"
JMMLU_TREE_URL = f"https://api.github.com/repos/nlp-waseda/JMMLU/git/trees/{JMMLU_COMMIT}?recursive=1"
MMLU_REPO = "cais/mmlu"

# Japan-specific JMMLU subjects (not translations of MMLU). Source: JMMLU README
# (Japanese questions "manually created by Japanese teachers"; copyright notes name
# Japanese History and World History (STEP Corporation) and idioms/civics/geography (VIST)).
JAPAN_SPECIFIC = ["japanese_history", "world_history", "japanese_idiom",
                  "japanese_civics", "japanese_geography"]
LETTERS = ["A", "B", "C", "D"]


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "llmconf-research-script"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def download_jmmlu(force: bool = False) -> Path:
    out = RAW / "jmmlu"
    marker = out / "_complete.json"
    if marker.exists() and not force:
        return out
    tree = json.loads(_get(JMMLU_TREE_URL))["tree"]
    files = [t["path"] for t in tree if t["path"].endswith(".csv") or t["path"].endswith("LICENSE")
             or t["path"].endswith(".md")]
    for p in files:
        dst = out / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or force:
            dst.write_bytes(_get(f"{JMMLU_RAW_URL}/{p}"))
    marker.write_text(json.dumps({"commit": JMMLU_COMMIT, "files": files}, indent=1))
    return out


def download_mmlu(force: bool = False) -> Path:
    """Save all MMLU splits (dev/validation/test) of config 'all' to Parquet, with the HF revision."""
    out = RAW / "mmlu"
    marker = out / "_complete.json"
    if marker.exists() and not force:
        return out
    from datasets import load_dataset
    from huggingface_hub import HfApi

    sha = HfApi().dataset_info(MMLU_REPO).sha
    ds = load_dataset(MMLU_REPO, "all", revision=sha)
    out.mkdir(parents=True, exist_ok=True)
    splits = []
    for split in ("dev", "validation", "test"):
        df = ds[split].to_pandas()
        df.to_parquet(out / f"{split}.parquet", index=False)
        splits.append(split)
    marker.write_text(json.dumps({"repo": MMLU_REPO, "revision": sha, "splits": splits}, indent=1))
    return out


def load_mmlu(split: str = "test") -> pd.DataFrame:
    df = pd.read_parquet(RAW / "mmlu" / f"{split}.parquet")
    ch = pd.DataFrame(df["choices"].tolist(), columns=LETTERS)
    res = pd.DataFrame({
        "subject": df["subject"].values,
        "question": df["question"].values,
        **{L: ch[L].astype(str).values for L in LETTERS},
        "answer": [LETTERS[int(a)] for a in df["answer"]],
    })
    res["src_index"] = res.groupby("subject").cumcount()  # row index within subject, original order
    res["split"] = split
    return res


def load_jmmlu() -> pd.DataFrame:
    base = RAW / "jmmlu"
    frames = []
    for folder, lic in (("JMMLU", "CC BY-SA 4.0"), ("JMMLU_NC_ND", "CC BY-NC-ND 4.0")):
        for f in sorted((base / folder).glob("*.csv")):
            raw = f.read_bytes().decode("utf-8-sig")
            df = pd.read_csv(io.StringIO(raw), header=None, dtype=str, keep_default_na=False)
            if df.shape[1] != 6:
                raise ValueError(f"{f}: expected 6 columns, got {df.shape[1]}")
            df.columns = ["question", *LETTERS, "answer"]
            df["answer"] = df["answer"].str.strip()
            df["subject"] = f.stem
            df["licence"] = lic
            df["src_index"] = range(len(df))
            frames.append(df)
    return pd.concat(frames, ignore_index=True)
