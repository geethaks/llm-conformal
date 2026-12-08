"""Phase 2: score questions with each model (cached, resumable).

Usage:
  python scripts/score.py --config configs/score_dev.yaml
  python scripts/score.py --config configs/score_dev.yaml --run smoke --subjects anatomy marketing --cap 20
Re-running the same command resumes: finished (question, permutation) jobs are skipped.
"""
from __future__ import annotations

import argparse
import logging
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llmconf.device import default_dtype, select_device  # noqa: E402
from llmconf.prompts import load_templates, render  # noqa: E402
from llmconf.scoring import (model_slug, score_run, select_items, select_shots, shots_lookup,  # noqa: E402
                             write_json)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("score")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", help="override run name")
    ap.add_argument("--cap", type=int, help="override cap_per_subject")
    ap.add_argument("--subjects", nargs="+", help="override subject list")
    ap.add_argument("--models", nargs="+", help="override model list")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.run:
        cfg["run"] = args.run
    if args.cap is not None:
        cfg["cap_per_subject"] = args.cap
    if args.subjects:
        cfg["subjects"] = args.subjects
    if args.models:
        cfg["models"] = [{"name": m} for m in args.models]

    run_dir = ROOT / "results" / cfg["run"]
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "config.yaml"
    if cfg_path.exists():
        old = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        keys = ["cap_per_subject", "permutations", "seed", "subjects", "templates", "gpu_dtype", "device",
                "template_for_lang", "n_shots", "langs"]
        diff = {k: (old.get(k), cfg.get(k)) for k in keys if old.get(k) != cfg.get(k)}
        if diff:
            raise SystemExit(f"Config differs from the cached run in {run_dir}: {diff}. Use a new --run name.")
    templates = load_templates(ROOT / cfg["templates"])
    cfg["templates_text"] = templates
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    q = pd.read_parquet(ROOT / cfg["questions"])
    if cfg.get("subjects"):
        q = q[q.subject.isin(cfg["subjects"])]
    shots = select_shots(q, cfg.get("n_shots") or 0, cfg["seed"])
    if len(shots):
        shots[["qid", "lang", "group", "subject", "item_key"]].to_csv(run_dir / "shots.csv", index=False)
        q = q[~q.qid.isin(set(shots.qid)) & ~(q.paired & q.item_key.isin(set(shots.item_key.dropna())))]
    items = select_items(q, cfg["cap_per_subject"], cfg["seed"])
    if cfg.get("langs"):
        items = items[items.lang.isin(cfg["langs"])].reset_index(drop=True)
    items[["qid", "lang", "group", "subject", "fold", "paired", "item_key", "answer"]].to_csv(
        run_dir / "items.csv", index=False)
    log.info("Items: %s", items.groupby(["lang", "group"]).size().to_dict())

    device = select_device(cfg.get("device", "auto"))
    dtype = default_dtype(device, cfg.get("gpu_dtype"))
    from huggingface_hub import HfApi
    import torch
    import transformers

    for m in cfg["models"]:
        name = m["name"]
        rev = m.get("revision") or HfApi().model_info(name).sha
        slug = model_slug(name)
        cache_dir = run_dir / "cache" / slug
        t0 = time.time()
        meta = score_run(items, name, templates, cfg["permutations"], cache_dir, device, dtype,
                         cfg["token_budget"], cfg["max_batch"], cfg["flush_every"], revision=rev,
                         template_for_lang=cfg.get("template_for_lang"), shots=shots_lookup(shots),
                         offload=m.get("offload"))
        meta.update({"device": str(device), "dtype": str(dtype), "torch": torch.__version__,
                     "transformers": transformers.__version__, "python": platform.python_version(),
                     "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s": round(time.time() - t0, 1)})
        write_json(run_dir / f"run_meta_{slug}_{time.strftime('%Y%m%d-%H%M%S')}.json", meta)
        # One rendered example with a dummy question per language (no dataset text)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name, revision=rev)
        tmap = cfg.get("template_for_lang") or {}
        dummy = ["<option 1>", "<option 2>", "<option 3>", "<option 4>"]
        ex_shots = [("<example question>", dummy, 2)] if cfg.get("n_shots") else None
        ex = {lang: render(tok, templates[tmap.get(lang, lang)], "<question>", dummy, 0, ex_shots)
              for lang in (cfg.get("langs") or ["en", "ja"])}
        (run_dir / f"prompt_example_{slug}.txt").write_text(
            "\n\n=====\n\n".join(f"[{k}]\n{v}" for k, v in ex.items()), encoding="utf-8")


if __name__ == "__main__":
    main()
