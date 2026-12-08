"""Letter-logit scoring of multiple-choice questions with a causal LM, cached and resumable.

For every (question, cyclic permutation) job the model sees the chat-formatted prompt and we read
the next-token logits of the four letter tokens A/B/C/D (display order), plus the log-sum-exp of
the full next-token distribution (so the probability mass on the four letters can be reported).

Cache: results/<run>/cache/<model_slug>/part-*.csv, one file per flush, never overwritten.
On restart, finished (qid, perm) jobs are skipped.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .prompts import LETTERS, letter_token_ids, render

log = logging.getLogger("llmconf.scoring")

CACHE_COLS = ["qid", "lang", "group", "subject", "fold", "paired", "item_key", "gold", "perm",
              "logit_A", "logit_B", "logit_C", "logit_D", "lse_vocab", "n_tokens"]


def model_slug(name: str) -> str:
    return name.split("/")[-1]


def select_shots(q: pd.DataFrame, n_shots: int, seed: int) -> pd.DataFrame:
    """Few-shot example rows: per parallel subject, n_shots paired items (both language versions);
    per Japan-specific subject, n_shots questions. Drawn with a generator separate from capping."""
    if not n_shots:
        return q.iloc[0:0]
    rng = np.random.default_rng([seed, 1])
    par = q[(q.group == "parallel") & q.paired]
    js = q[q.group == "japan_specific"]
    keys, qids = [], []
    for subj in sorted(par.subject.unique()):
        k = np.array(sorted(par[(par.subject == subj) & (par.lang == "ja")].item_key.unique()))
        keys.extend(rng.choice(k, size=n_shots, replace=False).tolist())
    for subj in sorted(js.subject.unique()):
        k = np.array(sorted(js[js.subject == subj].qid))
        qids.extend(rng.choice(k, size=n_shots, replace=False).tolist())
    out = pd.concat([par[par.item_key.isin(set(keys))], js[js.qid.isin(set(qids))]])
    return out.sort_values(["lang", "subject", "src_index"]).reset_index(drop=True)


def shots_lookup(shots: pd.DataFrame) -> dict[tuple[str, str], list[tuple[str, list[str], int]]]:
    """(lang, subject) -> list of (question, options, gold index)."""
    out: dict = {}
    for r in shots.itertuples(index=False):
        out.setdefault((r.lang, r.subject), []).append(
            (r.question, [r.A, r.B, r.C, r.D], LETTERS.index(r.answer)))
    return out


def select_items(q: pd.DataFrame, cap: int | None, seed: int) -> pd.DataFrame:
    """Paired EN + JA parallel questions and JA Japan-specific questions, capped per subject.

    The same item_keys are selected for EN and JA, so the capped set stays paired.
    """
    rng = np.random.default_rng(seed)
    par = q[(q.group == "parallel") & q.paired]
    js = q[q.group == "japan_specific"]
    keep_keys, keep_js = [], []
    for subj in sorted(par.subject.unique()):
        keys = np.array(sorted(par[(par.subject == subj) & (par.lang == "ja")].item_key.unique()))
        if cap is not None and len(keys) > cap:
            keys = rng.choice(keys, size=cap, replace=False)
        keep_keys.extend(keys.tolist())
    for subj in sorted(js.subject.unique()):
        qids = np.array(sorted(js[js.subject == subj].qid))
        if cap is not None and len(qids) > cap:
            qids = rng.choice(qids, size=cap, replace=False)
        keep_js.extend(qids.tolist())
    out = pd.concat([par[par.item_key.isin(set(keep_keys))], js[js.qid.isin(set(keep_js))]])
    return out.sort_values(["lang", "group", "subject", "src_index"]).reset_index(drop=True)


def load_done(cache_dir: Path) -> set[tuple[str, int]]:
    done = set()
    for f in sorted(cache_dir.glob("part-*.csv")):
        d = pd.read_csv(f, usecols=["qid", "perm"])
        done.update(zip(d.qid, d.perm.astype(int)))
    return done


def read_cache(cache_dir: Path) -> pd.DataFrame:
    files = sorted(cache_dir.glob("part-*.csv"))
    if not files:
        return pd.DataFrame(columns=CACHE_COLS)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df.drop_duplicates(["qid", "perm"], keep="first").reset_index(drop=True)


def _flush(rows: list[dict], cache_dir: Path) -> None:
    if not rows:
        return
    n = len(list(cache_dir.glob("part-*.csv")))
    path = cache_dir / f"part-{n:05d}-{int(time.time() * 1000)}.csv"
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows, columns=CACHE_COLS).to_csv(tmp, index=False)
    os.replace(tmp, path)  # atomic: a partial file is never visible as part-*.csv


def load_model(name: str, device: torch.device, dtype: torch.dtype, revision: str | None = None,
               offload: dict | None = None):
    """offload: {"gpu_mem": "11GiB", "cpu_mem": "12GiB"} keeps the layers that do not fit in GPU
    memory in CPU RAM; accelerate moves them to the GPU for each forward pass (compute stays on GPU)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if offload:
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=dtype, revision=revision, device_map="auto",
            # transformers enables hub kernels by default; with a GPU device map it tries a ROCm rotary
            # kernel that needs triton (not installed). The non-offload path loads on CPU and never
            # uses them, so turning them off keeps all models on the same plain PyTorch layers.
            use_kernels=False,
            max_memory={0: offload["gpu_mem"], "cpu": offload["cpu_mem"]}).eval()
        log.info("device map: %s", {v: sum(1 for x in model.hf_device_map.values() if x == v)
                                    for v in set(model.hf_device_map.values())})
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, revision=revision).to(device).eval()
    return tok, model


@torch.inference_mode()
def forward_letters(model, tok, prompts: list[str], letter_ids: list[int], device) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return (letter logits [B,4] float32, logsumexp over vocab [B], token counts)."""
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    # explicit position ids so left padding does not shift positions
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False, logits_to_keep=1)
    last = out.logits[:, -1, :].float()
    if not torch.isfinite(last).all():
        raise FloatingPointError("non-finite logits (fp16 overflow?): rerun with gpu_dtype: float32")
    letters = last[:, letter_ids].cpu().numpy()
    lse = torch.logsumexp(last, dim=-1).cpu().numpy()
    return letters, lse, attn.sum(-1).tolist()


def score_run(items: pd.DataFrame, model_name: str, templates: dict, perms: list[int], cache_dir: Path,
              device: torch.device, dtype: torch.dtype, token_budget: int, max_batch: int,
              flush_every: int = 256, revision: str | None = None, progress: bool = True,
              template_for_lang: dict | None = None, shots: dict | None = None,
              offload: dict | None = None) -> dict:
    """template_for_lang: optional {lang: template key} override (e.g. {"ja": "en"}).
    shots: optional (lang, subject) -> solved examples, see `shots_lookup`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    done = load_done(cache_dir)
    jobs = [(r, k) for r in items.itertuples(index=False) for k in perms if (r.qid, k) not in done]
    log.info("%s: %d jobs total, %d already cached, %d to run",
             model_name, len(items) * len(perms), len(items) * len(perms) - len(jobs), len(jobs))
    meta = {"model": model_name, "revision": revision, "n_jobs_run": len(jobs)}
    if not jobs:
        return meta
    tok, model = load_model(model_name, device, dtype, revision, offload)
    letter_ids = letter_token_ids(tok)
    meta["letter_token_ids"] = letter_ids

    tmap = template_for_lang or {}
    shots = shots or {}
    prompts = [render(tok, templates[tmap.get(r.lang, r.lang)], r.question, [r.A, r.B, r.C, r.D], k,
                      shots.get((r.lang, r.subject))) for r, k in jobs]
    lengths = [len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]]
    order = np.argsort(lengths)[::-1]  # longest first: memory problems show up immediately

    batches, cur, cur_max = [], [], 0
    for i in order:
        L = lengths[i]
        if cur and (max(cur_max, L) * (len(cur) + 1) > token_budget or len(cur) >= max_batch):
            batches.append(cur); cur, cur_max = [], 0
        cur.append(i); cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)

    from tqdm import tqdm
    rows, t0, n_done = [], time.perf_counter(), 0
    for b in tqdm(batches, disable=not progress, mininterval=10):
        letters, lse, ntok = forward_letters(model, tok, [prompts[i] for i in b], letter_ids, device)
        for j, i in enumerate(b):
            r, k = jobs[i]
            rows.append({"qid": r.qid, "lang": r.lang, "group": r.group, "subject": r.subject,
                         "fold": r.fold, "paired": r.paired, "item_key": r.item_key,
                         "gold": LETTERS.index(r.answer), "perm": k,
                         **{f"logit_{L}": float(letters[j, p]) for p, L in enumerate(LETTERS)},
                         "lse_vocab": float(lse[j]), "n_tokens": int(ntok[j])})
        n_done += len(b)
        if len(rows) >= flush_every:
            _flush(rows, cache_dir); rows = []
    _flush(rows, cache_dir)
    dt = time.perf_counter() - t0
    meta.update({"seconds": round(dt, 1), "sec_per_job": round(dt / max(n_done, 1), 4),
                 "n_batches": len(batches), "mean_tokens": float(np.mean(lengths))})
    log.info("%s: %d jobs in %.1f s (%.4f s/job)", model_name, n_done, dt, dt / max(n_done, 1))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return meta


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
