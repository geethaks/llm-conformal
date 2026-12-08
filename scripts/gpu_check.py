"""Phase 0 environment check and forward-pass benchmark.

Reports torch version, GPU usability, device name, free RAM; then times one
forward pass of Qwen2.5-1.5B-Instruct on a 300-token prompt on GPU and CPU at
batch sizes 1 and 8. Writes results/gpu_check/gpu_check.json.

Usage:  python scripts/gpu_check.py [--model Qwen/Qwen2.5-1.5B-Instruct] [--reps 3] [--skip-cpu]
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import platform
import sys
import time
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llmconf.device import default_dtype, gpu_self_test, select_device  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("gpu_check")


def make_prompt_ids(tok, n_tokens: int) -> torch.Tensor:
    text = ("The following is a multiple choice question about world history. "
            "Read the passage carefully and choose the best answer. ") * 40
    ids = tok(text, add_special_tokens=False)["input_ids"]
    assert len(ids) >= n_tokens
    return torch.tensor(ids[:n_tokens])


def bench(model, ids: torch.Tensor, device: torch.device, batch: int, reps: int) -> dict:
    x = ids.unsqueeze(0).repeat(batch, 1).to(device)
    attn = torch.ones_like(x)

    def run():
        with torch.inference_mode():
            out = model(input_ids=x, attention_mask=attn, use_cache=False, logits_to_keep=1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return out.logits

    t0 = time.perf_counter()
    logits = run()  # warm-up (includes kernel compilation / first-touch)
    warm = time.perf_counter() - t0
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    med = sorted(times)[len(times) // 2]
    return {
        "batch": batch,
        "warmup_s": round(warm, 3),
        "times_s": [round(t, 4) for t in times],
        "median_s": round(med, 4),
        "per_sequence_s": round(med / batch, 4),
        "finite": bool(torch.isfinite(logits).all().item()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--skip-cpu", action="store_true")
    ap.add_argument("--gpu-dtype", choices=["bfloat16", "float16", "float32"], default=None,
                    help="override GPU dtype (default bf16)")
    ap.add_argument("--out", default=str(ROOT / "results" / "gpu_check" / "gpu_check.json"))
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers

    vm = psutil.virtual_memory()
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_hip": getattr(torch.version, "hip", None),
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "ram_total_gb": round(vm.total / 2**30, 2),
        "ram_free_gb": round(vm.available / 2**30, 2),
        "cpu_threads": torch.get_num_threads(),
        "model": args.model,
        "prompt_tokens": args.tokens,
    }
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        report["gpu_mem_free_gb"] = round(free / 2**30, 2)
        report["gpu_mem_total_gb"] = round(total / 2**30, 2)
    ok, why = gpu_self_test()
    report["gpu_self_test"] = {"ok": ok, "detail": why}
    report["auto_device"] = str(select_device("auto"))
    for k, v in report.items():
        log.info("%-18s %s", k, v)

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = make_prompt_ids(tok, args.tokens)

    devices = []
    if ok:
        devices.append(torch.device("cuda"))
    if not args.skip_cpu:
        devices.append(torch.device("cpu"))

    report["bench"] = {}
    for dev in devices:
        dt = default_dtype(dev)
        if dev.type == "cuda" and args.gpu_dtype:
            dt = getattr(torch, args.gpu_dtype)
        log.info("Loading %s on %s (%s)", args.model, dev, dt)
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev).eval()
        load_s = time.perf_counter() - t0
        res = {"dtype": str(dt), "load_s": round(load_s, 2), "runs": []}
        for b in args.batches:
            try:
                r = bench(model, ids, dev, b, args.reps)
            except Exception as e:  # noqa: BLE001
                r = {"batch": b, "error": f"{type(e).__name__}: {e}"}
            log.info("%s batch=%d -> %s", dev, b, r)
            res["runs"].append(r)
        report["bench"][dev.type] = res
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()
