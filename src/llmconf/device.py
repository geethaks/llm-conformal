"""Device selection with a CPU fallback.

The GPU (ROCm on a shared-memory iGPU) is used only if a small numerical
self-test passes; otherwise everything runs on CPU. The decision is logged.
"""
from __future__ import annotations

import logging

import torch

log = logging.getLogger("llmconf.device")


def gpu_self_test() -> tuple[bool, str]:
    """Run a small matmul + softmax in fp32 and bf16 on GPU and compare to CPU."""
    if not torch.cuda.is_available():
        return False, "torch.cuda.is_available() is False"
    try:
        g = torch.Generator().manual_seed(0)
        a = torch.randn(256, 256, generator=g)
        b = torch.randn(256, 256, generator=g)
        ref = torch.softmax(a @ b, dim=-1)
        for dt in (torch.float32, torch.bfloat16):
            out = torch.softmax((a.to("cuda", dt) @ b.to("cuda", dt)).float(), dim=-1).cpu()
            if not torch.isfinite(out).all():
                return False, f"non-finite output in {dt}"
            tol = 1e-3 if dt == torch.float32 else 0.15
            err = (out - ref).abs().max().item()
            if err > tol:
                return False, f"{dt} max abs error {err:.3g} > {tol}"
        torch.cuda.synchronize()
        return True, "ok"
    except Exception as e:  # noqa: BLE001 - any driver failure means fall back
        return False, f"{type(e).__name__}: {e}"


def select_device(prefer: str = "auto") -> torch.device:
    """prefer in {"auto", "cuda", "cpu"}. "auto" uses the GPU only if the self-test passes."""
    if prefer == "cpu":
        log.info("DEVICE: cpu (forced by config)")
        return torch.device("cpu")
    ok, why = gpu_self_test()
    if ok:
        log.info("DEVICE: cuda (%s) - GPU self-test passed", torch.cuda.get_device_name(0))
        return torch.device("cuda")
    if prefer == "cuda":
        raise RuntimeError(f"GPU requested but self-test failed: {why}")
    log.warning("DEVICE: cpu (fallback) - GPU self-test failed: %s", why)
    return torch.device("cpu")


def default_dtype(device: torch.device, gpu_dtype: str | None = None) -> torch.dtype:
    """GPU: bf16 unless `gpu_dtype` is given (scoring uses float16: on real prompts its max
    probability error vs fp32 was 0.011 against 0.058 for bf16, at the same speed);
    CPU: fp32 (half-precision matmuls on CPU are often slower and less accurate)."""
    if device.type != "cuda":
        return torch.float32
    return getattr(torch, gpu_dtype) if gpu_dtype else torch.bfloat16
