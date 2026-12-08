"""Prompt construction and option permutations.

Cyclic permutation k (k = 0..3): the option shown at display position p is the original option
(p + k) mod 4. So for k = 1 the original option B is shown as "A". Display-letter probabilities
are mapped back to original options with `to_original`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

LETTERS = ["A", "B", "C", "D"]
ROOT = Path(__file__).resolve().parents[2]


def load_templates(path: Path | None = None) -> dict[str, str]:
    return yaml.safe_load((path or ROOT / "configs" / "prompts.yaml").read_text(encoding="utf-8"))


def permuted_options(options: list[str], k: int) -> list[str]:
    """Options in display order for cyclic permutation k."""
    return [options[(p + k) % 4] for p in range(4)]


def display_gold(gold_idx: int, k: int) -> int:
    """Display position of the original gold option under permutation k."""
    return (gold_idx - k) % 4


def to_original(display_vals: np.ndarray, k: int) -> np.ndarray:
    """Map values indexed by display position (..., 4) to original option order."""
    out = np.empty_like(display_vals)
    for p in range(4):
        out[..., (p + k) % 4] = display_vals[..., p]
    return out


def user_message(template: str, question: str, options: list[str], k: int) -> str:
    o = permuted_options(options, k)
    return template.format(question=question.strip(), A=o[0], B=o[1], C=o[2], D=o[3])


def render(tokenizer, template: str, question: str, options: list[str], k: int,
           shots: list[tuple[str, list[str], int]] | None = None) -> str:
    """Chat-formatted prompt. `shots` are solved examples (question, options, gold index), given as
    previous turns (user question, assistant letter), permuted with the same k as the question."""
    msgs = []
    for sq, so, sg in shots or []:
        msgs.append({"role": "user", "content": user_message(template, sq, so, k)})
        msgs.append({"role": "assistant", "content": LETTERS[display_gold(sg, k)]})
    msgs.append({"role": "user", "content": user_message(template, question, options, k)})
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def letter_token_ids(tokenizer) -> list[int]:
    ids = []
    for L in LETTERS:
        enc = tokenizer.encode(L, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"letter {L!r} is not a single token: {enc}")
        ids.append(enc[0])
    return ids
