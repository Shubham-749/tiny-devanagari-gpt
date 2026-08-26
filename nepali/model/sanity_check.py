"""Sanity checks for the Model L (Nepali) transformer: parameter count against
the ~25M target, forward-pass shapes, and an empirical proof that the causal
mask actually blocks future positions (required by the Phase 2 spec).

Run: python nepali/model/sanity_check.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from transformer import GPTConfig, GPTLanguageModel  # noqa: E402

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "model_l.json")


def check_param_count(model: GPTLanguageModel) -> None:
    n_params = model.num_parameters()
    print(f"Trainable parameters (tied embedding counted once): {n_params:,}")
    print(f"  target: ~25,000,000  (ratio to target: {n_params / 25_000_000:.2f}x)")


def check_forward_shapes(model: GPTLanguageModel, config: GPTConfig) -> None:
    B, T = 4, 64
    idx = torch.randint(0, config.vocab_size, (B, T))
    targets = torch.randint(0, config.vocab_size, (B, T))

    logits, loss = model(idx, targets)
    assert logits.shape == (B, T, config.vocab_size), logits.shape
    assert loss.dim() == 0, "loss must be a scalar"
    print(f"Forward pass OK: idx {tuple(idx.shape)} -> logits {tuple(logits.shape)}, loss {loss.item():.4f}")


def check_causal_mask(model: GPTLanguageModel, config: GPTConfig) -> None:
    """Empirical proof that position t's logits do not depend on tokens at
    positions > t: take two sequences identical everywhere except the last
    token, and confirm all logits *except* the final position are unchanged.
    """
    model.eval()
    T = 32
    idx_a = torch.randint(0, config.vocab_size, (1, T))
    idx_b = idx_a.clone()
    idx_b[0, -1] = (idx_b[0, -1] + 1) % config.vocab_size  # perturb only the last token

    with torch.no_grad():
        logits_a, _ = model(idx_a)
        logits_b, _ = model(idx_b)

    unchanged = torch.allclose(logits_a[:, :-1, :], logits_b[:, :-1, :], atol=1e-6)
    changed_last = not torch.allclose(logits_a[:, -1, :], logits_b[:, -1, :], atol=1e-6)

    print(f"Causal mask check: logits at positions < T-1 unchanged by editing token T-1? {unchanged}")
    print(f"Causal mask check: logits at position T-1 itself changed (sanity that the edit had *some* effect)? {changed_last}")
    assert unchanged, "causal mask is leaking future information into earlier positions"


if __name__ == "__main__":
    config = GPTConfig.from_json(CONFIG_PATH)
    print(f"Config: {config}\n")

    model = GPTLanguageModel(config)
    check_param_count(model)
    print()
    check_forward_shapes(model, config)
    print()
    check_causal_mask(model, config)
    print("\nAll sanity checks passed.")
