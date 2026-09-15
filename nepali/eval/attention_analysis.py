"""Attention analysis for Model L (Nepali): per-layer/per-head heatmaps on real
example sentences, attention entropy, and mean attention distance -- computed
from the same CausalSelfAttention.attention_weights() the model already
exposes for exactly this purpose (kept separate from the training forward
pass so training never pays the cost of retaining full attention tensors).

Usage:
    python nepali/eval/attention_analysis.py \
        --checkpoint nepali/train/checkpoints/checkpoint_27999.pt \
        --config nepali/configs/model_l.json \
        --tokenizer nepali/tokenizer/nepali_bpe.model \
        --text-path nepali/data/processed/combined/test.txt \
        --bin-path nepali/data/processed/bin/test.bin \
        --out-dir report/phase2/nepali/attention
"""

import argparse
import json
import os
import sys
import urllib.request

import matplotlib
matplotlib.use("Agg")  # headless -- no display available on Kaggle/servers
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import sentencepiece as spm
import torch

# Google's own fonts repo -- a stable, direct source for a real Devanagari
# font, used as a fallback when nothing suitable is already installed. The
# bracketed filename is this family's actual (variable-font) name upstream.
_NOTO_DEVANAGARI_URL = (
    "https://github.com/google/fonts/raw/main/ofl/notosansdevanagari/"
    "NotoSansDevanagari%5Bwdth%2Cwght%5D.ttf"
)


def _find_devanagari_font() -> str | None:
    """Search installed fonts for Devanagari coverage so tick labels (real
    Nepali subword pieces) actually render instead of showing as tofu boxes --
    matplotlib's default (DejaVu Sans) has no Devanagari glyphs at all.

    Not guaranteed to find one already installed on a fresh Linux/Kaggle
    image (unlike this being developed on macOS, which ships several) -- an
    OS package install is a reasonable-sounding fix but its exact package
    name varies across base images (already hit "Unable to locate package
    fonts-noto-devanagari" once), so instead this downloads Noto Sans
    Devanagari directly and registers it with matplotlib, which works
    identically regardless of the underlying OS/package manager. Falls back
    to None (and callers fall back to numeric tick labels) only if the
    download itself fails, e.g. no internet access.
    """
    candidates = [f for f in fm.fontManager.ttflist if "devanagari" in f.name.lower()]
    if candidates:
        return candidates[0].name

    cache_path = os.path.join(os.path.expanduser("~"), ".cache", "NotoSansDevanagari.ttf")
    try:
        if not os.path.exists(cache_path):
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            urllib.request.urlretrieve(_NOTO_DEVANAGARI_URL, cache_path)
        fm.fontManager.addfont(cache_path)
        return fm.FontProperties(fname=cache_path).get_name()
    except Exception as e:  # noqa: BLE001 -- a download/network failure should degrade, not crash
        print(f"WARNING: could not download a Devanagari font ({type(e).__name__}: {e})")
        return None


DEVANAGARI_FONT = _find_devanagari_font()
if DEVANAGARI_FONT is None:
    print(
        "WARNING: no Devanagari-capable font available -- heatmap tick labels will "
        "fall back to numeric token indices instead of readable subword pieces."
    )
else:
    # Set as a global fallback chain (font.family accepts a list, tried in
    # order) rather than passing fontname= per Text object -- that per-call
    # approach silently didn't take effect in testing, this does.
    plt.rcParams["font.family"] = [DEVANAGARI_FONT, "DejaVu Sans"]

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from transformer import GPTConfig, GPTLanguageModel  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
from checkpoint import load_checkpoint  # noqa: E402

DTYPE = np.uint16


@torch.no_grad()
def get_all_layer_attention(model: GPTLanguageModel, idx: torch.Tensor) -> list:
    """Run idx (B, T) through the model, capturing every layer's attention
    weights along the way. Returns a list of length n_layer, each entry
    (B, n_head, T, T).

    Manually replicates GPTLanguageModel.forward's embedding + block loop
    rather than adding hooks to the model itself, so the model's forward pass
    (used by training and by generation) stays exactly as simple as it needs
    to be -- this is eval-only code, allowed to be slower and more invasive.
    """
    B, T = idx.shape
    x = model.token_emb(idx)
    if model.pos_emb is not None:
        positions = torch.arange(T, device=idx.device)
        x = x + model.pos_emb(positions)
    x = model.emb_dropout(x)

    layer_attn = []
    for block in model.blocks:
        normed = block.ln1(x)
        layer_attn.append(block.attn.attention_weights(normed))
        x = block(x)
    return layer_attn


def compute_attention_entropy(attn_weights: torch.Tensor) -> torch.Tensor:
    """attn_weights: (B, n_head, T, T). Returns per-head mean entropy (n_head,),
    in nats, averaged over batch and query position.

    torch.special.entr(p) = -p*log(p), defined as exactly 0 at p=0 (rather
    than the nan that a naive -p*log(p) produces for masked-out future
    positions, which are exactly 0.0 after softmax over -inf) -- so summing it
    over the key dimension gives each query position's entropy directly,
    causal mask included for free.
    """
    entropy_per_query = torch.special.entr(attn_weights).sum(dim=-1)  # (B, n_head, T)
    return entropy_per_query.mean(dim=(0, 2))  # (n_head,)


def compute_mean_attention_distance(attn_weights: torch.Tensor) -> torch.Tensor:
    """attn_weights: (B, n_head, T, T). Returns per-head mean attention
    distance (n_head,): how many positions back, on average (attention-weight
    weighted), each query looks -- low values indicate local/positional
    heads, high values indicate long-range/content-based heads.
    """
    _, _, T, _ = attn_weights.shape
    positions = torch.arange(T, device=attn_weights.device, dtype=torch.float32)
    # [q, k] = |q - k|; causally, k <= q always, so this is just q - k, but
    # abs() keeps it correct even where attn_weights is ~0 for k > q anyway.
    distance_matrix = (positions.unsqueeze(1) - positions.unsqueeze(0)).abs()  # (T, T)
    weighted = (attn_weights * distance_matrix).sum(dim=-1)  # (B, n_head, T)
    return weighted.mean(dim=(0, 2))  # (n_head,)


def plot_attention_heatmap(attn_2d: np.ndarray, title: str, out_path: str, tick_labels: list = None) -> None:
    """attn_2d: (T, T) attention-weight matrix for one head/layer/example.
    Saves a labeled heatmap PNG -- title, axis labels, and a colorbar (serving
    the role a legend would for a continuous-value grid)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(attn_2d, cmap="viridis", aspect="auto", vmin=0, vmax=attn_2d.max())
    ax.set_xlabel("Key position")
    ax.set_ylabel("Query position")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Attention weight")
    if tick_labels is not None and len(tick_labels) <= 40:  # too many labels becomes unreadable
        # Fall back to plain position indices if no Devanagari font is
        # available, rather than emitting labels matplotlib can't render.
        labels = tick_labels if DEVANAGARI_FONT else [str(i) for i in range(len(tick_labels))]
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=6, rotation=90)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=6)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def pick_example_sentences(text_path: str, n: int = 3, min_chars: int = 40, max_chars: int = 200) -> list:
    """Grab a few real, reasonably-sized lines from the held-out text to use
    as the heatmap example sentences (spec requires real sentences in the
    model's language, not synthetic tokens)."""
    examples = []
    with open(text_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if min_chars <= len(line) <= max_chars:
                examples.append(line)
            if len(examples) >= n:
                break
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--text-path", required=True, help="held-out text to pick example sentences from")
    parser.add_argument("--bin-path", required=True, help="held-out .bin, for entropy/distance stats over more data")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n-examples", type=int, default=3)
    parser.add_argument("--n-stat-windows", type=int, default=100, help="windows sampled for entropy/distance stats")
    args = parser.parse_args()

    config = GPTConfig.from_json(args.config)
    model = GPTLanguageModel(config).to(args.device)
    load_checkpoint(args.checkpoint, model, map_location=args.device)
    model.eval()
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    print(f"loaded {args.checkpoint}")

    # --- heatmaps on real example sentences: early layer + late layer, all heads ---
    examples = pick_example_sentences(args.text_path, n=args.n_examples)
    early_layer, late_layer = 0, config.n_layer - 1
    for ex_i, sentence in enumerate(examples):
        ids = sp.encode(sentence, out_type=int)[: config.context_length]
        pieces = [sp.id_to_piece(i) for i in ids]
        idx = torch.tensor([ids], dtype=torch.long, device=args.device)

        layer_attn = get_all_layer_attention(model, idx)
        for layer_idx, layer_name in ((early_layer, "early"), (late_layer, "late")):
            attn = layer_attn[layer_idx][0]  # (n_head, T, T), batch dim dropped
            for head_idx in range(config.n_head):
                out_path = os.path.join(
                    args.out_dir, f"heatmap_ex{ex_i}_{layer_name}layer{layer_idx}_head{head_idx}.png"
                )
                plot_attention_heatmap(
                    attn[head_idx].cpu().numpy(),
                    title=f"Nepali -- layer {layer_idx} ({layer_name}), head {head_idx}\n\"{sentence[:60]}\"",
                    out_path=out_path,
                    tick_labels=pieces,
                )
        print(f"example {ex_i}: \"{sentence}\" -> heatmaps written")

    # --- entropy + mean attention distance, averaged over many held-out windows ---
    data = np.memmap(args.bin_path, dtype=DTYPE, mode="r")
    rng = np.random.default_rng(0)
    max_start = len(data) - config.context_length - 1
    starts = rng.integers(0, max_start, size=args.n_stat_windows)
    batch = torch.tensor(
        np.stack([data[s : s + config.context_length] for s in starts]).astype(np.int64),
        device=args.device,
    )

    layer_attn = get_all_layer_attention(model, batch)
    summary = []
    for layer_idx, attn in enumerate(layer_attn):
        entropy = compute_attention_entropy(attn).cpu().tolist()
        distance = compute_mean_attention_distance(attn).cpu().tolist()
        for head_idx in range(config.n_head):
            summary.append(
                {
                    "layer": layer_idx,
                    "head": head_idx,
                    "entropy_nats": entropy[head_idx],
                    "mean_attention_distance": distance[head_idx],
                }
            )

    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, "entropy_distance_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {summary_path}")

    print("\nper-layer average entropy / mean attention distance:")
    for layer_idx in range(config.n_layer):
        rows = [r for r in summary if r["layer"] == layer_idx]
        avg_entropy = sum(r["entropy_nats"] for r in rows) / len(rows)
        avg_distance = sum(r["mean_attention_distance"] for r in rows) / len(rows)
        print(f"  layer {layer_idx}: entropy {avg_entropy:.3f} nats, distance {avg_distance:.2f} positions")


if __name__ == "__main__":
    main()
