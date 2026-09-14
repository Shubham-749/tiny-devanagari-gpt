"""Decoder-only (GPT-style) Transformer language model for Model L (Nepali).

Built entirely from primitive PyTorch layers (nn.Linear, nn.Embedding,
nn.LayerNorm, nn.Dropout) -- no nn.Transformer*, no HuggingFace model classes,
no pre-built attention block. Architecture is generic (identical to
hindi/model/transformer.py); independence between Model H and Model L comes
from separate configs, separate tokenizers/vocabularies, and separate trained
weights, never from shared code, data, or parameters.
"""

import json
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    context_length: int = 256
    d_model: int = 512
    n_layer: int = 6
    n_head: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    tie_weights: bool = True
    use_pos_emb: bool = True  # False for the no-positional-embeddings bonus ablation

    @classmethod
    def from_json(cls, path: str) -> "GPTConfig":
        with open(path) as f:
            raw = json.load(f)
        known = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**known)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention, implemented from first principles.

    Input:  x of shape (B, T, d_model)
    Output: shape (B, T, d_model)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.d_model % config.n_head == 0, "d_model must be divisible by n_head"
        self.n_head = config.n_head
        self.d_model = config.d_model
        self.d_k = config.d_model // config.n_head

        # Combined Q/K/V projection (one matmul instead of three).
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask: True marks "future" positions (strictly above the
        # diagonal) that must never be attended to. A buffer, not a parameter,
        # so it moves with .to(device) but is never trained or checkpointed as
        # a learnable weight.
        mask = torch.triu(torch.ones(config.context_length, config.context_length), diagonal=1).bool()
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape

        qkv = self.qkv_proj(x)                          # (B, T, 3*d_model)
        q, k, v = qkv.split(self.d_model, dim=-1)        # each (B, T, d_model)

        # (B, T, d_model) -> (B, T, n_head, d_k) -> (B, n_head, T, d_k)
        q = q.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_k).transpose(1, 2)

        # Scaled dot-product attention scores: (B, n_head, T, T).
        # Without the 1/sqrt(d_k) scale, dot products grow with d_k (variance
        # scales linearly with dimension for roughly unit-variance q, k), which
        # pushes softmax into a near one-hot regime with vanishing gradients;
        # dividing by sqrt(d_k) keeps scores at roughly unit variance regardless
        # of head size.
        att_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Additive causal mask: future positions get -inf so softmax assigns
        # them ~0 probability. Slice to the actual sequence length T (<=
        # context_length).
        att_scores = att_scores.masked_fill(self.causal_mask[:T, :T], float("-inf"))

        att_weights = F.softmax(att_scores, dim=-1)
        att_weights = self.attn_dropout(att_weights)

        out = att_weights @ v                                     # (B, n_head, T, d_k)
        out = out.transpose(1, 2).contiguous().view(B, T, D)       # concat heads -> (B, T, d_model)

        out = self.out_proj(out)
        out = self.resid_dropout(out)
        return out

    @torch.no_grad()
    def attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Recompute and return the (B, n_head, T, T) attention-weight tensor,
        for the eval/ heatmap, entropy, and mean-attention-distance analysis.
        Kept separate from forward() so the training path never has to retain
        the full attention tensor (it's used only via the fused matmul there).
        """
        B, T, D = x.shape
        qkv = self.qkv_proj(x)
        q, k, _ = qkv.split(self.d_model, dim=-1)
        q = q.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        att_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        att_scores = att_scores.masked_fill(self.causal_mask[:T, :T], float("-inf"))
        return F.softmax(att_scores, dim=-1)


class FeedForward(nn.Module):
    """Position-wise feed-forward network: Linear -> GELU -> Linear.

    d_ff (inner dimension) is wider than d_model so each position gets a
    higher-capacity nonlinear transformation before being projected back down
    to the residual stream's width.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """One decoder block: pre-norm causal self-attention + pre-norm
    feed-forward, each wrapped in a residual connection.

    Pre-norm (LayerNorm applied before each sublayer, not after) is used
    because the residual path then carries un-normalized sums straight
    through every block, so gradients reach early layers without being
    repeatedly rescaled -- this is why pre-norm trains more stably than
    post-norm as the number of stacked blocks grows.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    """Decoder-only (GPT-style) Transformer language model.

    Forward pass: token + learned positional embeddings -> N transformer
    blocks -> final LayerNorm -> linear head producing next-token logits.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        # Learned absolute positional embeddings: one row per sequence
        # position, added to the token embedding. Chosen over sinusoidal/RoPE
        # for simplicity at this model scale and because it's the most direct
        # way to satisfy "inject position explicitly" while staying easy to
        # explain end-to-end. The tradeoff: the model has no representation for
        # any position beyond context_length, so context_length is a hard
        # ceiling on usable sequence length at inference, not just a
        # training-time batching convenience (sinusoidal/RoPE would extrapolate
        # further, at the cost of more complexity here).
        #
        # config.use_pos_emb=False (the bonus ablation) skips this table
        # entirely -- a true ablation with fewer parameters, not a zeroed-out
        # one -- so the causal mask is the model's only remaining source of
        # positional information.
        self.pos_emb = nn.Embedding(config.context_length, config.d_model) if config.use_pos_emb else None
        self.emb_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            # Reuse the token embedding matrix as the output projection instead
            # of learning a second (d_model x vocab_size) matrix: saves
            # vocab_size * d_model parameters (~5.1M here, over a fifth of the
            # model) and is standard practice, since both matrices relate token
            # identity to the same d_model-dimensional space.
            self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        """Trainable parameter count, counting the tied embedding/head matrix
        only once."""
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if self.config.tie_weights:
            n -= self.lm_head.weight.numel()
        return n

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None, ignore_index: int = -100):
        """
        idx:     (B, T) input token ids, T <= config.context_length
        targets: optional (B, T) token ids, each targets[:, t] being the token
                 that should follow idx[:, t] (i.e. targets is idx shifted left
                 by one position -- that shift is done by the caller's
                 dataloader, not here)
        ignore_index: target positions equal to this value contribute no loss.
                 Pretraining never sets this (every position is a real next-token
                 target); finetuning on prompt+answer pairs uses it to mask out
                 the prompt span so only answer tokens are learned from.

        Returns: (logits, loss)
          logits: (B, T, vocab_size)
          loss:   scalar cross-entropy over non-ignored positions, or None if
                  targets is None
        """
        B, T = idx.shape
        assert T <= self.config.context_length, (
            f"sequence length {T} exceeds context_length {self.config.context_length}"
        )

        x = self.token_emb(idx)  # (B, T, d_model)
        if self.pos_emb is not None:
            positions = torch.arange(T, device=idx.device)
            x = x + self.pos_emb(positions)
        x = self.emb_dropout(x)

        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)

        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=ignore_index
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = None,
        do_sample: bool = True,
    ) -> torch.Tensor:
        """Autoregressive generation, one token at a time.

        idx: (B, T) prompt token ids
        do_sample=False gives greedy decoding (temperature is then ignored);
        do_sample=True samples from the temperature-scaled, optionally
        top-k-filtered distribution -- used for the temperature 0.5/1.0/1.5
        sweep in eval/.
        Returns: (B, T + max_new_tokens)
        """
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.context_length :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]  # (B, vocab_size) -- only need the last position

            if not do_sample:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / max(temperature, 1e-8)
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_token], dim=1)
        self.train(was_training)
        return idx
