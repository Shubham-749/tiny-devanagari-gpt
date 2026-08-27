"""Pretraining loop for Model L (Nepali): AdamW + warmup/cosine LR schedule,
periodic validation, and mandatory checkpoint-resume (weights + optimizer +
scheduler + step + config), so a Kaggle/Colab session dying mid-run costs at
most one checkpoint interval of progress.

Usage (after prepare_data.py has produced train.bin/val.bin):
    python nepali/train/train.py \
        --data-dir nepali/data/processed/bin \
        --config nepali/configs/model_l.json \
        --ckpt-dir nepali/train/checkpoints \
        --max-steps 50000

Re-running the same command resumes automatically from the latest checkpoint
in --ckpt-dir, if one exists.
"""

import argparse
import csv
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from transformer import GPTConfig, GPTLanguageModel  # noqa: E402

from checkpoint import find_latest_checkpoint, load_checkpoint, push_to_drive, save_checkpoint
from dataset import TokenWindowDataset


def lr_lambda_fn(warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.1):
    """Linear warmup for warmup_steps, then cosine decay to min_lr_ratio * base
    LR by max_steps (held at min_lr_ratio after that, in case actual training
    runs longer than planned)."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        if step >= max_steps:
            return min_lr_ratio
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine

    return lr_lambda


class CsvLogger:
    """Appends (step, split, loss, lr, wall_time) rows so eval/ can plot loss
    curves for the report without needing an external dashboard."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        is_new = not os.path.exists(path)
        self.f = open(path, "a", newline="")
        self.writer = csv.writer(self.f)
        if is_new:
            self.writer.writerow(["step", "split", "loss", "lr", "wall_time"])

    def log(self, step: int, split: str, loss: float, lr: float) -> None:
        self.writer.writerow([step, split, loss, lr, time.time()])
        self.f.flush()

    def close(self) -> None:
        self.f.close()


@torch.no_grad()
def estimate_val_loss(model: GPTLanguageModel, val_ds: TokenWindowDataset, batch_size: int, eval_iters: int, device: str) -> float:
    model.eval()
    losses = torch.zeros(eval_iters)
    for i in range(eval_iters):
        x, y = val_ds.get_batch(batch_size, device=device)
        _, loss = model(x, y)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="dir with train.bin/val.bin from prepare_data.py")
    parser.add_argument("--config", required=True, help="path to model_l.json")
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--log-path", default=None, help="default: <ckpt-dir>/../logs/train_log.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=50_000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=1_000)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--ckpt-interval", type=int, default=1_000)
    parser.add_argument(
        "--keep-checkpoints", type=int, default=3,
        help="how many most-recent checkpoints to keep on disk (0 = keep all)",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--push-to-drive", action="store_true")
    parser.add_argument("--drive-folder-id", default=None)
    args = parser.parse_args()

    log_path = args.log_path or os.path.join(args.ckpt_dir, "..", "logs", "train_log.csv")
    logger = CsvLogger(log_path)

    config = GPTConfig.from_json(args.config)
    config_dict = config.__dict__.copy()

    model = GPTLanguageModel(config).to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda_fn(args.warmup_steps, args.max_steps)
    )

    start_step = 0
    latest_ckpt = find_latest_checkpoint(args.ckpt_dir)
    if latest_ckpt is not None:
        payload = load_checkpoint(latest_ckpt, model, optimizer, scheduler, map_location=args.device)
        start_step = payload["step"] + 1
        print(f"Resumed from {latest_ckpt} at step {payload['step']} -> continuing from step {start_step}")
    else:
        print("No checkpoint found -- starting from scratch")

    train_ds = TokenWindowDataset(os.path.join(args.data_dir, "train.bin"), config.context_length)
    val_ds = TokenWindowDataset(os.path.join(args.data_dir, "val.bin"), config.context_length)

    model.train()
    for step in range(start_step, args.max_steps):
        x, y = train_ds.get_batch(args.batch_size, device=args.device)
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()

        current_lr = scheduler.get_last_lr()[0]
        logger.log(step, "train", loss.item(), current_lr)

        if step % args.eval_interval == 0 or step == args.max_steps - 1:
            val_loss = estimate_val_loss(model, val_ds, args.batch_size, args.eval_iters, args.device)
            logger.log(step, "val", val_loss, current_lr)
            print(f"step {step:>7}/{args.max_steps} | train loss {loss.item():.4f} | val loss {val_loss:.4f} | lr {current_lr:.2e}")

        if step % args.ckpt_interval == 0 and step > start_step:
            ckpt_path = save_checkpoint(args.ckpt_dir, step, model, optimizer, scheduler, config_dict, keep_last_n=args.keep_checkpoints)
            print(f"saved checkpoint: {ckpt_path}")
            if args.push_to_drive:
                push_to_drive(ckpt_path, args.drive_folder_id)

    final_path = save_checkpoint(args.ckpt_dir, args.max_steps - 1, model, optimizer, scheduler, config_dict, keep_last_n=args.keep_checkpoints)
    print(f"training complete, final checkpoint: {final_path}")
    if args.push_to_drive:
        push_to_drive(final_path, args.drive_folder_id)

    logger.close()


if __name__ == "__main__":
    main()
