"""Reasoning finetuning loop for Model L (Nepali).

Warm-starts model weights from a Phase 2 pretrained checkpoint, then trains
with a fresh AdamW optimizer and its own short warmup/cosine schedule on the
synthetic comparative-reasoning dataset (reasoning_dataset.ReasoningDataset),
using prompt-masked loss so only answer tokens are learned from. Keeps the
same tokenizer/vocab as pretraining (never retrained) and checkpoints in the
same resumable format (weights + optimizer + scheduler + step + config).

First run (no finetune checkpoint yet) needs --init-checkpoint pointing at
the Phase 2 pretrained checkpoint:
    python nepali/finetune/train.py \
        --init-checkpoint nepali/train/checkpoints/checkpoint_28000.pt \
        --data-dir nepali/data/processed/reasoning \
        --config nepali/configs/model_l.json \
        --tokenizer nepali/tokenizer/nepali_bpe.model \
        --ckpt-dir nepali/finetune/checkpoints \
        --epochs 3

Re-running the same command resumes from the latest checkpoint already in
--ckpt-dir if one exists, ignoring --init-checkpoint -- matches train/train.py's
resume behavior for pretraining, so a Kaggle session dying mid-finetune costs
at most one --ckpt-interval of progress.
"""

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from transformer import GPTConfig, GPTLanguageModel  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
from checkpoint import find_latest_checkpoint, load_checkpoint, push_to_drive, save_checkpoint  # noqa: E402
from train import CsvLogger, lr_lambda_fn  # noqa: E402 -- reuse pretraining's LR schedule shape + CSV logger

from reasoning_dataset import ReasoningDataset


@torch.no_grad()
def estimate_val_loss(model: GPTLanguageModel, val_loader: DataLoader, device: str) -> float:
    """Mean prompt-masked cross-entropy over the full validation split."""
    model.eval()
    losses = []
    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="dir with train.jsonl/val.jsonl from generate_reasoning_data.py")
    parser.add_argument("--config", required=True, help="model_l.json -- same architecture as pretraining")
    parser.add_argument("--tokenizer", required=True, help="Phase 1 .model file, kept fixed for finetuning")
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument(
        "--init-checkpoint", default=None,
        help="Phase 2 pretrained checkpoint; only used if --ckpt-dir has no finetune checkpoint yet",
    )
    parser.add_argument("--log-path", default=None, help="default: <ckpt-dir>/../logs/finetune_log.csv")
    parser.add_argument(
        "--finetune-config", default=None,
        help="JSON of finetune hyperparameters (configs/finetune_l.json); any CLI flag given explicitly overrides it",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-len", type=int, default=48)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--ckpt-interval", type=int, default=200)
    parser.add_argument("--keep-checkpoints", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--push-to-drive", action="store_true")
    parser.add_argument("--drive-folder-id", default=None)

    # Two-pass parse: read --finetune-config first, fold its values in as
    # defaults, then re-parse so any explicitly-passed CLI flag still wins.
    args, _ = parser.parse_known_args()
    finetune_hparams = {}
    if args.finetune_config:
        with open(args.finetune_config) as f:
            finetune_hparams = json.load(f)
        parser.set_defaults(**finetune_hparams)
    args = parser.parse_args()

    log_path = args.log_path or os.path.join(args.ckpt_dir, "..", "logs", "finetune_log.csv")
    logger = CsvLogger(log_path)

    config = GPTConfig.from_json(args.config)
    # Bundle the architecture config AND the actual finetune hyperparameters
    # into every checkpoint, so a run is fully reproducible from the checkpoint
    # alone (per the assignment's "log hyperparameters alongside checkpoints").
    config_dict = config.__dict__.copy()
    config_dict["finetune_hparams"] = {
        k: getattr(args, k) for k in (
            "batch_size", "epochs", "max_len", "lr", "weight_decay",
            "warmup_steps", "grad_clip", "eval_interval", "ckpt_interval",
        )
    }
    model = GPTLanguageModel(config).to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )

    train_ds = ReasoningDataset(os.path.join(args.data_dir, "train.jsonl"), args.tokenizer, max_len=args.max_len)
    val_ds = ReasoningDataset(os.path.join(args.data_dir, "val.jsonl"), args.tokenizer, max_len=args.max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    steps_per_epoch = len(train_loader)
    max_steps = steps_per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda_fn(args.warmup_steps, max_steps))

    start_step = 0
    latest_ckpt = find_latest_checkpoint(args.ckpt_dir)
    if latest_ckpt is not None:
        payload = load_checkpoint(latest_ckpt, model, optimizer, scheduler, map_location=args.device)
        start_step = payload["step"] + 1
        print(f"Resumed finetuning from {latest_ckpt} at step {payload['step']} -> continuing from step {start_step}")
    elif args.init_checkpoint is not None:
        payload = load_checkpoint(args.init_checkpoint, model, optimizer=None, scheduler=None, map_location=args.device)
        print(
            f"Warm-started weights from pretrained checkpoint {args.init_checkpoint} "
            f"(pretrain step {payload['step']}) -- optimizer/scheduler start fresh for finetuning"
        )
    else:
        raise SystemExit(
            "no finetune checkpoint found in --ckpt-dir and no --init-checkpoint given "
            "-- need one or the other to start"
        )

    model.train()
    step = start_step
    while step < max_steps:
        for x, y in train_loader:
            if step >= max_steps:
                break
            x, y = x.to(args.device), y.to(args.device)
            _, loss = model(x, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()

            current_lr = scheduler.get_last_lr()[0]
            logger.log(step, "train", loss.item(), current_lr)

            if step % args.eval_interval == 0 or step == max_steps - 1:
                val_loss = estimate_val_loss(model, val_loader, args.device)
                logger.log(step, "val", val_loss, current_lr)
                epoch = step // steps_per_epoch + 1
                print(
                    f"step {step:>6}/{max_steps} | epoch {epoch}/{args.epochs} | "
                    f"train loss {loss.item():.4f} | val loss {val_loss:.4f} | lr {current_lr:.2e}"
                )

            if step % args.ckpt_interval == 0 and step > start_step:
                ckpt_path = save_checkpoint(
                    args.ckpt_dir, step, model, optimizer, scheduler, config_dict, keep_last_n=args.keep_checkpoints
                )
                print(f"saved checkpoint: {ckpt_path}")
                if args.push_to_drive:
                    push_to_drive(ckpt_path, args.drive_folder_id)

            step += 1

    final_path = save_checkpoint(
        args.ckpt_dir, max_steps - 1, model, optimizer, scheduler, config_dict, keep_last_n=args.keep_checkpoints
    )
    print(f"finetuning complete, final checkpoint: {final_path}")
    if args.push_to_drive:
        push_to_drive(final_path, args.drive_folder_id)

    logger.close()


if __name__ == "__main__":
    main()
