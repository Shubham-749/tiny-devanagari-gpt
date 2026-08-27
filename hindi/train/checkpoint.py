"""Checkpoint save/resume for Model H pretraining.

Per the assignment's mandatory checkpointing requirement, every checkpoint
bundles model weights, optimizer state, scheduler state, the current training
step, and the training config -- everything needed to resume a run exactly,
since Kaggle/Colab sessions can end without warning.
"""

import glob
import os
from typing import Optional

import torch


def save_checkpoint(
    ckpt_dir: str,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    config: dict,
    extra: Optional[dict] = None,
    keep_last_n: int = 3,
) -> str:
    """Write a checkpoint for the given step and prune old ones. Returns the
    file path written.

    Checkpoints are named by step (checkpoint_<step>.pt) rather than
    overwriting a single file, so a corrupted or interrupted write of the
    latest checkpoint can't destroy the previous good one. Each checkpoint
    bundles the full model plus AdamW's optimizer state (roughly 3x model
    size, since Adam keeps two extra momentum buffers per parameter), so left
    unpruned these accumulate one every --ckpt-interval steps and can add up
    to tens of GB over a long run -- risking a platform-imposed output-size
    cap (e.g. Kaggle's) truncating exactly the files meant to protect the run.
    keep_last_n=0 disables pruning.
    """
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, f"checkpoint_{step}.pt")

    payload = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "config": config,
    }
    if extra:
        payload.update(extra)

    # Write to a temp file then rename, so a process killed mid-write (e.g. a
    # Kaggle session ending) can never leave a half-written checkpoint at the
    # final path that a later resume would try to load.
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)

    if keep_last_n > 0:
        _prune_old_checkpoints(ckpt_dir, keep_last_n)
    return path


def _prune_old_checkpoints(ckpt_dir: str, keep_last_n: int) -> None:
    """Delete all but the keep_last_n highest-step checkpoints in ckpt_dir."""
    candidates = glob.glob(os.path.join(ckpt_dir, "checkpoint_*.pt"))

    def step_of(p: str) -> int:
        name = os.path.basename(p)
        return int(name[len("checkpoint_") : -len(".pt")])

    candidates.sort(key=step_of)
    for old_path in candidates[:-keep_last_n]:
        os.remove(old_path)


def find_latest_checkpoint(ckpt_dir: str) -> Optional[str]:
    """Return the highest-step checkpoint_<step>.pt in ckpt_dir, or None if
    there isn't one yet."""
    candidates = glob.glob(os.path.join(ckpt_dir, "checkpoint_*.pt"))
    if not candidates:
        return None

    def step_of(path: str) -> int:
        name = os.path.basename(path)
        return int(name[len("checkpoint_") : -len(".pt")])

    return max(candidates, key=step_of)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler=None,
    map_location: str = "cpu",
) -> dict:
    """Load a checkpoint written by save_checkpoint into model/optimizer/
    scheduler in place. Returns the full payload dict (step, config, plus any
    'extra' fields) so the caller can pick up the training step and config.
    """
    payload = torch.load(path, map_location=map_location)

    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])

    return payload


def push_to_drive(local_path: str, drive_folder_id: str) -> None:
    """Upload a checkpoint file to a Google Drive folder, so it survives a
    Kaggle session ending (Kaggle's /kaggle/working/ only persists across
    sessions when a notebook version is explicitly committed).

    Requires PyDrive2 with credentials already set up in the running
    environment (Kaggle secret / OAuth token) -- left as an explicit,
    separately-callable step rather than baked into save_checkpoint, so
    training can be tested locally (this repo, no Drive creds) without it.
    """
    try:
        from pydrive2.auth import GoogleAuth
        from pydrive2.drive import GoogleDrive
    except ImportError as e:
        raise RuntimeError(
            "pydrive2 not installed -- run `pip install pydrive2` in the "
            "Kaggle/Colab environment before calling push_to_drive()"
        ) from e

    gauth = GoogleAuth()
    gauth.LocalWebserverAuth()  # replace with a Kaggle-secret-based auth flow at train time
    drive = GoogleDrive(gauth)

    file_drive = drive.CreateFile(
        {"title": os.path.basename(local_path), "parents": [{"id": drive_folder_id}]}
    )
    file_drive.SetContentFile(local_path)
    file_drive.Upload()
