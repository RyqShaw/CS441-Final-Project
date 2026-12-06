"""Checkpoint helpers shared by training, evaluation, and prediction."""

from __future__ import annotations

from pathlib import Path

import torch

from im2latex_baseline.model import Im2LatexModel
from im2latex_baseline.vocab import Vocab


def model_from_config(config: dict, vocab_size: int) -> Im2LatexModel:
    return Im2LatexModel(
        vocab_size=vocab_size,
        d_model=int(config["d_model"]),
        nhead=int(config["nhead"]),
        num_layers=int(config["num_layers"]),
        dim_feedforward=int(config["dim_feedforward"]),
        dropout=float(config["dropout"]),
        pad_id=int(config["pad_id"]),
        encoder=str(config.get("encoder", "pool")),
        encoder_layers=int(config.get("encoder_layers", 0)),
    )


def save_checkpoint(
    path: Path,
    model: Im2LatexModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    vocab: Vocab,
    config: dict,
    epoch: int,
    step: int,
    train_loss: float,
    val_loss: float | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "vocab": vocab.itos,
            "config": config,
            "train_loss": train_loss,
            "val_loss": val_loss,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> tuple[Im2LatexModel, Vocab, dict, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    vocab = Vocab.from_list(checkpoint["vocab"])
    config = checkpoint["config"]
    model = model_from_config(config, len(vocab))
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    return model, vocab, config, checkpoint
