"""Run greedy image-to-LaTeX inference on one image."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from im2latex_baseline.checkpoint import load_checkpoint
from im2latex_baseline.dataset import load_formula_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict LaTeX for one equation image")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/baseline.pt"))
    parser.add_argument("--image", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, config, _checkpoint = load_checkpoint(args.checkpoint, device)
    model.eval()
    image, width = load_formula_image(args.image, int(config["height"]), int(config["max_width"]))
    images = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0).unsqueeze(0).to(device)
    widths = torch.tensor([width], dtype=torch.long, device=device)
    with torch.no_grad():
        generated = model.generate(
            images,
            widths,
            bos_id=int(config["bos_id"]),
            eos_id=int(config["eos_id"]),
            max_tokens=int(config["max_tokens"]),
        )
    print(vocab.detokenize(generated[0].tolist()))


if __name__ == "__main__":
    main()
