"""Find the largest training batch that fits in GPU memory.

Each candidate batch runs in its own process, because an out-of-memory error
cannot be cleared reliably inside the process that hit it. A batch is accepted
only when at least 256 MiB stays free, so the allocator does not page into RAM.

On the Jupyter host the dataset lives at ~/data/im2latex. This machine also
checks the local im2latex/data folder.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from im2latex_baseline.dataset import default_data_root, resolve_data_root

FREE_MARGIN_BYTES = 256 * 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure the maximum training batch size")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--max-width", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--vocab-size", type=int, default=685)
    parser.add_argument("--encoder", choices=("pool", "spatial", "hybrid"), default="pool")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dim-feedforward", type=int, default=512)
    parser.add_argument(
        "--encoder-layers",
        type=int,
        default=0,
        help="Vision transformer layers for --encoder hybrid. 0 uses 2.",
    )
    parser.add_argument("--try-batch", type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args()


def describe_data(root: Path) -> None:
    formulas = root / "im2latex_formulas.lst"
    images = root / "formula_images"
    print(f"data root {root}")
    print(f"formulas {'found' if formulas.is_file() else 'MISSING'} {formulas}")
    print(f"images {'found' if images.is_dir() else 'MISSING'} {images}")


def run_trial(batch: int, args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F

    from im2latex_baseline.model import Im2LatexModel

    if not torch.cuda.is_available():
        print(json.dumps({"ok": False, "batch": batch, "reason": "no cuda"}))
        raise SystemExit(1)
    try:
        model = Im2LatexModel(
            args.vocab_size,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.layers,
            dim_feedforward=args.dim_feedforward,
            pad_id=0,
            encoder=args.encoder,
            encoder_layers=args.encoder_layers,
        ).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)
        length = args.max_tokens + 1
        images = torch.randn(batch, 1, args.height, args.max_width, device="cuda")
        widths = torch.full((batch,), args.max_width, device="cuda")
        tgt_in = torch.randint(4, args.vocab_size, (batch, length), device="cuda")
        tgt_out = torch.randint(4, args.vocab_size, (batch, length), device="cuda")
        tgt_pad = torch.zeros(batch, length, dtype=torch.bool, device="cuda")
        model.train()
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(images, widths, tgt_in, tgt_pad)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt_out.reshape(-1),
                )
            scaler.scale(loss).backward()
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        payload = {
            "ok": free >= FREE_MARGIN_BYTES,
            "batch": batch,
            "device": torch.cuda.get_device_name(0),
            "alloc_mb": round(torch.cuda.max_memory_allocated() / 1024**2),
            "reserved_mb": round(torch.cuda.max_memory_reserved() / 1024**2),
            "free_mb": round(free / 1024**2),
            "total_mb": round(total / 1024**2),
            "reason": "ok" if free >= FREE_MARGIN_BYTES else "under 256 MiB free",
        }
        print(json.dumps(payload))
        raise SystemExit(0 if payload["ok"] else 2)
    except torch.cuda.OutOfMemoryError:
        print(json.dumps({"ok": False, "batch": batch, "reason": "oom"}))
        raise SystemExit(1)


def attempt(batch: int, args: argparse.Namespace) -> dict:
    command = [
        sys.executable,
        "-m",
        "im2latex_baseline.probe_batch",
        "--try-batch",
        str(batch),
        "--height",
        str(args.height),
        "--max-width",
        str(args.max_width),
        "--max-tokens",
        str(args.max_tokens),
        "--vocab-size",
        str(args.vocab_size),
        "--encoder",
        args.encoder,
        "--d-model",
        str(args.d_model),
        "--nhead",
        str(args.nhead),
        "--layers",
        str(args.layers),
        "--dim-feedforward",
        str(args.dim_feedforward),
        "--encoder-layers",
        str(args.encoder_layers),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    parsed = None
    for line in reversed((completed.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            parsed = json.loads(line)
            break
    if parsed is None:
        tail = (completed.stderr or completed.stdout or "").strip().splitlines()
        parsed = {
            "ok": False,
            "batch": batch,
            "reason": tail[-1] if tail else f"exit {completed.returncode}",
        }
    state = "ok" if parsed.get("ok") else "fail"
    extra = parsed.get("reason", "")
    if "free_mb" in parsed:
        extra = (
            f"free {parsed['free_mb']} MiB, reserved {parsed['reserved_mb']} MiB "
            f"of {parsed['total_mb']} MiB"
        )
    print(f"batch {batch}: {state} {extra}", flush=True)
    return parsed


def largest_batch(args: argparse.Namespace) -> int:
    accepted = 0
    batch = 32
    failed = None
    while batch <= 2048:
        result = attempt(batch, args)
        if result.get("ok"):
            accepted = batch
            batch *= 2
        else:
            failed = batch
            break
    if accepted == 0:
        for batch in (16, 8, 4, 2, 1):
            result = attempt(batch, args)
            if result.get("ok"):
                return batch
        return 0
    if failed is None:
        return accepted
    low, high = accepted, failed
    while high - low > 8:
        mid = (low + high) // 2
        mid -= mid % 8
        if mid <= low:
            break
        result = attempt(mid, args)
        if result.get("ok"):
            low = mid
        else:
            high = mid
    return low


def main() -> None:
    args = parse_args()
    if args.try_batch:
        run_trial(args.try_batch, args)
        return
    root = resolve_data_root(args.data_root or default_data_root())
    describe_data(root)
    encoder_layers = args.encoder_layers if args.encoder != "hybrid" or args.encoder_layers > 0 else 2
    print(
        f"probe {args.encoder} d_model {args.d_model} heads {args.nhead} "
        f"decoder {args.layers} ffn {args.dim_feedforward} vision {encoder_layers} "
        f"image {args.height}x{args.max_width}"
    )
    best = largest_batch(args)
    if best <= 0:
        raise SystemExit("No batch size fit in GPU memory.")
    print(f"max_batch {best}")


if __name__ == "__main__":
    main()
