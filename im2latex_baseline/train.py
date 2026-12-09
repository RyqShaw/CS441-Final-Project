"""Train the IM2LATEX-100K image-to-LaTeX baseline.

The public validation split is used only to monitor loss. The team's own
handwritten images are the final test set and are not read here.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from im2latex_baseline.checkpoint import model_from_config, save_checkpoint
from im2latex_baseline.dataset import (
    Im2LatexDataset,
    default_data_root,
    resolve_data_root,
    default_worker_count,
    load_split,
    make_collate,
    open_image_cache,
    read_formulas,
    select_subset,
)
from im2latex_baseline.vocab import Vocab


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the IM2LATEX-100K baseline")
    parser.add_argument("--data-root", type=Path, default=default_data_root())
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/baseline.pt"))
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Subfolder of checkpoints for this run's weights and logs. The checkpoint file name is kept.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=1000,
        help="Write an extra checkpoint every N optimizer steps. 0 turns this off.",
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Stop after this many optimizer steps. 0 trains for --epochs instead.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Samples per step. 0 uses the largest batch that fits in free GPU memory.",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--lr-milestones",
        type=str,
        default="",
        help="Comma-separated step:lr pairs. The run uses --lr until the first step, then each new lr after that step. Example: 100000:2e-4,150000:1e-4.",
    )
    parser.add_argument("--train-log", type=Path, default=Path("checkpoints/train.log"))
    parser.add_argument("--val-log", type=Path, default=Path("checkpoints/val.log"))
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--max-width", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--limit", type=int, default=0, help="Train on the first N kept examples. 0 uses all.")
    parser.add_argument("--val-limit", type=int, default=128, help="Validation examples used for loss. 0 uses all.")
    parser.add_argument("--num-workers", type=int, default=default_worker_count())
    parser.add_argument(
        "--encoder",
        choices=("pool", "spatial", "hybrid"),
        default="pool",
        help="pool is Baseline A. spatial is Experiment B. hybrid adds a transformer encoder on the 2D grid.",
    )
    parser.add_argument(
        "--encoder-layers",
        type=int,
        default=0,
        help="Transformer encoder layers for --encoder hybrid. 0 uses 2.",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=1,
        help="Microbatches per optimizer step. The effective batch is batch-size times this value.",
    )
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dim-feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=441)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--finetune", action="store_true",
        help="With --resume, load weights and vocab only. Fresh optimizer, step 0.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def open_log(path: Path, header: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    handle = path.open("a", encoding="utf-8")
    if is_new:
        handle.write(header + "\n")
        handle.flush()
    return handle


def suggest_batch_size(requested: int, encoder: str) -> int:
    """Pick a training batch from free GPU memory.

    A pooled 64x512 step reserves about 22 MiB per sample, plus a fixed CUDA
    context. The 2D encoder attends over about eight times as many visual
    tokens, so its estimate is 96 MiB per sample. Leave 1.5 GiB unused so the
    allocator does not spill into system RAM. Probe before a long run.
    """
    if requested > 0 or not torch.cuda.is_available():
        return requested if requested > 0 else 8
    free, total = torch.cuda.mem_get_info()
    if encoder == "pool":
        per_sample = 22 * 1024 * 1024
    elif encoder == "spatial":
        per_sample = 96 * 1024 * 1024
    else:
        per_sample = 160 * 1024 * 1024
    slack = 1536 * 1024 * 1024
    batch = int((free - slack) // per_sample)
    batch = max(8, batch - (batch % 8))
    print(
        f"auto batch size {batch} for {free / 1024**2:.0f} MiB free "
        f"of {total / 1024**2:.0f} MiB"
    )
    return batch


def make_loader(dataset: Im2LatexDataset, batch_size: int, workers: int, shuffle: bool, pad_id: int, pin: bool):
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": workers,
        "collate_fn": make_collate(pad_id),
        "pin_memory": pin,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 4
        kwargs["multiprocessing_context"] = "spawn"
    return DataLoader(dataset, **kwargs)


def move_batch(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return moved


def run_loss(model, batch, pad_id: int) -> torch.Tensor:
    logits = model(batch["images"], batch["widths"], batch["tgt_in"], batch["tgt_pad"])
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        batch["tgt_out"].reshape(-1),
        ignore_index=pad_id,
    )


def evaluate_loss(model, loader, device, pad_id: int) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            loss = run_loss(model, batch, pad_id)
            total += float(loss.item()) * batch["images"].size(0)
            count += batch["images"].size(0)
    return total / max(count, 1)


def parse_lr_milestones(text: str) -> list[tuple[int, float]]:
    """Parse '100000:2e-4,150000:1e-4' into increasing (step, lr) pairs."""
    pieces = [piece.strip() for piece in text.split(",") if piece.strip()]
    milestones: list[tuple[int, float]] = []
    for piece in pieces:
        step_text, separator, lr_text = piece.partition(":")
        if separator != ":" or not step_text or not lr_text:
            raise SystemExit(f"Bad --lr-milestones entry {piece!r}. Use step:lr, for example 100000:2e-4.")
        step = int(step_text)
        lr = float(lr_text)
        if step < 1 or lr <= 0:
            raise SystemExit(f"Bad --lr-milestones entry {piece!r}. Step and learning rate must be positive.")
        if milestones and step <= milestones[-1][0]:
            raise SystemExit("--lr-milestones steps must increase.")
        milestones.append((step, lr))
    return milestones


def learning_rate(
    completed_steps: int,
    base_lr: float,
    milestones: list[tuple[int, float]],
    warmup_steps: int = 200,
) -> float:
    """Learning rate for the next optimizer update.

    completed_steps is how many updates have already finished. The base rate
    stays in effect through that milestone, and the milestone rate starts on
    the following update. The first warmup_steps updates ramp up linearly.
    """
    lr = base_lr
    for at, value in milestones:
        if completed_steps >= at:
            lr = value
    if warmup_steps > 0:
        lr *= min(1.0, (completed_steps + 1) / warmup_steps)
    return lr


def format_lr_schedule(base_lr: float, milestones: list[tuple[int, float]], max_steps: int) -> str:
    if not milestones:
        return f"lr {base_lr:.6f}"
    parts = [f"{base_lr:.6f} through step {milestones[0][0]}"]
    for index, (step, lr) in enumerate(milestones):
        start = step + 1
        end = milestones[index + 1][0] if index + 1 < len(milestones) else max_steps
        end_text = f"step {end}" if end > 0 else "the end of training"
        parts.append(f"{lr:.6f} from step {start} through {end_text}")
    return "lr " + ", then ".join(parts)


def place_in_run_dir(path: Path, run_dir: Path) -> Path:
    """Keep the file name and move it under the run directory."""
    if path.is_absolute():
        return path
    return run_dir / path.name


def main() -> None:
    args = parse_args()
    if args.run_dir is not None:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        args.checkpoint = place_in_run_dir(args.checkpoint, args.run_dir)
        args.train_log = place_in_run_dir(args.train_log, args.run_dir)
        args.val_log = place_in_run_dir(args.val_log, args.run_dir)
        print(f"run dir {args.run_dir}")
    if args.grad_accum < 1:
        raise SystemExit("--grad-accum must be at least 1")
    lr_milestones = parse_lr_milestones(args.lr_milestones)
    if args.encoder == "hybrid" and args.encoder_layers <= 0:
        args.encoder_layers = 2
    if args.encoder != "hybrid":
        args.encoder_layers = 0
    args.data_root = resolve_data_root(args.data_root)
    set_seed(args.seed)
    resume_ckpt = None
    if args.resume is not None:
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        saved = resume_ckpt["config"]
        args.height = int(saved["height"])
        args.max_width = int(saved["max_width"])
        args.max_tokens = int(saved["max_tokens"])
        args.d_model = int(saved["d_model"])
        args.nhead = int(saved["nhead"])
        args.layers = int(saved["num_layers"])
        args.dim_feedforward = int(saved["dim_feedforward"])
        args.dropout = float(saved["dropout"])
        saved_encoder = str(saved.get("encoder", "pool"))
        saved_encoder_layers = int(saved.get("encoder_layers", 2 if saved_encoder == "hybrid" else 0))
        if saved_encoder != args.encoder or saved_encoder_layers != args.encoder_layers:
            raise SystemExit(
                f"Checkpoint encoder is {saved_encoder} with {saved_encoder_layers} layers, "
                f"but this run asked for {args.encoder} with {args.encoder_layers} layers. "
                "Start the new encoder from scratch, without --resume."
            )
        args.encoder = saved_encoder
        args.encoder_layers = saved_encoder_layers
    formulas = read_formulas(args.data_root / "im2latex_formulas.lst")
    train_examples, train_stats = load_split(args.data_root, "train", formulas, args.max_tokens)
    val_examples, val_stats = load_split(args.data_root, "validate", formulas, args.max_tokens)
    print(
        f"train kept {train_stats.kept}/{train_stats.listed} "
        f"(too_long={train_stats.too_long}, missing={train_stats.missing_image}, "
        f"bad_index={train_stats.bad_index}, empty={train_stats.empty})"
    )
    print(
        f"validate kept {val_stats.kept}/{val_stats.listed} "
        f"(too_long={val_stats.too_long}, missing={val_stats.missing_image})"
    )
    vocab = Vocab.build([example.tokens for example in train_examples])
    if resume_ckpt is not None:
        vocab = Vocab.from_list(resume_ckpt["vocab"])
    if args.limit > 0:
        train_examples = select_subset(train_examples, args.limit, args.seed, shuffle=True)
    if args.val_limit > 0:
        val_examples = select_subset(val_examples, args.val_limit, args.seed, shuffle=False)
    if not train_examples or not val_examples:
        raise SystemExit("No training or validation examples after filtering.")
    print(f"data root {args.data_root}")
    print(f"vocab size {len(vocab)} | train examples {len(train_examples)} | val examples {len(val_examples)}")
    if args.limit > 0:
        print("train images:", ", ".join(example.image_path.name for example in train_examples))
    train_images, train_widths = open_image_cache(
        train_examples, args.data_root, args.height, args.max_width, args.num_workers
    )
    val_images, val_widths = open_image_cache(
        val_examples, args.data_root, args.height, args.max_width, args.num_workers
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    args.batch_size = suggest_batch_size(args.batch_size, args.encoder)
    pin = device.type == "cuda"
    train_loader = make_loader(
        Im2LatexDataset(train_examples, vocab, train_images, train_widths),
        args.batch_size,
        args.num_workers,
        True,
        vocab.pad,
        pin,
    )
    val_loader = make_loader(
        Im2LatexDataset(val_examples, vocab, val_images, val_widths),
        args.batch_size,
        args.num_workers,
        False,
        vocab.pad,
        pin,
    )

    config = {
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_layers": args.layers,
        "dim_feedforward": args.dim_feedforward,
        "encoder": args.encoder,
        "encoder_layers": args.encoder_layers,
        "dropout": args.dropout,
        "pad_id": vocab.pad,
        "height": args.height,
        "max_width": args.max_width,
        "max_tokens": args.max_tokens,
        "bos_id": vocab.bos,
        "eos_id": vocab.eos,
        "train_limit": args.limit,
        "seed": args.seed,
        "train_image_names": [example.image_path.name for example in train_examples]
        if args.limit > 0
        else [],
    }
    model = model_from_config(config, len(vocab)).to(device)
    print(
        f"encoder {args.encoder} layers {args.encoder_layers} | "
        f"microbatch {args.batch_size} x {args.grad_accum}"
    )
    print(format_lr_schedule(args.lr, lr_milestones, args.max_steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    start_epoch = 1
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"])
        if not args.finetune:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
            if resume_ckpt.get("scaler") and scaler.is_enabled():
                scaler.load_state_dict(resume_ckpt["scaler"])
            start_epoch = int(resume_ckpt["epoch"]) + 1
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    warmup_steps = 200
    step = int(resume_ckpt.get("step", 0)) if resume_ckpt is not None and not args.finetune else 0
    train_log = open_log(args.train_log, "step,epoch,batch,batch_loss,running_loss,lr,images_per_sec")
    val_log = open_log(args.val_log, "step,epoch,val_loss,val_examples,seconds")
    print(f"train log {args.train_log}")
    print(f"val log {args.val_log}")
    print("loading the first training batch")
    try:
        epoch = start_epoch
        trained_epochs = 0
        while True:
            if args.max_steps > 0 and step >= args.max_steps:
                break
            if args.max_steps <= 0 and trained_epochs >= args.epochs:
                break
            model.train()
            running = 0.0
            seen = 0
            started = time.time()
            reached_step_limit = False
            pending = 0
            window_loss = 0.0
            window_images = 0
            optimizer.zero_grad(set_to_none=True)
            for batch_index, batch in enumerate(train_loader, start=1):
                batch = move_batch(batch, device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    loss = run_loss(model, batch, vocab.pad)
                scaler.scale(loss / args.grad_accum).backward()
                pending += 1
                batch_size = batch["images"].size(0)
                batch_loss = float(loss.item())
                running += batch_loss * batch_size
                seen += batch_size
                window_loss += batch_loss * batch_size
                window_images += batch_size
                if pending < args.grad_accum and batch_index != len(train_loader):
                    continue
                current_lr = learning_rate(step, args.lr, lr_milestones, warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = current_lr
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                if pending < args.grad_accum:
                    # A short final window was divided by the full accumulation count.
                    correction = args.grad_accum / pending
                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.mul_(correction)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
                batch_loss = window_loss / max(window_images, 1)
                window_loss = 0.0
                window_images = 0
                step += 1
                if args.max_steps > 0 and step >= args.max_steps:
                    reached_step_limit = True
                if step % args.log_every == 0 or reached_step_limit:
                    rate = seen / max(time.time() - started, 1e-6)
                    running_loss = running / max(seen, 1)
                    print(
                        f"epoch {epoch} batch {batch_index}/{len(train_loader)} "
                        f"loss {running_loss:.4f} lr {current_lr:.6f} {rate:.0f} img/s"
                    )
                    train_log.write(
                        f"{step},{epoch},{batch_index},{batch_loss:.6f},{running_loss:.6f},"
                        f"{current_lr:.8f},{rate:.2f}\n"
                    )
                    train_log.flush()
                if args.save_every > 0 and step % args.save_every == 0:
                    step_path = args.checkpoint.with_name(
                        f"{args.checkpoint.stem}-step{step}{args.checkpoint.suffix}"
                    )
                    current_loss = running / max(seen, 1)
                    save_checkpoint(
                        step_path,
                        model,
                        optimizer,
                        scaler,
                        vocab,
                        config,
                        epoch,
                        step,
                        current_loss,
                        None,
                    )
                    print(f"saved {step_path}")
                if reached_step_limit:
                    break
            train_loss = running / max(seen, 1)
            val_loss = evaluate_loss(model, val_loader, device, vocab.pad)
            elapsed = time.time() - started
            print(
                f"epoch {epoch} done in {elapsed:.1f}s | train_loss {train_loss:.4f} | val_loss {val_loss:.4f}"
            )
            val_log.write(f"{step},{epoch},{val_loss:.6f},{len(val_loader.dataset)},{elapsed:.2f}\n")
            val_log.flush()
            # One-image epochs would rewrite the full checkpoint every step.
            # Keep the periodic step files, and write the main file at the end.
            if reached_step_limit or len(train_loader) > 1:
                save_checkpoint(
                    args.checkpoint,
                    model,
                    optimizer,
                    scaler,
                    vocab,
                    config,
                    epoch,
                    step,
                    train_loss,
                    val_loss,
                )
                print(f"saved {args.checkpoint}")
            epoch += 1
            trained_epochs += 1
            if reached_step_limit:
                break
    finally:
        train_log.close()
        val_log.close()


if __name__ == "__main__":
    main()
