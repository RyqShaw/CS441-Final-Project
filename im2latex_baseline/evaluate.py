"""Greedy decoding and metrics on an IM2LATEX split.

This scores the public dataset split named by --split. It does not read the
team's held-out handwritten test images.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from im2latex_baseline.checkpoint import load_checkpoint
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
from im2latex_baseline.metrics import NORMALIZATION, score_pair, summarize
from im2latex_baseline.render_match import DEFINITION as RENDER_MATCH_DEFINITION


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an IM2LATEX checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/baseline.pt"))
    parser.add_argument("--data-root", type=Path, default=default_data_root())
    parser.add_argument("--split", choices=("validate", "test", "train"), default="validate")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate N examples. For the train split this matches the shuffled training subset.")
    parser.add_argument("--seed", type=int, default=441)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=default_worker_count())
    parser.add_argument("--output", type=Path, default=Path("checkpoints/val_metrics.json"))
    parser.add_argument("--examples", type=int, default=3, help="How many best and worst samples to save.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.data_root = resolve_data_root(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, config, _checkpoint = load_checkpoint(args.checkpoint, device)
    model.eval()
    formulas = read_formulas(args.data_root / "im2latex_formulas.lst")
    examples, stats = load_split(args.data_root, args.split, formulas, int(config["max_tokens"]))
    print(
        f"{args.split} kept {stats.kept}/{stats.listed} "
        f"(too_long={stats.too_long}, missing={stats.missing_image})"
    )
    if args.limit > 0 and args.split == "train":
        saved_names = list(config.get("train_image_names") or [])
        if saved_names and (args.limit == len(saved_names) or args.limit > len(saved_names)):
            by_name = {example.image_path.name: example for example in examples}
            examples = [by_name[name] for name in saved_names[: args.limit] if name in by_name]
            print(f"using {len(examples)} training images stored in the checkpoint")
        else:
            seed = int(config.get("seed", args.seed))
            examples = select_subset(examples, args.limit, seed, shuffle=True)
            print(f"using the shuffled training subset, seed {seed}, limit {args.limit}")
    elif args.limit > 0:
        examples = select_subset(examples, args.limit, args.seed, shuffle=False)
    if not examples:
        raise SystemExit("No examples to evaluate.")
    print("images:", ", ".join(example.image_path.name for example in examples[:8]))

    images, widths = open_image_cache(
        examples,
        args.data_root,
        int(config["height"]),
        int(config["max_width"]),
        args.num_workers,
    )
    loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "collate_fn": make_collate(vocab.pad),
        "pin_memory": device.type == "cuda",
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
        loader_kwargs["multiprocessing_context"] = "spawn"
    loader = DataLoader(Im2LatexDataset(examples, vocab, images, widths), **loader_kwargs)
    rows: list[dict[str, object]] = []
    pairs: list[tuple[str, str]] = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            images = batch["images"].to(device)
            widths = batch["widths"].to(device)
            generated = model.generate(
                images,
                widths,
                bos_id=int(config["bos_id"]),
                eos_id=int(config["eos_id"]),
                max_tokens=int(config["max_tokens"]),
            )
            for row, reference in enumerate(batch["formulas"]):
                prediction = vocab.detokenize(generated[row].tolist())
                scored = score_pair(reference, prediction)
                pairs.append((reference, prediction))
                rows.append(
                    {
                        "reference": reference,
                        "prediction": prediction,
                        "exact": bool(scored["exact"]),
                        "token_exact": bool(scored["token_exact"]),
                        "render_match": bool(scored["render_match"]),
                        "edit_distance": int(scored["edit_distance"]),
                    }
                )
            if batch_index % 20 == 0 or batch_index == len(loader):
                print(f"decoded {min(batch_index * args.batch_size, len(examples))}/{len(examples)}")

    metrics = summarize(pairs)
    ranked = sorted(rows, key=lambda item: int(item["edit_distance"]))
    count = max(args.examples, 0)
    qualitative = ranked[:count] + ranked[-count:] if len(ranked) > count else ranked
    payload = {
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        "normalization": NORMALIZATION,
        "render_match_definition": RENDER_MATCH_DEFINITION,
        **metrics,
        "examples": qualitative,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"n={metrics['n']} exact_match={metrics['exact_match']:.4f} "
        f"token_exact_match={metrics['token_exact_match']:.4f} "
        f"render_match={metrics['render_match']:.4f} "
        f"mean_edit={metrics['mean_token_edit_distance']:.2f} "
        f"mean_norm_edit={metrics['mean_normalized_edit_distance']:.3f}"
    )
    print(f"wrote {args.output}")
    for item in qualitative:
        print("---")
        print(
            f"edit {item['edit_distance']} exact {item['exact']} "
            f"token_exact {item['token_exact']} render_match {item['render_match']}"
        )
        print(f"ref  {item['reference']}")
        print(f"pred {item['prediction']}")


if __name__ == "__main__":
    main()
