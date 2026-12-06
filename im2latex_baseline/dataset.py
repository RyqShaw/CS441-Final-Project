"""IM2LATEX-100K loading.

Images in formula_images/ are full A4 renders. Each sample is cropped to the
ink, resized to a fixed height, and padded on the right.
"""

from __future__ import annotations

import hashlib
import os
import random
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from im2latex_baseline.vocab import Vocab, preprocess_formula, tokenize_latex


def resolve_data_root(root: Path) -> Path:
    """Return the directory that holds im2latex_formulas.lst.

    ``~/data/im2latex`` contains a nested ``data`` folder, so a path to the
    outer folder is moved down one level when that is where the files are.
    """
    root = root.expanduser()
    if (root / "im2latex_formulas.lst").is_file():
        return root
    nested = root / "data"
    if (nested / "im2latex_formulas.lst").is_file():
        return nested
    return root


def default_data_root() -> Path:
    override = os.environ.get("IM2LATEX_DATA")
    if override:
        return resolve_data_root(Path(override))
    repo_root = Path(__file__).resolve().parents[1]
    candidates = [
        repo_root / "data",
        Path.home() / "data" / "im2latex",
        Path.home() / "data" / "im2latex" / "data",
        repo_root.parent / "im2latex" / "data",
        Path.home() / "im2latex" / "data",
    ]
    for candidate in candidates:
        resolved = resolve_data_root(candidate)
        if (resolved / "im2latex_formulas.lst").is_file():
            return resolved
    return Path.home() / "data" / "im2latex" / "data"


def read_formulas(path: Path) -> list[str]:
    """Read formulas as Latin-1 and split only on newline.

    Line numbers in the split lists are 1-based indexes into this list.
    Carriage returns are not record separators; a few formulas contain them.
    """
    text = path.read_bytes().decode("latin-1")
    if text.endswith("\n"):
        text = text[:-1]
    return text.split("\n")


@dataclass(frozen=True)
class Example:
    image_path: Path
    formula: str
    tokens: list[str]


@dataclass
class SplitStats:
    listed: int
    kept: int
    missing_image: int
    bad_index: int
    too_long: int
    empty: int


def available_image_names(image_root: Path) -> set[str]:
    cached = getattr(available_image_names, "_cache", {})
    key = str(image_root)
    if key not in cached:
        cached[key] = {path.name for path in image_root.iterdir()}
        available_image_names._cache = cached
    return cached[key]


def load_split(
    data_root: Path,
    split_name: str,
    formulas: list[str],
    max_tokens: int,
) -> tuple[list[Example], SplitStats]:
    split_path = data_root / f"im2latex_{split_name}.lst"
    image_root = data_root / "formula_images"
    names = available_image_names(image_root)
    examples: list[Example] = []
    stats = SplitStats(0, 0, 0, 0, 0, 0)
    with split_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            stats.listed += 1
            formula_index_text, image_name = line.split()[:2]
            # Split files store a zero-based line index into im2latex_formulas.lst.
            formula_index = int(formula_index_text)
            if formula_index < 0 or formula_index >= len(formulas):
                stats.bad_index += 1
                continue
            image_file = f"{image_name}.png"
            if image_file not in names:
                stats.missing_image += 1
                continue
            image_path = image_root / image_file
            formula = preprocess_formula(formulas[formula_index])
            tokens = tokenize_latex(formula)
            if not tokens:
                stats.empty += 1
                continue
            if len(tokens) > max_tokens:
                stats.too_long += 1
                continue
            examples.append(Example(image_path, formula, tokens))
    stats.kept = len(examples)
    return examples, stats


def load_formula_image(path: Path, height: int, max_width: int) -> tuple[np.ndarray, int]:
    """Return a float array of shape (height, max_width) and the content width.

    Ink is positive and the padded background is zero.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Palette images with Transparency",
        )
        image = Image.open(path)
        image.load()
    rgba = image.convert("RGBA")
    background = Image.new("RGB", rgba.size, (255, 255, 255))
    background.paste(rgba, mask=rgba.getchannel("A"))
    gray = background.convert("L")
    # Crop to ink. A transparent page and a white page both become white here,
    # so the box follows non-white pixels rather than the alpha channel.
    ink = gray.point(lambda value: 0 if value == 255 else 255)
    bbox = ink.getbbox()
    if bbox is not None:
        gray = gray.crop(bbox)
    width, image_height = gray.size
    if width <= 0 or image_height <= 0:
        canvas = np.zeros((height, max_width), dtype=np.float32)
        return canvas, 1
    content_width = max(1, int(round(width * (height / image_height))))
    content_width = min(content_width, max_width)
    resized = gray.resize((content_width, height), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (max_width, height), 255)
    canvas.paste(resized, (0, 0))
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    array = 1.0 - array
    return array, content_width


def select_subset(examples: list[Example], limit: int, seed: int, shuffle: bool) -> list[Example]:
    """Match the training subset.

    A limited training run shuffles with ``seed`` and keeps the first ``limit``
    rows. Evaluation has to do the same thing, or it scores a different set.
    """
    chosen = list(examples)
    if shuffle:
        random.Random(seed).shuffle(chosen)
    if limit > 0:
        chosen = chosen[:limit]
    return chosen


def default_worker_count() -> int:
    return min(8, os.cpu_count() or 1)


def _cache_names(examples: list[Example], height: int, max_width: int) -> tuple[str, str]:
    digest = hashlib.sha1()
    digest.update(f"inkcrop-v2:{height}x{max_width}:{len(examples)}".encode())
    for example in examples:
        digest.update(b"\0")
        digest.update(example.image_path.name.encode())
    key = digest.hexdigest()[:16]
    return f"{key}.u8", f"{key}.i16"


def _write_cache_chunk(
    image_path: str,
    width_path: str,
    height: int,
    max_width: int,
    start: int,
    paths: list[str],
) -> int:
    """Write one slice. Mapping the whole cache here reserves gigabytes per worker."""
    count = len(paths)
    images = np.memmap(
        image_path,
        dtype=np.uint8,
        mode="r+",
        shape=(count, height, max_width),
        offset=start * height * max_width,
    )
    widths = np.memmap(
        width_path,
        dtype=np.int16,
        mode="r+",
        shape=(count,),
        offset=start * np.dtype(np.int16).itemsize,
    )
    for offset, path in enumerate(paths):
        array, width = load_formula_image(Path(path), height, max_width)
        images[offset] = np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint8)
        widths[offset] = width
    images.flush()
    widths.flush()
    return count


def open_image_cache(
    examples: list[Example],
    data_root: Path,
    height: int,
    max_width: int,
    workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop each formula once and reuse the small images on later epochs.

    The source renders are full A4 pages. Decoding those on every sample is
    most of the training time.     The cache stores one height-by-max-width uint8 row per formula.
    """
    cache_dir = data_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    image_name, width_name = _cache_names(examples, height, max_width)
    image_path = cache_dir / image_name
    width_path = cache_dir / width_name
    total = len(examples)
    image_bytes = total * height * max_width
    width_bytes = total * np.dtype(np.int16).itemsize
    ready = (
        image_path.is_file()
        and width_path.is_file()
        and image_path.stat().st_size == image_bytes
        and width_path.stat().st_size == width_bytes
    )
    if not ready:
        partial_images = image_path.with_suffix(".u8.partial")
        partial_widths = width_path.with_suffix(".i16.partial")
        # Size the files without mapping them. A full 96x768 training cache is
        # about 4 GiB, and mapping that once per worker is rejected as OOM.
        with partial_images.open("wb") as handle:
            handle.truncate(image_bytes)
        with partial_widths.open("wb") as handle:
            handle.truncate(width_bytes)
        chunk = 64
        jobs = []
        for start in range(0, total, chunk):
            stop = min(start + chunk, total)
            jobs.append(
                (
                    str(partial_images),
                    str(partial_widths),
                    height,
                    max_width,
                    start,
                    [str(examples[index].image_path) for index in range(start, stop)],
                )
            )
        done = 0
        worker_count = max(1, workers)
        print(
            f"building image cache for {total} formulas with {worker_count} workers "
            f"({image_bytes / 1024**3:.2f} GiB at {height}x{max_width})"
        )
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = [pool.submit(_write_cache_chunk, *job) for job in jobs]
            for future in futures:
                done += future.result()
                if done == total or done % 2048 < chunk:
                    print(f"cached {done}/{total}")
        os.replace(partial_images, image_path)
        os.replace(partial_widths, width_path)
        print(f"saved image cache to {cache_dir}")
    return (
        np.memmap(image_path, dtype=np.uint8, mode="r", shape=(total, height, max_width)),
        np.memmap(width_path, dtype=np.int16, mode="r", shape=(total,)),
    )


def _cache_handle(array: np.ndarray):
    if isinstance(array, np.memmap):
        return ("memmap", array.filename, tuple(array.shape), array.dtype.str)
    return ("array", array)


def _open_cache_handle(handle):
    kind, *payload = handle
    if kind == "memmap":
        filename, shape, dtype = payload
        return np.memmap(filename, dtype=np.dtype(dtype), mode="r", shape=shape)
    return payload[0]


class Im2LatexDataset(Dataset):
    def __init__(
        self,
        examples: list[Example],
        vocab: Vocab,
        images: np.ndarray,
        widths: np.ndarray,
    ) -> None:
        if len(examples) != len(images) or len(examples) != len(widths):
            raise ValueError("Cache rows do not match the example list")
        self.examples = examples
        self.vocab = vocab
        self.images = images
        self.widths = widths

    def __getstate__(self) -> dict:
        # DataLoader workers are started by pickling the dataset. A memmap
        # pickles as a full copy, so the 4 GiB Hybrid D cache is duplicated
        # once per worker and the job dies before the first step.
        state = self.__dict__.copy()
        state["images"] = _cache_handle(self.images)
        state["widths"] = _cache_handle(self.widths)
        return state

    def __setstate__(self, state: dict) -> None:
        state["images"] = _open_cache_handle(state["images"])
        state["widths"] = _open_cache_handle(state["widths"])
        self.__dict__.update(state)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, object]:
        example = self.examples[index]
        image = np.array(self.images[index], dtype=np.float32, copy=True)
        image /= 255.0
        ids = [self.vocab.bos, *self.vocab.encode(example.tokens), self.vocab.eos]
        return {
            "image": image,
            "width": int(self.widths[index]),
            "ids": ids,
            "formula": example.formula,
        }


def collate_batch(batch: list[dict[str, object]], pad_id: int) -> dict[str, object]:
    images = np.stack([item["image"] for item in batch]).astype(np.float32, copy=False)
    image_tensor = torch.from_numpy(np.ascontiguousarray(images)).unsqueeze(1)
    widths = torch.tensor([int(item["width"]) for item in batch], dtype=torch.long)
    sequences = [list(item["ids"]) for item in batch]
    max_len = max(len(sequence) for sequence in sequences)
    target_len = max_len - 1
    tgt_in = torch.full((len(batch), target_len), pad_id, dtype=torch.long)
    tgt_out = torch.full((len(batch), target_len), pad_id, dtype=torch.long)
    for row, sequence in enumerate(sequences):
        values = torch.tensor(sequence, dtype=torch.long)
        tgt_in[row, : len(sequence) - 1] = values[:-1]
        tgt_out[row, : len(sequence) - 1] = values[1:]
    formulas = [str(item["formula"]) for item in batch]
    return {
        "images": image_tensor,
        "widths": widths,
        "tgt_in": tgt_in,
        "tgt_out": tgt_out,
        "tgt_pad": tgt_in.eq(pad_id),
        "formulas": formulas,
    }


def make_collate(pad_id: int):
    return partial(collate_batch, pad_id=pad_id)
