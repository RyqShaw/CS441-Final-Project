# IM2LATEX baseline

Image-to-LaTeX baseline for the CS 441 final project. A formula image goes in, and a LaTeX token sequence comes out. Training uses the rendered IM2LATEX-100K images in `../im2latex/data`. The public validation split is for monitoring only. Handwritten images collected by the team stay as the final test set.

## Architecture

The network is an image-to-sequence model. A convolutional encoder turns the formula into visual features, and a transformer decoder writes the LaTeX one token at a time while looking at those features. Two encoders share that decoder:

| Experiment | Encoder | Decoder | Flag |
| --- | --- | --- | --- |
| Baseline A | CNN, then average-pool the height to 1 | Transformer | `--encoder pool` |
| Experiment B | CNN, kept as a 2D grid | Transformer | `--encoder spatial` |
| Experiment C | Residual CNN, 2D positions, then a transformer encoder | Same transformer as B | `--encoder hybrid` |

```
formula image (1 x 64 x 512)
        |
        v
  3 stride-2 convolutions
  1 -> 64 -> 128 -> 128
        |
        +-- Baseline A: pool height to 1 --> 64 tokens
        |
        +-- Experiment B: keep the 8 x 64 grid --> 512 tokens
        |
        v
  transformer decoder (3 layers, 4 heads)
  cross-attention to the visual tokens
        |
        v
  next-token distribution over the LaTeX vocabulary
```

### Image input

Each IM2LATEX render is a full A4 page. The loader crops the ink, composites it onto white, and rescales the crop to height 64. The width keeps its aspect ratio and is capped at 512. The tensor is then padded on the right to 512. Ink is stored as 1 and the background, including that right-hand pad, is 0. The model also receives the unpadded content width so it can ignore the pad.

### Encoder

Three convolutions, each with kernel 3, stride 2, and padding 1. GroupNorm and ReLU follow every convolution. The channel counts are 1 → 64 → 128 → 128. The last count is `d_model`.

A stride of 2 halves the map each time:

| After | Height | Width |
| --- | --- | --- |
| Input | 64 | 512 |
| Conv 1 | 32 | 256 |
| Conv 2 | 16 | 128 |
| Conv 3 | 8 | 64 |

Baseline A then applies an adaptive average pool that collapses the remaining height to 1 and leaves the width alone. The result is a sequence of 64 vectors of size 128. Each vector is one vertical strip of the formula, ordered from left to right, so a numerator and a denominator in the same strip are averaged together. A learned position embedding is added along that width.

Experiment B does not pool. The 8×64 grid is flattened into 512 vectors, and each vector gets a row embedding plus a column embedding. Positions that share a column stay aligned, so the decoder can still tell the top of a fraction from the bottom. Checkpoints from Baseline A do not contain these embeddings. Train Experiment B from scratch, without `--resume`.

Experiment C uses the same decoder. Its CNN is three residual stages instead of plain convolutions, and a 2-layer transformer encoder then attends across the 512 visual tokens. That is the comparison against Experiment B: only the encoder changes. `--grad-accum` combines several microbatches into one optimizer step. Start at microbatch 16. Do not resume a Spatial B checkpoint into this encoder.

Columns that fall in the right-hand padding are marked and hidden from the decoder. In Experiment B, every row of a padded column is hidden. The number of real columns is the same width formula applied to the content width instead of 512.

### Decoder

The decoder is a pre-norm transformer decoder with these defaults:

| Setting | Value |
| --- | --- |
| Layers | 3 |
| Attention heads | 4 |
| Model dimension | 128 |
| Feed-forward dimension | 512 |
| Activation | GELU |
| Dropout | 0.1 |

Each LaTeX token is embedded, scaled by `sqrt(128)`, and given a learned position embedding. Self-attention is causal: a token can see only itself and the tokens already written. Cross-attention reads the visual tokens, skipping the padded ones. A linear layer turns the decoder state into a distribution over the vocabulary.

Special tokens are `<pad>`, `<bos>`, `<eos>`, and `<unk>`. The rest of the vocabulary is built from the training formulas. On the filtered IM2LATEX training split it has 685 tokens.

Tokenization splits a formula into LaTeX commands (`\frac`), escaped characters (`\{`), whitespace runs, or any other single character. Formulas longer than 80 tokens are left out of this baseline so the target fits the decoder.

### Training

Training uses teacher forcing. The decoder input is `<bos>` plus the formula tokens. The target is those tokens shifted by one, ending in `<eos>`. The loss is cross-entropy with pad positions ignored.

The optimizer is AdamW with learning rate `3e-4`, a linear warmup over the first 200 steps, and gradient clipping at 1.0. The checkpoint stores the weights, vocabulary, optimizer, and the image and model settings needed to reload the network.

### Inference

`generate` encodes the image once, then appends the argmax token until `<eos>` or until `max_tokens + 1` steps. This is greedy decoding, with no beam search.

## Metrics

String exact match compares the prediction and the reference after tabs and carriage returns become spaces and repeated whitespace is collapsed. A single remaining space still counts as a mismatch.

Token exact match ignores whitespace tokens and compares the remaining token sequences. It is reported beside string exact match. It is a looser score: spaces inside `\text{...}` are not required to match. Token edit distance is the Levenshtein distance on those same tokens. The mean of that distance divided by the reference length is also reported.

## Setup

From this directory:

```bash
bash setup_venv.sh
source .venv/bin/activate
```

The script creates `.venv` and installs `requirements.txt`. Run it again to reuse the same environment.

## Run

From this directory, after activating `.venv`:

```bash
python -m im2latex_baseline.train --epochs 5 --checkpoint checkpoints/baseline.pt
python -m im2latex_baseline.evaluate --checkpoint checkpoints/baseline.pt --split validate
python -m im2latex_baseline.predict --checkpoint checkpoints/baseline.pt --image /path/to/equation.png
```

The first run crops every formula once and writes the small images to `data/cache`. Later epochs read that cache instead of decoding the full A4 pages again. On the Jupyter host the files are in `~/data/im2latex/data`. Passing `--data-root ~/data/im2latex` uses that inner folder when `im2latex_formulas.lst` is there. `IM2LATEX_DATA` overrides the path.

Measure the largest batch on the current GPU with:

```bash
python -m im2latex_baseline.probe_batch
```

`--batch-size 0` (the default) chooses the largest batch that fits in free GPU memory. That is about 670 on the 16 GB H200 slice and about 100 on the 4 GB laptop. Pass a positive `--batch-size` to override it.

`--limit N` trains on N formulas and is only for a short check. A full run uses the 57,963 training formulas at or under 80 tokens. Start that run without `--resume`. The current `checkpoints/baseline.pt` is a 128-example verification run, not a full training run.

`--max-tokens` changes the length cutoff. `--height`, `--max-width`, `--d-model`, `--layers`, and `--nhead` change the model. `--encoder pool` is Baseline A. `--encoder spatial` is Experiment B and needs its own batch-size probe, because the decoder attends to 512 visual tokens instead of 64. Evaluation reads those choices back from the checkpoint.

Baseline A at 50,000 steps is `checkpoints/full_bs1024_50k-step50000.pt`. Do not resume it into Experiment B. Probe the spatial model, then start a new checkpoint:

```bash
python -m im2latex_baseline.probe_batch --data-root ~/data/im2latex --encoder spatial
python -m im2latex_baseline.train \
  --data-root ~/data/im2latex \
  --encoder spatial \
  --checkpoint checkpoints/spatial_50k.pt \
  --max-steps 50000 \
  --batch-size 128 \
  --save-every 1000 \
  --train-log checkpoints/spatial_50k_train.log \
  --val-log checkpoints/spatial_50k_val.log
```

Replace `128` with a batch the probe accepts. The image cache from Baseline A is reused when the image size and formula list are unchanged.
