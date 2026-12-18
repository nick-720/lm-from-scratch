# Language Model from Scratch

A small GPT-style language model built from the ground up, from a byte-level BPE tokenizer to a Transformer that writes short stories. Everything here is implemented by hand in PyTorch, without `nn.Linear`, `nn.Embedding`, PyTorch's built-in optimizers, or any pretrained components.

Project built to develop an understanding of language models at a deeper level: data-curation, data pipeline, python functions, maths, tensors, resource allocation, and scripting to tie it all together. 

---

## Sample output

From the final model (40k steps, validation loss 1.46), prompt `"Once upon a time"`, temperature 0.3, top-p 0.9:

> Once upon a time, there was a little girl named Lucy. She loved to play with her toys and have fun with her friends. One day, Lucy found a big box in her room. She was very excited and wanted to see what was inside.
>
> Lucy tried to open the box, but it was too hard. She asked her big brother, Tom, to help her. Tom was strong and could open the box. They both tried and tried, but the box did not open. They were sad because they could not open it.
>
> Then, Lucy had an idea. She said, "Let's ask our friend, the wise owl, for help." The wise owl agreed, and they went to the wise owl. The owl told them, "I can help you open the box." Lucy and Tom were happy. They opened the box and found a big, shiny key. They learned that when you help others, you can make them happy too.

---

## What I built

**Tokenizer**
- Byte-level BPE trainer: GPT-2 regex pre-tokenization, special-token handling, deterministic tie-breaking
- `Tokenizer` class with `encode`, `decode`, and a streaming `encode_iterable`
- Trained a 10,000-token vocabulary on TinyStories
- Trained a 32,000-token vocabulary on OpenWebText

**Model** (decoder-only Transformer, pre-norm)
- `Linear` and `Embedding` layers with custom initialization
- RMSNorm, SwiGLU feed-forward, rotary position embeddings (RoPE)
- Causal multi-head self-attention with numerically stable softmax
- Full `TransformerLM`
- Switchable variants for ablations: no norm / post-norm, no RoPE (NoPE), plain SiLU feed-forward

**Training**
- Cross-entropy loss (stable log-sum-exp form)
- AdamW optimizer, cosine learning-rate schedule with linear warmup, global gradient clipping
- Memory-mapped data loader, checkpointing (model, optimizer state, step)
- Training script with CLI config, periodic validation, TensorBoard logging, and throughput timing
- Optional TF32 and `torch.compile` speedups

**Generation**
- Autoregressive decoding with temperature scaling and top-p (nucleus) sampling

---

## Model configuration

| Setting | Value |
|---|---|
| Parameters | ~22.7M (TinyStories), ~45.2M (OpenWebText) |
| Layers | 4 |
| Model dimension (`d_model`) | 512 |
| Attention heads | 16 |
| Feed-forward dimension (`d_ff`) | 1344 |
| Context length | 256 |
| Vocabulary size | 10,000 (TinyStories), 32,000 (OpenWebText) |
| RoPE θ | 10,000 |

The OpenWebText model is the same architecture; the larger vocabulary roughly doubles the parameter count through the embedding table and LM head.

---

## Results

All runs trained on a laptop RTX 4090 (16 GB), batch size 32.

### TinyStories

| Run | Steps | Tokens | LR | Val loss | Perplexity | Time |
|---|---|---|---|---|---|---|
| Smoke test | 200 | 1.6M | 3e-4 | 3.56 | ~35 | <1 min |
| Low-resource | 5,000 | 41M | 3e-4 | 1.91 | ~6.7 | 25 min |
| Full | 40,000 | 328M | 3e-4 | 1.46 | ~4.3 | 1.4 h |
| Full, tuned LR | 40,000 | 328M | 1e-3 | **1.41** | ~4.1 | 1.3 h |

![Validation loss](assets/valid_loss_40k.png)

**How output quality changed with training:**
- **200 steps:** right shape, broken grammar, mismatched names and pronouns ("a little girl named Tim... He...")
- **5,000 steps:** grammatical sentences, consistent characters, weak logic across sentences
- **40,000 steps:** coherent stories with a beginning, middle, and moral

### Throughput

| Setup | Tokens/sec | Speedup |
|---|---|---|
| Baseline (float32) | 32,807 | 1.0× |
| TF32 matmuls | 40,722 | 1.24× |
| TF32 + `torch.compile` | 64,589 | **1.97×** |

---

## Experiments

Sweeps and ablations ran for 5,000 steps (41M tokens) on TinyStories unless noted. Full details are in [`experiment_log.md`](experiment_log.md).

### Learning-rate sweep

Nine log-spaced learning rates from 1e-4 to 1e-1. Best: **1e-3** (val 1.662), with 1.7e-3 close behind (1.672). From 3e-3 upward, loss got worse; 1e-2 plateaued, and 1e-1 diverged. Rerunning 1e-3 for the full 40k steps improved the final loss from 1.46 to 1.41.

![Learning-rate sweep](assets/valid_loss_curve_lr_zoomed.png)

### Batch-size sweep

Fixed token budget (41M tokens), so smaller batches took more steps; warmup and eval intervals scaled with step count. The learning rate stayed at 1e-3 for all batch sizes.

| Batch size | Val loss | Time |
|---|---|---|
| 1 | 2.391 | 65 min |
| 8 | 1.797 | 15 min |
| 32 | **1.662** | ~10 min |
| 64 | 1.780 | 11 min |
| 128 | 1.780 | 28 min |

Batch 1 suffered from noisy gradients at an LR tuned for batch 32. Batch 128 filled the GPU's 16 GB and spilled into system memory, which slowed it down.

![Batch-size sweep](assets/batchsize_comparison.png)

### Ablations

Each removes or swaps one component of the baseline (pre-norm, RoPE, SwiGLU), at LR 1e-3.

| Variant | Val loss | Gap vs baseline |
|---|---|---|
| Baseline | 1.662 | — |
| No RMSNorm | 1.673 | +0.011 |
| Post-norm | 1.701 | +0.039 |
| SiLU feed-forward (`d_ff` 2048, matched params) | 1.713 | +0.051 |
| No positional embeddings (NoPE) | 1.764 | +0.102 |

- **No RMSNorm:** nearly matched the baseline at 1e-3, but diverged to NaN at 3e-3. The norms buy a stability margin more than a lower loss.
- **NoPE:** the biggest loss. The model can still recover rough position information through the causal mask, but more slowly and less precisely than with RoPE.
- **SiLU vs SwiGLU:** with parameter counts matched, the gate gives a small but consistent gain.

### OpenWebText

Same architecture and training setup as the best TinyStories run (40k steps, LR 1e-3), with the 32k tokenizer.

| Dataset | Val loss | Time |
|---|---|---|
| TinyStories | 1.41 | 1.3 h |
| OpenWebText | 4.18 | 2.5 h |

![TinyStories vs OpenWebText](assets/40k_comp.png)

OWT's loss is much higher mainly because web text is far more diverse and harder to predict. Per-token losses also aren't strictly comparable across different tokenizers. The curve was still falling at 40k steps: by the Chinchilla rule of thumb (~20 tokens per parameter), this model would want ~110k steps.

Sample, prompt `"The city council voted on Tuesday to"`, temperature 0.8, top-p 0.9:

> The city council voted on Tuesday to create a new plan, and the council voted on Wednesday to allow the city council to vote on a new plan in the wake of the construction of a new projects.
>
> As the deadline for the general election, the city council voted on Tuesday to allow the city to adopt a new plan to build an infrastructure project in the city to expand the city to a more "technology and social transformations" to replace the existing park space.

The output has the form of news writing (quotes, figures, place names) and mostly grammatical sentences, but no meaning across sentences, and longer samples fall into repetitive loops.

---

## Usage

Requires [uv](https://github.com/astral-sh/uv).

```bash
# Run the tests
uv run pytest

# Train (TinyStories, best settings)
uv run python scripts/train.py --total_steps 40000 --warmup_steps 2000 --max_lr 1e-3 --TF32 --compile \
  --checkpoint_interval 1000 --checkpoint_path ./checkpoints/ts_full.pt --log_dir ./runs/ts_full

# Train (OpenWebText)
uv run python scripts/train.py --train_path ./data/owt_train.bin --valid_path ./data/owt_valid.bin \
  --vocab_size 32000 --total_steps 40000 --warmup_steps 2000 --max_lr 1e-3 --TF32 --compile \
  --checkpoint_interval 1000 --checkpoint_path ./checkpoints/owt_40k.pt --log_dir ./runs/owt_40k

# Ablations (add one to a train command)
#   --norm none | post     remove RMSNorm, or use post-norm
#   --no_rope              no positional embeddings (NoPE)
#   --ffn silu --d_ff 2048 plain SiLU feed-forward, parameter-matched

# Generate
uv run python scripts/generate.py --checkpoint_path ./checkpoints/ts_full.pt \
  --prompt "Once upon a time" --temperature 0.8 --top_p 0.9
uv run python scripts/generate.py --dataset OWT --checkpoint_path ./checkpoints/owt_40k.pt \
  --prompt "The city council voted on Tuesday to"

# Plot runs
uv run python scripts/plot_runs.py

# Watch training curves
uv run tensorboard --logdir runs
```

### Getting the data 

``` sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```
### Encode the data

The trained tokenizers (TinyStories 10k, OpenWebText 32k) are included in `tokenizers/`, so there's no need to retrain them. Encode the text into token IDs:

```sh
uv run python scripts/encode_datasets.py
```

This writes `uint16` token arrays to `data/` (`tinystories_train.bin`, `tinystories_valid.bin`, `owt_train.bin`, `owt_valid.bin`). The OpenWebText files take much longer to encode than TinyStories.

---

## Project structure

```
cs336_basics/
  train_bpe.py       # BPE tokenizer training
  tokenizer.py       # encode / decode
  model.py           # Transformer components, ablation variants, TransformerLM
  nn_utils.py        # cross-entropy, gradient clipping
  optimizer.py       # AdamW, cosine schedule
  data.py            # data loader
  checkpointing.py   # save / load checkpoints
  generation.py      # temperature + top-p decoding
scripts/
  train.py           # training loop
  generate.py        # text generation from a checkpoint
  encode_datasets.py # encode a dataset
  plot_runs.py       # validation-loss plots from TensorBoard logs
assets/              # plots
experiment_log.md    # every run: config, results, what I learned
```

---

## What's next

CS336 Assignment 2 (systems): profiling, FlashAttention-2 in Triton, and distributed training.

---

## Acknowledgments

Thank you to Stanford CS336 for the test suite, and scaffolding from https://github.com/stanford-cs336/assignment1-basics. All implementation code in `cs336_basics/` and `scripts/` is my own.