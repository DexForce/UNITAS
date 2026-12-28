# Training Guide

This guide covers policy training, resumption, optional trajectory codec training, and experiment logging for UNITAS.

## Prerequisites

Install the training dependencies and download [Florence-2-large](https://huggingface.co/microsoft/Florence-2-large) (see [Quick Start](../README.md#quick-start)):

```bash
python -m pip install -e '.[train]'
```

Download the training datasets from HuggingFace into `data/<domain>`:

| Domain | HuggingFace Dataset | Default Config |
| :--- | :--- | :--- |
| **LIBERO** | [RobbinWang123/UNITAS-LIBERO](https://huggingface.co/datasets/RobbinWang123/UNITAS-LIBERO) | [`configs/train/libero.yaml`](../configs/train/libero.yaml) |
| **RoboTwin** | [RobbinWang123/UNITAS-RoboTwin](https://huggingface.co/datasets/RobbinWang123/UNITAS-RoboTwin) | [`configs/train/robotwin.yaml`](../configs/train/robotwin.yaml) |
| **VLABench** | [RobbinWang123/UNITAS-VLABench](https://huggingface.co/datasets/RobbinWang123/UNITAS-VLABench) | [`configs/train/vlabench.yaml`](../configs/train/vlabench.yaml) |

All default configs point to `data/<domain>/manifest.json.gz` and work out of the box once downloaded.

## Policy Training

Download our pretrained all-domain trajectory codec and launch distributed training (using LIBERO as an example):

```bash
hf download RobbinWang123/Unitas config.json unitas_codec_all_domain.pt --local-dir checkpoints

torchrun --standalone --nproc_per_node=8 train.py \
  --config configs/train/libero.yaml \
  --florence-dir checkpoints/Florence-2-large \
  --codec checkpoints/unitas_codec_all_domain.pt \
  --output outputs/libero
```

To train on RoboTwin or VLABench, replace `--config` with `configs/train/robotwin.yaml` or `configs/train/vlabench.yaml`. Saved checkpoints (`checkpoint-*.pt`) can be passed directly to [`src/unitas/inference/server.py`](../src/unitas/inference/server.py) for closed-loop benchmark evaluation.

### Mixed RGB and RGB-D training

Use the [mixed-depth training command](../README.md#training-with-missing-depth) from the repository root.

The [mixed recipe](../configs/train/mixed_depth.yaml) uses all available LIBERO depth,
only RoboTwin's head-camera depth (`depth_views: [0]`), and RGB-only VLABench
(`depth_views: []`). Omit `depth_views` to use the measurements present in each episode.
Keep camera calibration and RGB for every observed view. Missing depth streams and zero
depth values provide no PE target. Scene flow requires measured depth in the primary view.

With `model.use_frustum_pe_routing: true`, each fully valid 16×16 region supervises the
router in world Fourier space. Training sums the per-view means and adds 0.1 times that
sum to the flow objective. From the first training step, each image has a 10% chance of
using the router while retaining its depth target. To delay this, set
`model.frustum_pe_route_force_warmup_epochs` above its default of 0. This setting is
independent of learning-rate warmup. The other recipes keep routing disabled.
Use `--codec` to start a routed model or `--init` / `--resume` with a routed checkpoint.
A depth-only policy checkpoint requires `model.use_frustum_pe_routing: false`.

### Hardware & Batch Size

- **Recommended setup**: **8× 80 GB GPUs** with FSDP (`strategy: fsdp`, enabled by default in all policy configs).
- **Global batch size**: We recommend an effective global batch size of **at least 256**. In the YAML config, `batch_size` is per GPU, so the global batch size is `batch_size × num_gpus × gradient_accumulation` (e.g., `32 × 8 × 1 = 256`).
- **Scaling to fewer GPUs**: When training with fewer GPUs or less GPU memory, reduce `batch_size` and increase `gradient_accumulation` accordingly to maintain a global batch size of ≥ 256.

### Configuration Options

- **Initialization modes** (`--codec` / `--init` / `--resume`):
  - `--codec`: Train a policy from scratch (randomly initialized decoder, pretrained Florence encoder, frozen trajectory codec and latent statistics).
  - `--init`: Fine-tune all model weights from an existing checkpoint with a fresh optimizer.
  - `--resume`: Resume an interrupted run, restoring model weights, optimizer state, RNG states, and data stream position.
- **Training schedule (RoboTwin)**: With the default `robotwin.yaml` config, training for 100k steps reaches approximately **80%** success rate. Continuing training while gradually lowering `decoder_lr` and `florence_lr` yields higher success rates (see [Resuming a Run](#resuming-a-run)).
- **Multi-domain training**: List multiple domains under `datasets:` in a single YAML (with optional per-source `weight:`) to jointly train one checkpoint across benchmarks.
- **Scene flow supervision**: Set `scene_flow: true` under a dataset entry to supervise dense 3D scene flow alongside actions (`scene_drop_rate: 0.99` retains ~1% of voxel-sampled points after the `max_scene_points` cap). Leave `scene_flow: false` for action-only training.
- **Validation**: Each domain reserves a deterministic ~1% validation split evaluated every `eval_every` steps (default `5000`; set `0` to disable).
- **Attention & FSDP**: `attention` selects the Florence attention backend (`auto` by default), and `decoder_attention` selects the decoder backend (`sdpa` by default; `flash_attention_2` and `auto` are also supported—keep the same backend when resuming). FSDP defaults to `fsdp_sharding_strategy: full_shard` (`shard_grad_op` is also supported).

## Resuming a Run

To continue training from a saved checkpoint (for example, extending `max_steps` or lowering learning rates):

```bash
torchrun --standalone --nproc_per_node=8 train.py \
  --config configs/train/libero.yaml \
  --florence-dir checkpoints/Florence-2-large \
  --resume outputs/libero/checkpoint-002500.pt \
  --output outputs/libero
```

- `--resume` restores AdamW moments, optimizer step, RNG states, and data stream position.
- You may increase `max_steps` and adjust `decoder_lr` / `florence_lr` in the YAML while keeping `batch_size`, `num_workers`, GPU count, `precision`, and dataset configuration unchanged.
- Specify a new `--output` directory when resuming from a non-latest checkpoint. To initialize from a model-only checkpoint (without optimizer state), use `--init` instead of `--resume`.

## Codec Training (Optional)

If you prefer to train a trajectory codec from scratch instead of using `unitas_codec_all_domain.pt`:

```bash
torchrun --standalone --nproc_per_node=8 train.py \
  --config configs/train/codec_libero.yaml \
  --florence-dir checkpoints/Florence-2-large \
  --output outputs/libero-codec
```

This trains the trajectory codec for 100,000 steps on LIBERO gripper trajectories. Pass the resulting checkpoint via `--codec outputs/libero-codec/checkpoint-100000.pt` when launching policy training.

## Logging (Weights & Biases)

Training and validation metrics are always written to `metrics.jsonl` in the output directory. To additionally log to Weights & Biases, set `wandb.project` in the YAML config or export `WANDB_PROJECT` (optional fields: `wandb.entity`, `wandb.name`, and `wandb.mode: offline`).
