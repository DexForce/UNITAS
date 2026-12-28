<div align="center">

<h1>UNITAS: A 3D-Native World Action Model for Embodied Manipulation</h1>

<p>
  <a href="https://dexforce.com/technical-report/#/unitas-wam"><img src="https://img.shields.io/badge/-Project%20Page-0A66C2?logo=googlechrome&amp;logoColor=white&amp;labelColor=555" alt="Project Page" /></a>
  <a href="https://arxiv.org/abs/2610.12099"><img src="https://img.shields.io/badge/-Paper-B31B1B?logo=arxiv&amp;logoColor=white&amp;labelColor=555" alt="Paper" /></a>
  <a href="https://huggingface.co/RobbinWang123/Unitas"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Model%20Weights-yellow" alt="Model Weights" /></a>
  <a href="https://huggingface.co/datasets?author=RobbinWang123&amp;search=UNITAS-"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Datasets-blue" alt="Datasets" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green" alt="License: Apache 2.0" /></a>
</p>

</div>

<img src="assets/overview.png" alt="UNITAS represents observations, robot actions, and scene motion in a shared 3D frame" width="100%">

## 💫 Overview

**UNITAS** is a 3D-native world action model for embodied manipulation. It unifies observations, actions, and scene dynamics within a shared metric 3D frame for each interaction, providing a common motion representation across robot embodiments and human hands.

- **Unified Physical Space**: Observations, robot actions, and scene dynamics operate in a shared metric 3D world-coordinate frame.
- **Common Motion Representation**: 3D point trajectories unify robot end-effector motion, human hand motion, and dense scene dynamics.
- **Complementary Capabilities**: Jointly supports closed-loop robot action generation and action-conditioned dense 3D scene flow prediction.
- **Strong Performance at 1.7B**: Achieves **99.8%** on LIBERO, **89.1%** on LIBERO-Plus, **56.2%** on VLABench, and **92.94% / 93.04%** on RoboTwin Clean / Randomized, while reducing Moving ADE by **35%** compared to PointWorld on RoboTwin scene prediction.

<a id="news"></a>

## 🚀 News

- **[2026-12-01]** 🎉 **Training code and datasets are now released!** You can now reproduce policy and codec training across LIBERO, RoboTwin, and VLABench. See [Datasets](#datasets) and [Training](#training) for details.
- **[In Progress]** 🔥 We released [DemoFoundry](https://robbinw.github.io/DemoFoundry-Web/), a data synthesis pipeline for generating new demonstrations from real-robot recordings. We are using it to pretrain the **next-generation UNITAS model**. Stay tuned!
- **[2026-11]** ⭐ Released [UNITAS-Mixed](https://huggingface.co/RobbinWang123/Unitas#unitas-mixed), a single checkpoint for single-arm (LIBERO, VLABench) and dual-arm (RoboTwin) manipulation as well as future 3D scene motion prediction. To our knowledge, this is the **strongest single-checkpoint result** across these benchmarks.
- **[2026-10-14]** Released [initial model checkpoints](#model-checkpoints) along with code for policy inference, [closed-loop evaluation](#policy-evaluation), and [scene flow prediction and visualization](#scene-flow).



<a id="download"></a>

## 📦 Model & Dataset Download

<a id="model-checkpoints"></a>

### Model Checkpoints

Download the desired checkpoints to `checkpoints/`:

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Use Case</th>
      <th>From Scratch</th>
      <th>Pretrained → Fine-tuned</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="https://huggingface.co/RobbinWang123/Unitas#unitas-mixed"><strong>⭐ UNITAS-Mixed</strong></a></td>
      <td>Single checkpoint for all benchmarks and scene flow prediction</td>
      <td colspan="2" align="center"><a href="https://huggingface.co/RobbinWang123/Unitas/blob/main/unitas_mixed_315314.pt">Jointly trained</a></td>
    </tr>
    <tr>
      <td><a href="https://huggingface.co/RobbinWang123/Unitas#scene-flow"><strong>UNITAS-SceneFlow</strong></a></td>
      <td>Action and scene flow prediction</td>
      <td colspan="2" align="center"><a href="https://huggingface.co/RobbinWang123/Unitas/blob/main/unitas_scene_flow.pt">Jointly trained</a></td>
    </tr>
    <tr>
      <td><a href="https://huggingface.co/RobbinWang123/Unitas#robotwin"><strong>UNITAS-RoboTwin</strong></a></td>
      <td>RoboTwin Clean / Randomized evaluation</td>
      <td align="center"><a href="https://huggingface.co/RobbinWang123/Unitas/blob/main/unitas_robotwin_scratch.pt">Checkpoint</a></td>
      <td align="center"><a href="https://huggingface.co/RobbinWang123/Unitas/blob/main/unitas_robotwin_finetuned.pt">Checkpoint</a></td>
    </tr>
    <tr>
      <td><a href="https://huggingface.co/RobbinWang123/Unitas#libero"><strong>UNITAS-LIBERO</strong></a></td>
      <td>LIBERO / LIBERO-Plus evaluation</td>
      <td align="center"><a href="https://huggingface.co/RobbinWang123/Unitas/blob/main/unitas_libero_scratch.pt">Checkpoint</a></td>
      <td align="center"><a href="https://huggingface.co/RobbinWang123/Unitas/blob/main/unitas_libero_finetuned.pt">Checkpoint</a></td>
    </tr>
    <tr>
      <td><a href="https://huggingface.co/RobbinWang123/Unitas#vlabench"><strong>UNITAS-VLABench</strong></a></td>
      <td>VLABench evaluation</td>
      <td align="center"><a href="https://huggingface.co/RobbinWang123/Unitas/blob/main/unitas_vlabench_scratch.pt">Checkpoint</a></td>
      <td align="center"><a href="https://huggingface.co/RobbinWang123/Unitas/blob/main/unitas_vlabench_finetuned.pt">Checkpoint</a></td>
    </tr>
  </tbody>
</table>

<a id="datasets"></a>

### Training Datasets

Each dataset is packaged as one HDF5 file per episode with a `manifest.json.gz` index of relative paths (RoboTwin also includes language instruction JSON files alongside the episode directories).

| Dataset | Episodes | Download Size | Data License | Training Config |
| :--- | ---: | ---: | :--- | :--- |
| [**UNITAS-LIBERO**](https://huggingface.co/datasets/RobbinWang123/UNITAS-LIBERO) | 6,500 | 27.31 GB | CC BY 4.0 | [`libero.yaml`](configs/train/libero.yaml) |
| [**UNITAS-RoboTwin**](https://huggingface.co/datasets/RobbinWang123/UNITAS-RoboTwin) | 27,500 | 576.18 GB | MIT | [`robotwin.yaml`](configs/train/robotwin.yaml) |
| [**UNITAS-VLABench**](https://huggingface.co/datasets/RobbinWang123/UNITAS-VLABench) | 5,000 | 108.40 GB | MIT | [`vlabench.yaml`](configs/train/vlabench.yaml) |

<a id="quick-start"></a>
<a id="installation"></a>

## 🛠️ Quick Start

### Installation

```bash
git clone https://github.com/DexForce/UNITAS.git
cd UNITAS

conda create -n unitas python=3.10 pip -y
conda activate unitas
python -m pip install -e .
```

To install training dependencies (`h5py`, `av`, `opencv-python-headless`, `wandb`):

```bash
python -m pip install -e '.[train]'
```

Florence can use FlashAttention 2 when the CUDA toolkit and GPU support it. The policy training configs use PyTorch SDPA for the main decoder by default. To install the optional FlashAttention backend:

```bash
python -m pip install "flash-attn>=2.6,<3" --no-build-isolation
```

Inference runs in bf16 autocast on Ampere or newer GPUs (compute capability 8.0+). On older GPUs, such as the T4 in Colab, and on CPU it runs in fp32. Pass `--precision {auto,bf16,fp32}` to `server.py` or `scene_flow/inference.py` to choose it yourself; fp32 always uses SDPA attention.

### Base VLM Encoder

Download [Florence-2-large](https://huggingface.co/microsoft/Florence-2-large) to `checkpoints/Florence-2-large`. All UNITAS checkpoints share this encoder:

```bash
python -m pip install "huggingface_hub[cli]>=0.34,<1"
hf download microsoft/Florence-2-large \
  --local-dir checkpoints/Florence-2-large \
  --exclude "*.bin"
```

<a id="scene-flow"></a>

## 🌊 Scene Flow

<img src="assets/scene_flow_demo.gif" alt="Predicted scene and gripper motion" width="100%">

Run directly from the repository root with the bundled RGB-D sample (no simulator required). [`src/unitas/scene_flow/inference.py`](src/unitas/scene_flow/inference.py) predicts gripper and dense scene trajectories, and [`src/unitas/scene_flow/visualize.py`](src/unitas/scene_flow/visualize.py) launches an interactive Viser viewer:

```bash
hf download RobbinWang123/Unitas config.json unitas_scene_flow.pt --local-dir checkpoints
python src/unitas/scene_flow/inference.py \
  --checkpoint checkpoints/unitas_scene_flow.pt \
  --florence-dir checkpoints/Florence-2-large \
  --input assets/scene_flow/observations/robotwin_7c59d8eb33_0088.npz \
  --output outputs/scene_flow.npz

python src/unitas/scene_flow/visualize.py --input outputs/scene_flow.npz --port 8080
```

Open `http://127.0.0.1:8080` to scrub the timeline, play/pause, or adjust point size. See [`docs/scene-flow.md`](docs/scene-flow.md) for all six bundled samples and custom inputs.

<a id="policy-evaluation"></a>

## 🤖 Policy Evaluation

Run the UNITAS policy server in the `unitas` environment, and install each simulator with its assets in a separate environment following its official repository. The server keeps one episode history. For parallel rollouts, start a separate server on a different port for each client.

| Benchmark | Official Installation | UNITAS Evaluation |
| :--- | :--- | :--- |
| **LIBERO** | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO#readme) | [Guide](docs/libero.md) |
| **LIBERO-Plus** | [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus#readme) | [Guide](docs/libero.md#libero-plus) |
| **RoboTwin** | [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin#readme) | [Guide](docs/robotwin.md) |
| **VLABench** | [VLABench](https://github.com/OpenMOSS/VLABench#readme) | [Guide](docs/vlabench.md) |

<a id="training"></a>

## ⚙️ Training

After completing [Installation](#installation), download a dataset and the trajectory codec from the repository root (using LIBERO as an example):

```bash
python -m pip install -e '.[train]'
hf download RobbinWang123/UNITAS-LIBERO --repo-type dataset --local-dir data/libero
hf download RobbinWang123/Unitas config.json unitas_codec_all_domain.pt --local-dir checkpoints
```

The training configs under [`configs/train/`](configs/train) already point to `data/<domain>/manifest.json.gz` with FSDP enabled by default. Launch distributed training on 8 GPUs:

```bash
torchrun --standalone --nproc_per_node=8 train.py \
  --config configs/train/libero.yaml \
  --florence-dir checkpoints/Florence-2-large \
  --codec checkpoints/unitas_codec_all_domain.pt \
  --output outputs/libero
```

- **Recommended Hardware**: 8× 80 GB GPUs with FSDP (`strategy: fsdp`) and an effective global batch size of **≥ 256** (e.g., `batch_size: 32` per GPU × 8 GPUs; use `gradient_accumulation` when training on fewer GPUs).
- **Initialization**: The policy decoder starts from random weights, Florence loads its pretrained weights, and `--codec` loads the frozen trajectory codec and latent statistics.
- **Scene Flow Supervision**: Example configs train on actions by default; set `scene_flow: true` in the dataset config to add scene flow supervision.
- **Full Guide**: See [`docs/training.md`](docs/training.md) for codec training, multi-domain configs, validation, resumption, and W&B logging.

### Training with Missing Depth

Use [`mixed_depth.yaml`](configs/train/mixed_depth.yaml) when some or all training views lack depth, or when you train on RGB-D and run inference with RGB only. Keep only the datasets you use in the config.

```bash
torchrun --standalone --nproc_per_node=8 train.py \
  --config configs/train/mixed_depth.yaml \
  --florence-dir checkpoints/Florence-2-large \
  --codec checkpoints/unitas_codec_all_domain.pt \
  --output outputs/mixed_depth
```

Set `model.frustum_pe_route_force_prob` to control how often each RGB-D view uses the RGB-only route during training. The default is `0.1` (10%). Set it to `0.5` for 50%. Views without depth always use the router.

<a id="license"></a>

## 📄 License

The UNITAS codebase is licensed under [Apache-2.0](LICENSE). Please refer to the [dataset cards](#datasets) and [model card](https://huggingface.co/RobbinWang123/Unitas) for the license terms governing the released datasets and model weights.

<a id="citation"></a>

## 📝 Citation

If you find UNITAS useful in your research, please consider citing:

```bibtex
@misc{wang2026unitas3dnativeworldaction,
  title={UNITAS: A 3D-Native World Action Model for Embodied Manipulation},
  author={Ruixiang Wang and Yongyi Su and Wenlve Zhou and Bo Yue and Hengyan Liu and Dekun Lu and Yuxin Tian and Yihan Fang and Zerui Wu and Xing Hu and Jietao Chen and Yong Guo and Ziyan He and Junbin Yuan and Guiliang Liu and Xiaofen Xing and Kui Jia},
  year={2026},
  eprint={2610.12099},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2610.12099},
}
```
