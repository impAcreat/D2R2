# D2R2

<p align="center">
  <strong>Discrete Diffusion with Regulation Reinforcement for single-cell perturbation prediction</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.15288"><img alt="arXiv 2608.15288" src="https://img.shields.io/badge/arXiv-2608.15288-b31b1b"></a>
  <a href="https://impacreat.github.io/D2R2/"><img alt="Project page" src="https://img.shields.io/badge/Project-page-0b5d63"></a>
  <img alt="AAAI 2027" src="https://img.shields.io/badge/AAAI-2027-1f4e9c">
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="License BSD-3-Clause" src="https://img.shields.io/badge/License-BSD--3--Clause-4c1">
</p>

Official implementation of **D²R²: Discrete Diffusion with Regulation
Reinforcement for Single-Cell Perturbation Prediction** (AAAI 2027).

<p align="center">
  <img src="assets/generation_demo.gif" width="760" alt="Regulation-guided generation: at each step RPM scores the masked genes, a few are selected, and MDDM fills in their expression tokens">
</p>
<p align="center"><sub>Schematic of regulation-guided generation with 16 genes and 6 steps. In the paper, D²R² generates 1,000 genes in 20 steps.</sub></p>

D2R2 predicts single-cell responses to genetic perturbations by making gene
generation order an explicit part of the model. A Masked Discrete Diffusion
Model (MDDM) generates expression tokens, while a Regulatory Policy Module
(RPM) selects which unresolved genes should be revealed next.

RPM combines two complementary signals:

- a GNN-based biological prior learned from a gene regulatory graph;
- a state- and perturbation-aware MLP optimized with GRPO.

During GRPO, MDDM remains frozen and only the adaptive policy is updated.
Rollouts share a prefix and branch once at a configurable reveal step
(`model.grpo_branch_step`, default: `5`).

<p align="center">
  <img src="assets/framework.png" width="900" alt="Overview of the D2R2 framework">
</p>
<p align="center"><sub>Overview of the D²R² framework (Figure 2 in the paper).</sub></p>

## Installation

Python 3.10 or newer and a CUDA-enabled PyTorch installation are recommended.

```bash
conda create -n d2r2 python=3.10 -y
conda activate d2r2

pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation
pip install -e . --no-deps
```

## Data and checkpoints

Set runtime locations without editing the repository:

```bash
export D2R2_PROJECT_ROOT=/path/to/D2R2
export D2R2_DATA_DIR=/path/to/data
export D2R2_LOG_DIR=/path/to/outputs
export D2R2_CHECKPOINT_DIR=/path/to/checkpoints
```

The experiment configs expect the processed Norman19 and H1 files under
`D2R2_DATA_DIR`. Datasets and model checkpoints are not distributed in this
repository.

## Train MDDM

Norman19:

```bash
d2r2-train experiment=d2r2/mddm_train
```

H1:

```bash
d2r2-train experiment=d2r2/mddm_h1_bin50_c1p4_balanced
```

## Train RPM

Train the adaptive policy with a frozen Norman19 MDDM:

```bash
export D2R2_MDDM_CHECKPOINT=/path/to/norman_mddm.ckpt
d2r2-train experiment=d2r2/rl_regu
```

For H1:

```bash
export D2R2_H1_MDDM_CHECKPOINT=/path/to/h1_mddm.ckpt
d2r2-train experiment=d2r2/rl_regu_h1
```

The branch step is 1-based and can be overridden from the command line:

```bash
d2r2-train experiment=d2r2/rl_regu model.grpo_branch_step=5
```

The biological-prior GNN is implemented under `planner/` and can be trained
with:

```bash
python -m d2r2.planner.train
```

## Evaluate

Evaluate the full Norman19 model:

```bash
export D2R2_MDDM_CHECKPOINT=/path/to/norman_mddm.ckpt
export D2R2_BIO_PRIOR_CHECKPOINT=/path/to/biological_prior.ckpt
export D2R2_ADAPTIVE_POLICY_CHECKPOINT=/path/to/adaptive_policy.ckpt

d2r2-train experiment=d2r2/rpm_eval
```

For H1:

```bash
export D2R2_H1_MDDM_CHECKPOINT=/path/to/h1_mddm.ckpt
export D2R2_H1_BIO_PRIOR_CHECKPOINT=/path/to/h1_biological_prior.ckpt
export D2R2_H1_ADAPTIVE_POLICY_CHECKPOINT=/path/to/h1_adaptive_policy.ckpt

d2r2-train experiment=d2r2/rpm_eval_h1
```

Run a generation-order control:

```bash
d2r2-train experiment=d2r2/order_ablation \
  model.generation_order=confidence_low
```

Available built-in orders are `random`, `confidence_high`, `confidence_low`,
`entropy_high`, and `entropy_low`. A fixed biological order can be evaluated
with:

```bash
d2r2-train experiment=d2r2/order_ablation \
  model.generation_order=static \
  model.generation_order_path=/path/to/order.pt
```

Switch from discrete-bin lookup to expectation readout with:

```bash
d2r2-train experiment=d2r2/rpm_eval model.readout_mode=expectation
```

## Repository layout

```text
modelcore/models/mdm_smdm.py   MDDM and generation loop
modelcore/models/rpm.py        unified regulatory policy module
modelcore/models/rl_utils.py   GRPO rollout and optimization
planner/                       biological-prior GNN
configs/experiment/d2r2/       reproducible experiment configs
scripts/                       preprocessing and evaluation utilities
tests/                         focused model tests
assets/                        README figures
```

Experiment outputs, checkpoints, resolved Hydra configs, and machine-specific
paths are intentionally excluded from the repository.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{fan2027d2r2,
  title     = {{D$^2$R$^2$}: Discrete Diffusion with Regulation Reinforcement
               for Single-Cell Perturbation Prediction},
  author    = {Fan, Ninghan and Liu, Qi and Zhu, Xunuo and Sun, Yukai and
               Chen, Luyuan and Zhou, Xuheng and Du, Yuetian and Kong, Ming and
               Zhu, Xiaojun and Liu, Jie and Zhou, Zhan and Zhu, Qiang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

This repository is released under the BSD 3-Clause License. See
[`LICENSE.txt`](LICENSE.txt) for details and third-party attribution.
