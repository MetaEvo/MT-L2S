<h1 align="center">Towards Foundation Search Models for Routing Problems: A Constraint-Handling Perspective</h1>

<p align="center">Jiayuan Ding* · Jieyi Bi* · Yining Ma · Zhiguang Cao · Yue-Jiao Gong</p>
<p align="center">
  <a href="https://openreview.net/forum?id=G0neqyt8zh"><img alt="Accepted at SIGKDD 2027, Research Track" src="https://img.shields.io/badge/SIGKDD_2027-Research_Track-65469C?style=flat-square"></a>
  <a href="https://openreview.net/forum?id=G0neqyt8zh"><img alt="Paper on OpenReview" src="https://img.shields.io/badge/Paper-OpenReview-286D9B?style=flat-square"></a>
  <a href="LICENSE"><img alt="Code license: MIT" src="https://img.shields.io/badge/Code_license-MIT-337555?style=flat-square"></a>
</p>

This repository contains the official PyTorch implementation of **MT-L2S**, the first Learning-to-Search (L2S) multi-task foundation solver for Vehicle Routing Problems (VRPs). To overcome the inability of L2S methods to handle complex, heterogeneous constraints across diverse routing tasks, MT-L2S enhances the L2S paradigm across three systematic perspectives:

1. **Search Space — Dimensionless Near-Feasible Region (DNFR):** Normalizes heterogeneous constraint violations into comparable node counts to define an adaptive, dimensionless boundary ($\zeta = 0.01$), guiding safe exploration across an unmasked search landscape while tracking the best feasible incumbent found so far.
2. **Search Operator — Granular Remove-and-Reinsert (R&R) Operator:** Replaces coarse multi-segment perturbations (e.g., $k$-opt) with a single-node remove-and-reinsert operator to prevent cascading constraint violations and ensure search controllability.
3. **Model Representation — Active Constraint-Impact Awareness (ACIA):** Shifts the policy from passive post-hoc reaction to proactive foresight by equipping the removal and reinsertion decoders with analytic lookahead features that anticipate objective and feasibility impacts prior to execution.

We provide pretrained checkpoints for **50 and 100 customers** ($N=50$ and $N=100$), along with the fixed validation/test datasets and classical solver reference routes (HGS-PyVRP and OR-Tools) across all **16 VRP variants**. For methodological details, please refer to our [SIGKDD 2027 Research Track paper](https://openreview.net/forum?id=G0neqyt8zh).

<details>
<summary><strong>Cite MT-L2S</strong></summary>

```bibtex
@inproceedings{ding2027mtl2s,
  title     = {Towards Foundation Search Models for Routing Problems: A Constraint-Handling Perspective},
  author    = {Ding, Jiayuan and Bi, Jieyi and Ma, Yining and Cao, Zhiguang and Gong, Yue-Jiao},
  booktitle = {SIGKDD 2027 Research Track},
  year      = {2027},
  note      = {Accepted},
  url       = {https://openreview.net/forum?id=G0neqyt8zh}
}
```

[Machine-readable citation](CITATION.cff)

</details>

## Overview

<p align="center">
  <img src="assets/mt-l2s-overview.png" width="850" alt="Overall architecture of the proposed unified L2S framework.">
</p>

*Figure 1: Overall architecture of the proposed unified L2S framework. The model iteratively refines an initial solution via an encoder together with removal and reinsertion decoders, guided by Active Constraint-Impact Awareness, the Granular Remove-and-Reinsert Operator, and the Dimensionless Near-Feasible Region. For clarity, the trajectory representation is omitted.*

<p align="center">
  <img src="assets/mt-l2s-figure-2.png" width="720" alt="Conceptual illustration of the near-feasible regions induced by the fixed threshold in NeuOpt and our adaptive threshold in MT-L2S across different problem variants.">
</p>

*Figure 2: Conceptual illustration of the near-feasible regions induced by the fixed threshold in NeuOpt and our adaptive threshold in MT-L2S across different problem variants.*

### Main Results (16 VRP Variants)

Evaluated with 5 Dynamic Data Augmentation (D2A) views and $T=20\text{k}$ rollout steps per view (starting from default greedy initialization), MT-L2S achieves the following macro-average optimality gaps relative to **HGS-PyVRP**:

| Scale | HGS-PyVRP | OR-Tools | RouteFinder | CaDA | MoSES | MT-NeuOpt ($T=20\text{k}$) | **MT-L2S ($T=1\text{k}$)** | **MT-L2S ($T=20\text{k}$)** |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **$N=50$** | 0.000% | 0.698% | 2.145% | 1.752% | 1.602% | 8.570% | 1.537% | **0.476%** |
| **$N=100$** | 0.000% | 2.444% | 3.311% | 2.936% | 2.742% | 56.646% | 5.635% | **2.238%** |

## CUDA quickstart

On Linux x86-64, use Python 3.11 and an NVIDIA driver compatible with CUDA 12.1. From the repository root, install the [pinned environment](requirements.txt) and check the GPU:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B -m scripts.check_cuda
```

The device check runs a tensor operation with **PyTorch 2.1.1+cu121**. To try the pretrained policies on the GPU, run:

```bash
python -B inference/check_gpu_e2e.py
```

The [GPU example](inference/check_gpu_e2e.py) loads both checkpoints and searches four fixed validation instances (CVRP and OVRPBLTW at each size). Each search takes 10 rollout steps across 5 D2A views. It checks that the actor ran on CUDA, then replays the final routes to verify feasibility and cost. It exits if no GPU is available.

## Supported problems

All 16 VRP variants share the base **Capacity (C)** constraint and are formed by independently activating subsets of four optional routing attributes ($\mathbb{I} = [\mathbb{I}^{O}, \mathbb{I}^{B}, \mathbb{I}^{L}, \mathbb{I}^{TW}] \in \{0,1\}^4$):

| Flag | Routing Attribute | Constraint Description |
|:---:|---|---|
| **O** | Open routes | Vehicles are not required to return to the depot after serving their last customer. |
| **B** | Backhauls | Linehaul customers ($\delta_i > 0$) must be served before backhaul customers ($\delta_i < 0$) on each route. |
| **L** | Duration limit | Total travel distance per route cannot exceed the maximum duration limit $\rho$. |
| **TW** | Time windows | Service at each node must start within its time window $[e_i, l_i]$ (waiting is permitted if arriving early). |

For example, **CVRP** corresponds to $[0, 0, 0, 0]$, whereas **OVRPBLTW** activates all four attributes $[1, 1, 1, 1]$. Each pretrained checkpoint jointly handles all 16 variants at its corresponding customer scale.

## Usage

<details>
<summary><strong>Evaluate a pretrained model</strong></summary>

To evaluate the [50-customer checkpoint](pretrained/vrp_50.pt) on the fixed validation set, first preview the command:

```bash
python -B inference/prepare.py --split val --size 50 --commands
```

This checks the files and prints a `run.py` command. Run that printed command when you want to start evaluation. For the [100-customer checkpoint](pretrained/vrp_100.pt), use `--size 100`; for the test set, use `--split test`. By default, evaluation uses greedy initialization, $M=5$ D2A views ($T_{\text{D2A}}=10$), and incumbent resets disabled for $N=50$ ($T_{\text{reset}}=0$) or set to $T_{\text{reset}}=200$ for $N=100$.

After evaluation, score the recorded search history. Replace the example directory below with the timestamped output directory from your run:

```bash
python -B inference/score.py --split val --size 50 \
  --run-dir ../mtl2s-inference-output/mtvrp_50/val_n50_YYYYMMDDTHHMMSS
```

See the [evaluation and scoring guide](inference/README.md) for the output columns and test-set examples.

</details>

<details>
<summary><strong>Train from scratch</strong></summary>

Select one available GPU, then preview the training command for your problem size:

```bash
export CUDA_VISIBLE_DEVICES=0   # use the GPU assigned to you
python -B training/prepare.py --size 50 --work-root ../training-runs --commands
```

Training starts only when you execute the command it prints. It also needs a working compiler toolchain for TorchInductor (`torch.compile`). Use `--size 100` for 100-customer instances (trained via PPO for 250 epochs at $N=50$ and 400 epochs at $N=100$ with batch size 512 and $\zeta=0.01$). The [training guide](training/README.md) describes both recipes, checkpoint selection and where logs are written.

</details>

<details>
<summary><strong>Use the datasets and solver references</strong></summary>

| Split | Instances per size | Reference routes | Search budget |
|---|---:|---|---|
| Validation | $16 \times 128 = 2,048$ | HGS-PyVRP and OR-Tools | 2,000 steps |
| Test | $16 \times 1,000 = 16,000$ | HGS-PyVRP | $T \in \{1\text{k}, 5\text{k}, 10\text{k}, 20\text{k}\}$ steps per view ($5T$ total) |

Each aggregate file concatenates the 16 variant files (generated with seed `6666`). For a strictly feasible validation reference at tolerance `1e-5`, use OR-Tools. The default test gap uses the bundled HGS-PyVRP costs; the paper’s rounded reference means are separate and are not bundled. See the [asset guide](assets/README.md) for file paths and how to read the stored routes and costs.

</details>

## Acknowledgments and license

MT-L2S builds on [NeuOpt](https://github.com/yining043/NeuOpt) by Yining Ma, Zhiguang Cao and Yeow Meng Chee ([NeurIPS 2023 paper](https://arxiv.org/abs/2310.18264)). NeuOpt credits [PDP-N2S](https://github.com/yining043/PDP-N2S) and [VRP-DACT](https://github.com/yining043/VRP-DACT) for its framework.

The [MIT License](LICENSE) covers the code contributions by Jiayuan Ding and retains Yining Ma’s copyright notice. The two checkpoints and the local validation reference solutions are also released under MIT by Jiayuan Ding. See [asset licenses and attribution](assets/README.md#provenance-and-licensing) for the RouteFinder benchmark files and the separate terms for Figures 1 and 2.