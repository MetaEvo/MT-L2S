<h1 align="center">Towards Foundation Search Models for Routing Problems: A Constraint-Handling Perspective</h1>

<p align="center">Jiayuan Ding · Jieyi Bi · Yining Ma · Zhiguang Cao · Yue-Jiao Gong</p>
<p align="center">
  <a href="https://openreview.net/forum?id=G0neqyt8zh"><img alt="Accepted at SIGKDD 2027, Research Track" src="https://img.shields.io/badge/SIGKDD_2027-Research_Track-65469C?style=flat-square"></a>
  <a href="https://openreview.net/forum?id=G0neqyt8zh"><img alt="Paper on OpenReview" src="https://img.shields.io/badge/Paper-OpenReview-286D9B?style=flat-square"></a>
  <a href="LICENSE"><img alt="Code license: MIT" src="https://img.shields.io/badge/Code_license-MIT-337555?style=flat-square"></a>
</p>

This repository contains the PyTorch implementation of **MT-L2S**, a learned search policy for 16 vehicle routing variants. Given a set of routes, the policy chooses one customer to remove and where to reinsert it. It uses lookahead features to estimate how each move will affect the constraints, and can search just beyond the feasible region while keeping the best feasible solution found so far.

We provide pretrained checkpoints for **50 and 100 customers**, along with the fixed datasets and solver reference routes used to evaluate them. For the method, see our [SIGKDD 2027 Research Track paper](https://openreview.net/forum?id=G0neqyt8zh).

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
  <img src="assets/mt-l2s-overview.png" width="850" alt="The encoder represents the current routes. The removal and reinsertion decoders use the predicted impact on constraints to update a route. The near-feasible region expresses different constraint violations in comparable node counts.">
</p>

*Figure 1 from the submitted paper.* The removal decoder selects a customer; the reinsertion decoder chooses its new predecessor. The lower panel shows the features each decoder uses to anticipate how its choice will affect the constraints.

<p align="center">
  <img src="assets/mt-l2s-figure-2.png" width="720" alt="As constraints accumulate from CVRP to VRPBLTW, the blue feasible region shrinks. NeuOpt’s fixed threshold leaves a broad orange band, while MT-L2S’s adaptive threshold keeps the purple band close to the feasible boundary.">
</p>

*Figure 2: Conceptual illustration of the near-feasible regions induced by the fixed threshold in NeuOpt and our adaptive threshold in MT-L2S across different problem variants.*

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

The [GPU example](inference/check_gpu_e2e.py) loads both checkpoints and searches four fixed validation instances (CVRP and OVRPBLTW at each size). Each search takes ten steps with five views. It checks that the actor ran on CUDA, then replays the final routes to verify feasibility and cost. It exits if no GPU is available.

## Supported problems

All 16 variants share a vehicle capacity constraint. Four optional constraints distinguish them:

| Flag | What changes in the route |
|:---:|---|
| **O** · Open routes | A vehicle can finish at its last customer without returning to the depot. |
| **B** · Backhauls | On each route, deliveries precede pickups. |
| **L** · Length limit | Each route has a maximum travel distance. |
| **TW** · Time windows | Service must start within each customer's time window. |

For example, **CVRP** has none of the four options; **OVRPBLTW** has all four. Each checkpoint covers all 16 variants at its problem size.

## Usage

<details>
<summary><strong>Evaluate a pretrained model</strong></summary>

To evaluate the [50-customer checkpoint](pretrained/vrp_50.pt) on the fixed validation set, first preview the command:

```bash
python -B inference/prepare.py --split val --size 50 --commands
```

This checks the files and prints a `run.py` command. Run that printed command when you want to start evaluation. For the [100-customer checkpoint](pretrained/vrp_100.pt), use `--size 100`; for the test set, use `--split test`.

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

Training starts only when you execute the command it prints. It also needs a working compiler toolchain for TorchInductor. Use `--size 100` for 100-customer instances. The [training guide](training/README.md) describes both recipes, checkpoint selection and where logs are written.

</details>

<details>
<summary><strong>Use the datasets and solver references</strong></summary>

| Split | Instances per size | Reference routes | Search budget |
|---|---:|---|---|
| Validation | 16 × 128 = 2,048 | PyVRP and OR-Tools | 2,000 steps |
| Test | 16 × 1,000 = 16,000 | PyVRP | 1k, 5k, 10k and 20k steps from the same five-view run |

Each aggregate file concatenates the 16 variant files. For a strictly feasible validation reference at tolerance `1e-5`, use OR-Tools. The default test gap uses the bundled PyVRP costs; the paper’s rounded reference means are separate and are not bundled. See the [asset guide](assets/README.md) for file paths and how to read the stored routes and costs.

</details>

## Acknowledgments and license

MT-L2S builds on [NeuOpt](https://github.com/yining043/NeuOpt) by Yining Ma, Zhiguang Cao and Yeow Meng Chee ([NeurIPS 2023 paper](https://arxiv.org/abs/2310.18264)). NeuOpt credits [PDP-N2S](https://github.com/yining043/PDP-N2S) and [VRP-DACT](https://github.com/yining043/VRP-DACT) for its framework.

The [MIT License](LICENSE) covers the code contributions by Jiayuan Ding and retains Yining Ma’s copyright notice. The two checkpoints and the local validation reference solutions are also released under MIT by Jiayuan Ding. See [asset licenses and attribution](assets/README.md#provenance-and-licensing) for the RouteFinder benchmark files and the separate terms for Figures 1 and 2.
