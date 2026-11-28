# Train MT-L2S from scratch

Use these recipes if you want **new** N50 or N100 checkpoints. To evaluate the supplied checkpoints instead, use the [inference guide](../inference/README.md). Run the examples from the repository root with your environment activated.

## Check a recipe without training

```bash
python -B training/prepare.py                   # both sizes; no training, GPU or output directories
python -B training/prepare.py --size 50 --commands
```

The second command prints one Bash launch command on stdout. Status messages go to stderr. The preflight parses the actual training options, loads the fixed validation set and checks that all 16 variants have 128 instances for the requested size. It rejects an existing run directory, an output path inside the repository or asset directory, or an unexpected MoSES sidecar next to the validation input. No pretrained weights or solver references are needed for this check.

## Start a run intentionally

The reference recipe uses **one CUDA GPU**, Adam and PyTorch compilation (`max-autotune`). Install the [CUDA 12.1 environment](../README.md#cuda-quickstart), select your device, and run `python -B -m scripts.check_cuda` in the launch shell. Training also requires a working compiler toolchain for TorchInductor. The training preflight hides the GPU by design and does not verify the driver.

1. In Bash, select a free device (for example, `export CUDA_VISIBLE_DEVICES=0` if GPU 0 is assigned to you).
2. Run `python -B training/prepare.py --size 50 --work-root ../training-runs --commands`. Use `--size 100` for N100. Read the printed command and check its paths before running it. The Python interpreter used to prepare the recipe is also used for training.
3. Paste that one command into the same shell **only when you want training to start**. It creates `n50/` or `n100/` under the chosen work root, redirects stdout/stderr to `train.log` there, and places checkpoints, logs and compilation caches under that run directory. Choose a work root outside the repository; an existing size directory is never reused. A fresh run has neither `--resume` nor `--load_path`.

## What the profiles reproduce

| Setting | N50 | N100 |
|---|---:|---:|
| Epoch indices (inclusive) | 0–249 | 0–400 |
| Optimizer updates | 750,000 | 1,203,000 |
| Route initialization | `random` (node-index candidate order) | `greedy` (arrival-time order) |
| Dummy-node ratio | 0.7 | 0.5 |
| `warm_up` | 0.5 | 2 |
| Gradient clipping | off | norm 1.0 |

Both [profiles](profiles.json) use seed 6666, Adam (actor `8e-5`, critic `2e-5`, per-epoch LR factor `0.985`) and PPO with clip `0.1` and discount `0.999`. Each epoch generates 10,240 fresh instances in 20 batches of 512. The four constraint flags are sampled independently, so each of the 16 variants has expected frequency 1/16, with no per-epoch quota. With 250 search steps, five-step segments and three PPO updates per segment, the budget is `20 × (250/5) × 3 = 3,000` updates per epoch. `warm_up` adds `floor(epoch / warm_up)` search steps before a batch; it does not set the learning rate.

**Validation and checkpoint selection.** After each epoch, the recipe evaluates one view for 1,000 steps on the size-specific fixed validation set (16 × 128 instances). It ranks checkpoints by mean best feasible route cost and keeps the five lowest-cost epochs plus the latest epoch (which can overlap), as well as initialization. Test instances and reference solutions do not enter training or selection. For a paper-style evaluation budget, evaluate the chosen checkpoint separately; the [evaluation preflight](../inference/prepare.py) by default verifies the original supplied weights, so a newly trained checkpoint requires an explicit change of `--load_path` in the reviewed evaluation command. Label your results accordingly.

**Historical limit.** The released N50 weights match epoch 249 of a from-scratch run. The released N100 weights match epoch 400; the surviving historical configuration resumes from epoch 399 with an original target of 500 epochs. The earlier N100 training lineage and final stopping epoch are unknown. The public recipe starts N100 from zero and stops after 401 epochs to match the checkpoint's update budget. The public fixed validation set and data stream differ from the surviving historical settings. Matching the seed and update count does not guarantee identical weights or scores.
