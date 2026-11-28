# Weights, instances and solver references

All paths in [inventory.csv](inventory.csv) are relative to the repository root. Each of its 168 rows identifies a supplied file and gives its size in bytes. No download or sibling research checkout is required.

| Files | Example | Coverage |
|---|---|---|
| 2 pretrained checkpoints | [N50](../pretrained/vrp_50.pt) · [N100](../pretrained/vrp_100.pt) | Epoch 249 and 400 respectively, zero-based |
| 34 fixed test inputs | [CVRP50](../data/cvrp/test/50.npz) | Two sizes × (16 variants + 1 aggregate); 1,000 instances per variant |
| 34 fixed validation inputs | [CVRP50](../data/cvrp/val/50.npz) | Two sizes × (16 variants + 1 aggregate); 128 instances per variant |
| 34 PyVRP test reference files | [CVRP50](../data/cvrp/test/50_sol_pyvrp.npz) | Same layout and order as the test inputs |
| 64 validation reference files | [CVRP50 PyVRP](../validation-references/data/cvrp/val/50_sol_pyvrp.npz) · [CVRP50 OR-Tools](../validation-references/data/cvrp/val/50_sol_ortools.npz) | Two solvers × two sizes × 16 variants; 128 routes per file |

Use `data/mtvrp/{test,val}/{50,100}.npz` for the aggregate inputs. Inventory offsets are zero-based half-open ranges into the corresponding aggregate for that split and size. Shards and aggregates must not be counted as separate instances. Test and validation are distinct. Validation references live under `validation-references/data/` and are listed in the inventory by solver, size and variant.

## Reading the reference costs

Load NPZ files using `numpy.load(path, allow_pickle=False)`. `actions[i]` is the stored route for row `i`; `-costs[i]` is the positive reference cost. These solvers provide heuristic baselines, not proven optima. Compare model and reference means within each variant, then average the 16 percentage gaps equally. Do not compare individual validation rows with test routes or mix the two validation solvers into an unlabeled gap.

On the original floating-point validation inputs, all 4,096 OR-Tools solutions passed replay at tolerance `1e-5`. Of the 4,096 PyVRP validation solutions, 211 had small distance or time-window violations at that tolerance (45 N50, 166 N100). Both sets are supplied unchanged. Use OR-Tools for a strictly feasible validation comparator at this tolerance. Local PyVRP test reference means can differ from the rounded numbers used in the paper; the supplied test references and the paper's table are distinct baselines.

## Provenance and licensing

- **MT-L2S checkpoints and validation solutions.** Copyright (c) 2026 Jiayuan Ding. The [MIT License](../LICENSE) applies to both pretrained checkpoints and the 64 local validation reference files (32 PyVRP and 32 OR-Tools). For this grant, the two checkpoints and these reference files are the licensed materials. The validation solutions are separate from RouteFinder’s published solver outputs.
- **RouteFinder benchmark data.** The 34 test inputs, 34 validation inputs and 34 PyVRP test reference files contain data distributed under MIT in the [RouteFinder dataset](https://huggingface.co/datasets/ai4co/routefinder/tree/41de412c263fa24b3b232e5f2d9196571c823399). The per-variant input arrays match the upstream data; their NPZ containers were repackaged. The per-variant PyVRP test solutions are unchanged. MT-L2S assembled the six aggregate files. Keep the [AI4CO copyright and MIT notice](../licenses/RouteFinder-MIT.txt) with redistributions. When using the benchmark, please cite [Berto et al., RouteFinder, TMLR 2025](https://openreview.net/forum?id=QzGLoaOPiY).
- **Paper figures.** [Figure 1](mt-l2s-overview.png) and [Figure 2](mt-l2s-figure-2.png) are original illustrations by the authors of the [MT-L2S paper](https://openreview.net/forum?id=G0neqyt8zh), cropped from the submitted manuscript. The authors permit their display on the MT-L2S project’s GitHub homepage and distribution in the project ZIP. The MIT licenses above do not cover these figures; no separate license for independent reuse is granted here.
