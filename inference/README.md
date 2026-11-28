# Evaluate the pretrained MT-L2S policies

Open a terminal in the repository root: `ls inference/prepare.py run.py` should show both files. Use a POSIX shell such as Bash and activate the Python environment you intend to use. Checking assets and scoring existing results require only Python and NumPy. For policy evaluation, install the [CUDA-enabled PyTorch environment](../README.md#cuda-quickstart) and run `python -B -m scripts.check_cuda` with the same visible device you plan to use.

## 1. Check the files before running a model

```bash
python -B inference/prepare.py
```

Expect four `OK release ...` lines, one for each split and size. [The preflight](prepare.py) checks that the checkpoint file exists, compares each variant's input rows with the corresponding slice of the aggregate file, checks the solver references, and validates the generated arguments against the evaluation CLI. It does not load a model, test a GPU or create a run directory. If a file is missing or rows do not match, stop and check the reported path against the [asset inventory](../assets/inventory.csv).

### Try the policy before a full evaluation

```bash
python -B inference/check_gpu_e2e.py
```

The [GPU example](check_gpu_e2e.py) strictly loads the N50 and N100 actors. For each size it reads the first CVRP and OVRPBLTW validation instances and runs ten search steps with five views. It checks a forward pass on the selected GPU, replays each view’s final incumbent in the original coordinates and compares the lowest replayed cost with the model’s best feasible cost. It does not train or fall back to CPU. These four examples check the inference path; use a full evaluation to measure benchmark performance.

## 2. Choose one full evaluation

`N` is the number of customers per instance. Each of the four [profiles](profiles.json) starts from a greedy solution and samples remove-and-reinsert moves with five views, seed `6666`, decoder context, `k=2`, `stall_limit=10` and `zeta=0.01`.

| Split and size | Input files and rows | Batch size | Dummy rate / best reset limit | Steps to score |
|---|---|---:|---|---|
| Validation N50 | 1 aggregate, 16 × 128 = 2,048 | 2,048 | 0.7 / off | 2,000 |
| Validation N100 | 1 aggregate, 16 × 128 = 2,048 | 2,048 | 0.5 / 200 | 2,000 |
| Test N50 | 1 aggregate, 16 × 1,000 = 16,000 | 1,000 | 0.7 / off | 1,000; 5,000; 10,000; 20,000 |
| Test N100 | 16 variant files, 1,000 each | 1,000 | 0.5 / 200 | 1,000; 5,000; 10,000; 20,000 |

Each test instance runs to step 20,000 once; all four readings come from that trajectory. Evaluation resets the seed at the start of **each input file**. The N50 test shares one random stream across 16 batches; the N100 test restarts it for each variant within the same invocation. Changing the input grouping or batch size can change the sampled moves. The public commands run PyTorch in eager mode. The historical paper test used a compiled search path, so even with the same weights and seed, costs, trajectories and timings can differ.

Preview one command (here, validation N50):

```bash
python -B inference/prepare.py --split val --size 50 --commands
```

**This only prints the command.** The `OK` message goes to stderr; the single shell-quoted `python -B ...run.py ...` line goes to stdout. Omitting the split and size with `--commands` prints all four. To start one evaluation, check the printed `--load_path`, `--val_dataset`, `--T_max` and `--log_dir`. When ready, copy just that `run.py` line into the same terminal and press Enter. Do not pipe the preview into a shell. Full runs use CUDA if available and otherwise fall back to CPU.

The default log root is `../mtl2s-inference-output`; use `--log-root /path/to/results` **on the preview command** to change it. Choose a writable directory outside both the repository and the asset root. After evaluation, look for `Search history saved to ...` in the terminal. Its parent directory is the `--run-dir` for scoring. For the example above, list the candidates with `ls -d ../mtl2s-inference-output/mtvrp_50/val_n50_*`. The final directory name includes the start timestamp, e.g. `val_n50_YYYYMMDDTHHMMSS`.

## 3. Score a completed run

[The scorer](score.py) reads existing histories and prints a summary CSV to stdout. It never launches inference. Replace the example paths with your actual directories.

**CSV from the public runner:** pass the one timestamped directory containing the history files, rather than the log root. CSV is the default format.

```bash
python -B inference/score.py --split val --size 50 \
  --run-dir ../mtl2s-inference-output/mtvrp_50/val_n50_YYYYMMDDTHHMMSS
```

**Existing NumPy archive:** use this only if you already have the history arrays. They are not bundled, and the public runner generates CSV. Pass the directory *above* `n50/` or `n100/`:

```bash
python -B inference/score.py --split test --size 100 --format archive-npy \
  --run-dir /path/to/one-archive-run
```

The scorer looks for `n100/<variant>/obj_history.npy` for all 16 N100 test variants. The other three profiles use `n<size>/mtvrp/obj_history.npy`. Arrays must have shape `(rows, steps + 1, 3)` with the profile's full row and step counts. The scorer reads `[:, step, 1]`, the best feasible cost.

### Read the gap columns

For each variant and step, `mean_cost` averages the best feasible model costs across that variant's instances. A gap is `100 × (mean_cost / reference_mean − 1)`; positive means the model's routes cost more. For a bundled solver reference, `reference_mean` is the mean of its **negated** stored costs. The `macro_16_variants` row averages the 16 variant gaps equally, after computing each ratio. The report has 17 data rows per step (17 for validation; 68 for test).

| Split | Default gap columns | Reference |
|---|---|---|
| Validation | `val_pyvrp_gap_pct`, `val_ortools_gap_pct` | Separate, row-matched PyVRP and OR-Tools references; see the [feasibility notes](../assets/README.md#reading-the-reference-costs). |
| Test | `local_test_pyvrp_gap_pct` | PyVRP means from the supplied test solutions. These can differ from the paper's rounded HGS means. |

To add `paper_hgs_gap_pct` **alongside** the local test column, supply your own denominator table. The paper table is not included. For example, with completed N50 test CSV histories:

```bash
python -B inference/score.py --split test --size 50 --run-dir /path/to/one-test-run \
  --paper-denominators /path/to/your-paper-means.csv
```

The table must contain the header columns `n_customers,variant,paper_hgs_cost`. For the selected size (`50` or `100`), include exactly one row per [inventory variant](../assets/inventory.csv), using its exact name (e.g. `cvrp`), with a finite, positive paper mean. Do not add an `all` row for that size. `--paper-denominators` applies only to test results; omitting it never substitutes a paper value for the local reference.

### Check the history files and disk space

- The runner writes headerless `search_history_..._no_epoch.csv` files even with `--no_saving --no_tb`. One row is one input instance in the original order. Column 0 is the greedy initial cost; zero-based column `t` is the lowest feasible cost found across the five views by step `t`.
- Each validation run must have one file of **2,048 × 2,001** values. Test N50 needs one file of **16,000 × 20,001**; test N100 needs **16 files of 1,000 × 20,001** together in the same run directory. A full test writes about **8 GB** of text CSV per size (decimal), plus memory for the search and history tensors. Check free space before starting.
- If `run.py` prints `Skipping dataset`, it can still exit normally. Check for all expected files and rows. The scorer searches only the specified directory for CSVs and requires exactly one match per expected dataset; a parent directory, mixed runs or incomplete files can fail. Keep the original filenames and row order. A wrong width, malformed or non-finite CSV value, or nonpositive selected cost also fails scoring; correct the input before interpreting a gap.
