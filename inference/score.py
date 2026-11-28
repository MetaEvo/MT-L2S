"""Score a single fixed MT-L2S run; CSV column T is the incumbent after step T."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def variant_blocks(split, size):
    """Take ranges from the fixed input rows, never from the old solution rows."""
    count = 128 if split == "val" else 1000
    blocks = []
    with (ROOT / "assets/inventory.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if (r["role"], r["split"], r["n_customers"]) != ("fixed_instances", split, str(size)) or r["variant"] == "all":
                continue
            if int(r["rows"]) != count:
                raise ValueError(f"inventory: bad instance count for {r['asset_id']}")
            blocks.append((int(r["aggregate_start"]), int(r["aggregate_stop"]), r["variant"]))
    blocks.sort()
    if len(blocks) != 16 or len({v for _, _, v in blocks}) != 16:
        raise ValueError(f"inventory: expected 16 distinct variants for {split} N{size}")
    for i, (lo, hi, variant) in enumerate(blocks):
        if (lo, hi) != (i * count, (i + 1) * count):
            raise ValueError(f"inventory: invalid range [{lo},{hi}) for {variant}")
    return blocks


def paper_means(path, size, blocks):
    refs = {}
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        required = {"n_customers", "variant", "paper_hgs_cost"}
        if not all((rows.fieldnames or []).count(key) == 1 for key in required):
            raise ValueError("paper CSV requires columns: n_customers,variant,paper_hgs_cost")
        for r in rows:
            if r["n_customers"] == str(size):
                v = r["variant"]
                try:
                    p = float(r["paper_hgs_cost"])
                except (ValueError, TypeError) as e:
                    raise ValueError(f"invalid paper_hgs_cost for {v} N{size}, line {rows.line_num}") from e
                if v in refs or not np.isfinite(p) or p <= 0:
                    raise ValueError(f"duplicate or invalid paper denominator for {v} N{size}")
                refs[v] = p
    if set(refs) != {v for _, _, v in blocks}:
        raise ValueError(f"paper denominators do not match inventory variants for N{size}")
    return refs


def denominators(split, size, blocks, paper_denominators=None):
    refs = {}
    test = split == "test"
    if paper_denominators is not None and not test:
        raise ValueError("--paper-denominators is only valid for --split test")
    base = ROOT if test else ROOT / "validation-references"
    solvers = ("pyvrp",) if test else ("pyvrp", "ortools")
    for lo, hi, v in blocks:
        refs[v] = []
        for solver in solvers:
            path = base / "data" / v / split / f"{size}_sol_{solver}.npz"
            with np.load(path, allow_pickle=False) as z:
                costs = z["costs"]
                if (costs.shape != (hi - lo,) or costs.dtype.kind not in "if"
                        or not np.isfinite(costs).all() or not (costs < 0).all()):
                    raise ValueError(f"{path}: expected {hi-lo} negative finite costs")
                refs[v].append(-costs.mean(dtype=np.float64))
    names = ["local_test_pyvrp_gap_pct"] if test else ["val_pyvrp_gap_pct", "val_ortools_gap_pct"]
    if paper_denominators is not None:
        paper = paper_means(paper_denominators, size, blocks)
        for v in refs:
            refs[v].append(paper[v])
        names.append("paper_hgs_gap_pct")
    return names, refs


def match_csv(run_dir, dataset, split, size):
    suffix = f"_{dataset}_{split}_{size}_no_epoch.csv"
    matches = sorted(p for p in run_dir.glob("search_history_*.csv") if p.name.endswith(suffix) and p.is_file())
    if len(matches) != 1:
        raise ValueError(f"{run_dir}: expected one search_history CSV ending in {suffix}; found {len(matches)}: {[p.name for p in matches]}")
    return matches[0]


def csv_history(path, nrows, steps):
    # np.savetxt writes unquoted numbers. Validate even columns not used in the report.
    width = steps[-1] + 1
    selected = np.empty((nrows, len(steps)), dtype=np.float64)
    n = 0
    with path.open("rb") as f:
        for n, line in enumerate(f, 1):
            if n > nrows:
                raise ValueError(f"{path}: expected {nrows} rows; found extra row {n}")
            fields = line.split(b",")
            if len(fields) != width:
                raise ValueError(f"{path}:{n}: expected {width} columns including step 0; got {len(fields)}")
            try:
                row = np.asarray(fields, dtype=np.float64)
            except ValueError as e:
                raise ValueError(f"{path}:{n}: invalid numeric field") from e
            if not np.isfinite(row).all():
                raise ValueError(f"{path}:{n}: non-finite cost")
            selected[n - 1] = row[steps]
    if n != nrows:
        raise ValueError(f"{path}: expected {nrows} rows; got {n}")
    return selected


def archive_history(path, nrows, steps):
    hist = np.load(path, mmap_mode="r", allow_pickle=False)
    shape = (nrows, steps[-1] + 1, 3)
    if hist.shape != shape or hist.dtype.kind not in "fiu":
        raise ValueError(f"{path}: expected numeric array of shape {shape}; got {hist.shape} {hist.dtype}")
    selected = hist[:, steps, 1].astype(np.float64, copy=False)  # best feasible, not current/soft
    if not np.isfinite(selected).all():
        raise ValueError(f"{path}: non-finite selected incumbent")
    return selected


def score(run_dir, split, size, fmt, paper_denominators=None):
    steps = [2000] if split == "val" else [1000, 5000, 10000, 20000]
    blocks = variant_blocks(split, size)
    gap_names, refs = denominators(split, size, blocks, paper_denominators)
    sharded = split == "test" and size == 100
    datasets = [v for _, _, v in blocks] if sharded else ["mtvrp"]
    if fmt == "csv":
        paths = {v: match_csv(run_dir, v, split, size) for v in datasets}
        read = csv_history
    else:
        paths = {v: run_dir / f"n{size}" / v / "obj_history.npy" for v in datasets}
        read = archive_history
    if not sharded:
        aggregate = read(paths["mtvrp"], blocks[-1][1], steps)

    metrics = []
    for lo, hi, v in blocks:
        costs = read(paths[v], hi - lo, steps) if sharded else aggregate[lo:hi]
        if (costs <= 0).any():
            raise ValueError(f"{v}: selected incumbent costs must be strictly positive")
        means = costs.mean(axis=0, dtype=np.float64)
        metrics.append(np.column_stack([means] + [100 * (means / p - 1) for p in refs[v]]))
    macro = np.mean(metrics, axis=0)  # average the 16 gaps after taking each ratio
    header = ["split", "size", "step", "variant", "n_instances", "mean_cost", *gap_names]
    rows = []
    for j, step in enumerate(steps):
        for (lo, hi, v), values in zip(blocks, metrics):
            rows.append([split, size, step, v, hi - lo, *values[j]])
        rows.append([split, size, step, "macro_16_variants", blocks[-1][1], *macro[j]])
    return [header, *rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--size", required=True, type=int, choices=(50, 100))
    parser.add_argument("--run-dir", required=True, type=Path, help="exact run directory; never searches recursively")
    parser.add_argument("--format", choices=("csv", "archive-npy"), default="csv",
                        help="csv: run.py search_history files (default); archive-npy: fixed n{size}/{dataset}/obj_history.npy paths")
    parser.add_argument("--paper-denominators", type=Path,
                        help="test only: optional CSV with n_customers,variant,paper_hgs_cost (positive mean per variant); adds paper_hgs_gap_pct")
    args = parser.parse_args()
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            rows = score(args.run_dir, args.split, args.size, args.format, args.paper_denominators)
    except (ValueError, OSError, EOFError, KeyError, FloatingPointError) as e:
        parser.exit(2, f"{parser.prog}: {e}\n")
    csv.writer(sys.stdout, lineterminator="\n").writerows(rows)


if __name__ == "__main__":
    main()
