"""Validate the two from-scratch training recipes offline; --commands only prints Bash."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
import json
import math
import os
from pathlib import Path
import shlex
import sys

# get_options() queries visible devices. Hide them before importing PyTorch.
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from options import get_options
from problems.problem_vrp import VRP
from utils.datasets import make_validation_dataset


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def prepare(n, cfg, inventory, assets, work):
    cwd = work / f'n{n}'
    require(not (cwd.exists() or cwd.is_symlink()), f'choose a fresh work root: {cwd} already exists')
    require(not any(cwd.is_relative_to(p) for p in (assets, ROOT)),
            f'training output must be outside the source and asset directories: {cwd}')
    row = inventory[f'D-{n}-val-all']
    dataset = assets / row['source_relpath']
    require(dataset == assets / f'data/mtvrp/val/{n}.npz', f'wrong fixed validation path: {dataset}')
    require(dataset.is_file(), f'missing fixed validation input: {dataset}')
    # The native loader opens this optional neighbor even for random/greedy initialization.
    require(not dataset.with_name(f'{n}_sol_moses.npz').exists(), 'unexpected auto-loaded MoSES sidecar alongside the aggregate validation input')
    params = {**cfg['common'], **cfg['sizes'][str(n)], 'val_dataset': str(dataset), 'run_name': f'scratch_n{n}',
              'output_dir': str(cwd/'checkpoints'), 'log_dir': str(cwd/'logs')}
    args = []
    for k, v in params.items():
        if v is True:
            args.append('--'+k)
        else:
            args += ['--'+k, str(v)]
    o = get_options(args)  # Same parser and post-processing as run.py; no agent/model/optimizer construction.
    require(not o.use_cuda and o.world_size == 0 and not o.distributed, 'GPU must be hidden during preflight')
    require(not o.eval_only and o.load_path is None and o.resume is None and not o.no_saving and o.epoch_start == 0,
            'expected from-scratch training with checkpoint saving enabled')
    require(o.graph_size == n and o.problem == 'vrp' and o.method == 'remove_reinsert' and o.optimizer == 'adam' and o.no_DDP,
            'unexpected training branch, sampler, move, optimizer or device policy')
    require(o.decoder_context and not any((o.wo_RNN, o.wo_feature1, o.wo_feature3, o.greedy_sampling,
            o.mask_tw, o.mask_b, o.mask_l, o.mask_c, o.mask_hard_infeasible, o.mask_nearby_routes,
            o.soft_infeasible_threshold_union, o.insertion_cost_bias, o.wandb, o.record)), 'unexpected architecture, policy, mask or logging options')
    require(o.epoch_end == {50: 250, 100: 401}[n] and o.epoch_size % o.batch_size == o.T_train % o.n_step == 0,
            'wrong stopping epoch or non-integral PPO minibatches')
    require(o.val_dataset == [str(dataset)] and o.val_size == int(row['rows']) == 2048 and o.val_batch_size == 128,
            'fixed-val path, size or minibatch mismatch')
    require(all(Path(p).resolve().is_relative_to(cwd) for p in (o.save_dir, o.log_dir)), 'unsafe save/log path')
    with redirect_stdout(sys.stderr):
        heldout = make_validation_dataset(VRP, o, o.val_dataset[0])
    require(len(heldout) == o.val_size, 'release loader returned a partial validation set')
    counts = Counter()
    nodes = math.ceil(n*(1+o.dummy_rate))
    for instance in heldout:
        require(tuple(instance['coordinates'].shape) == (nodes, 2), 'wrong customer/depot dimensions')
        counts[tuple(instance['problem_type'].tolist())] += 1
    require(len(counts) == 16 and set(counts.values()) == {128}, 'expected 128 instances in each of the 16 variants')
    print(f'OK N{n}: scratch epochs 0..{o.epoch_end-1}; online vrp; validation 16 x 128; outputs {cwd}', file=sys.stderr)
    cmd = ['env', 'TORCHINDUCTOR_CACHE_DIR='+str(cwd/'cache/inductor'), 'TRITON_CACHE_DIR='+str(cwd/'cache/triton'),
           sys.executable, '-B', str(ROOT/'run.py'), *args]
    # Never execute these commands here. mkdir (without -p) atomically refuses to reuse a run.
    return (f'( : "${{CUDA_VISIBLE_DEVICES:?select one GPU for actual training}}" && mkdir -p {shlex.quote(str(work))}'
            f' && mkdir {shlex.quote(str(cwd))} && cd {shlex.quote(str(cwd))} && {shlex.join(cmd)} > train.log 2>&1 )')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--size', type=int, choices=[50,100], help='default: check both sizes')
    ap.add_argument('--asset-root', type=Path, default=Path(os.getenv('MTL2S_ASSET_ROOT', ROOT)))
    ap.add_argument('--work-root', type=Path, default=ROOT.parent/'MT-L2S-training-runs')
    ap.add_argument('--commands', action='store_true', help='print launch commands; never start training')
    a = ap.parse_args()
    cfg = json.loads((ROOT/'training/profiles.json').read_text())
    with (ROOT/'assets/inventory.csv').open(encoding='utf-8', newline='') as f:
        rows = {r['asset_id']:r for r in csv.DictReader(f)}
    cmds = [prepare(n, cfg, rows, a.asset_root.resolve(), a.work_root.resolve()) for n in ([a.size] if a.size else [50,100])]
    if a.commands:
        print('\n'.join(cmds))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError) as err:
        sys.exit(f'Training preflight failed: {err}')
