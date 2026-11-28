"""Verify fixed assets and print POSIX commands. Never start inference or load a checkpoint."""
import argparse
import ast
import csv
import json
import shlex
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / 'inference/profiles.json').read_text())


def require(ok, why):
    if not ok:
        raise ValueError(str(why))


def table(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def check_args(script, function, args):
    """Check argument names, arity, types and choices without importing Torch or running module code."""
    tree = ast.parse(script.read_text(encoding='utf-8'))
    fn = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == function)
    parser = argparse.ArgumentParser(allow_abbrev=False, prog=script.name)
    for c in ast.walk(fn):
        if not isinstance(c, ast.Call) or not isinstance(c.func, ast.Attribute) or c.func.attr != 'add_argument':
            continue
        kw = {q.arg: ast.literal_eval(q.value) for q in c.keywords if q.arg in ('action','choices','nargs','required')}
        for q in c.keywords:
            if q.arg == 'type':
                kw['type'] = {'str': str, 'int': int, 'float': float, 'Path': Path}[q.value.id]
        parser.add_argument(*[ast.literal_eval(a) for a in c.args], **kw)
    parser.parse_args(args)


def solution(path, count, n):
    with np.load(path, allow_pickle=False) as z:
        costs, actions = z["costs"], z["actions"]
    require(costs.shape == (count,) and costs.dtype.kind in "fi" and
            np.all(np.isfinite(costs) & (costs < 0)), f"invalid negative costs: {path}")
    require(actions.ndim == 2 and actions.shape[0] == count and actions.shape[1] >= n and
            actions.dtype.kind in "iu", f"invalid route array: {path}")
    return costs, actions


def assets(n, split, source):
    inventory = table(ROOT/'assets/inventory.csv')
    rows = {r['asset_id']: r for r in inventory}
    require(len(rows) == len(inventory), 'duplicate asset ID in inventory')
    def file(asset):
        r = rows[asset]
        path = source / r['source_relpath']
        require(path.is_file(), f'missing asset: {path}')
        return path
    profile = CFG[split]
    count = profile['rows_per_variant']
    w = file(f'W-{n}')
    prefix = f'D-{n}-{split}-'
    group = sorted((r for k,r in rows.items() if k.startswith(prefix) and r['variant']!='all'),
                   key=lambda r:int(r['aggregate_start']))
    require(len(group)==len({r['variant'] for r in group})==16, 'missing or duplicate variants')
    agg = file(prefix+'all')
    with np.load(agg, allow_pickle=False) as z:
        shared = {k:z[k] for k in z.files}
    require(shared['locs'].shape==(16*count,n+1,2), agg)
    if split=='test':
        def test_solution(variant, first, stop):
            key = profile["pyvrp_reference_id"].format(n=n, variant=variant)
            row = rows[key]
            require((row["variant"], row["split"], row["n_customers"]) == (variant, split, str(n)) and
                    tuple(int(row[k]) for k in ("aggregate_start", "aggregate_stop", "rows")) ==
                    (first, stop, stop - first), f"reference range mismatch: {key}")
            return solution(file(key), stop - first, n)

        all_costs, all_actions = test_solution("all", 0, 16 * count)
    singles = []
    for i,r in enumerate(group):
        v = r['variant']; first,stop = int(r['aggregate_start']),int(r['aggregate_stop'])
        require((first,stop,int(r['rows']))==(i*count,(i+1)*count,count), r['asset_id'])
        p = file(r['asset_id']); singles.append(p)
        with np.load(p, allow_pickle=False) as z:
            require(z['locs'].shape==(count,n+1,2), p)
            for k in z.files:
                a=z[k]; b=shared[k][first:stop]
                require(a.dtype==b.dtype and np.array_equal(a,b), f'aggregate mismatch: {v}/{k}')
        if split=='val':
            refs = [ROOT/s.format(variant=v,n=n) for s in profile['references']]
            for ref in refs:
                solution(ref, count, n)
        else:
            costs, actions = test_solution(v, first, stop)
            block = all_actions[first:stop]
            width = actions.shape[1]
            require(np.array_equal(costs, all_costs[first:stop]) and
                    np.array_equal(actions, block[:, :width]) and np.all(block[:, width:] == -1),
                    f"PyVRP costs/routes differ from aggregate rows [{first}, {stop}): {v}")
    inputs = [agg] if profile['inputs'][str(n)]=='aggregate' else singles
    # VRPDataset automatically opens a same-directory MoSES sidecar, even for a greedy initial solution.
    for path in inputs:
        side=path.with_name(f'{n}_sol_moses.npz')
        if side.exists():
            with np.load(side, allow_pickle=False) as z:
                require(z['actions'].shape[0]>=(16*count if path==agg else count), side)
    return w, inputs


def command(n, split, args):
    p=CFG[split]; size=CFG['sizes'][str(n)]; weights, inputs=assets(n,split,args.asset_root)
    batch=p['batch_size']; steps=max(p['read_steps']); reset=size['best_reset_limit']; dummy=size['dummy_rate']
    entry=ROOT/'run.py'; cli=[*CFG['common_args'],'--graph_size',str(n),'--dummy_rate',str(dummy),
         '--best_reset_limit',str(reset),'--val_size',str(16*p['rows_per_variant']//len(inputs)),
         '--val_batch_size',str(batch),'--T_max',str(steps),'--load_path',str(weights),
         '--log_dir',str(args.log_root),'--run_name',f'{split}_n{n}','--val_dataset',*map(str,inputs)]
    check_args(ROOT/'options.py','get_options',cli)
    return ['python','-B',str(entry),*cli]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--asset-root', type=Path, default=ROOT, help='Fixed assets (default: this repository).')
    ap.add_argument('--log-root', type=Path, default=ROOT.parent/'mtl2s-inference-output')
    ap.add_argument('--entry', choices=['release'], default='release')
    ap.add_argument('--split', choices=['val','test']);ap.add_argument('--size', type=int, choices=[50,100])
    ap.add_argument('--commands', action='store_true',help='Also print verified commands; never execute them.')
    args=ap.parse_args(); args.asset_root=args.asset_root.resolve(); args.log_root=args.log_root.resolve()
    for root in (ROOT, args.asset_root):
        require(args.log_root != root and root not in args.log_root.parents, 'choose a log root outside the repository and fixed assets')
    commands=[]
    for split in ([args.split] if args.split else ['val','test']):
        for n in ([args.size] if args.size else [50,100]):
            commands.append(command(n,split,args))
            p=CFG[split];print(f'OK {args.entry} {split} N{n}: 16 x {p["rows_per_variant"]}, read steps {p["read_steps"]}',file=sys.stderr)
    if args.commands:
        for cmd in commands: print(shlex.join(cmd))

if __name__=='__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f'Preflight failed: {error}')
