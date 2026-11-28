"""Run four fixed validation examples: python -B inference/check_gpu_e2e.py

The learned policy must run on CUDA. Greedy initialization and the independent
route check use the CPU. No training, reference solutions or run logs.
"""
import json
import math
import random
import sys
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import default_collate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.ppo import PPO
from options import get_options
from problems.problem_vrp import VRP
from utils.datasets import make_validation_dataset

STEPS, VIEWS, TOL = 10, 5, 1e-5


def require(ok, why):
    if not ok:
        raise ValueError(why)


def routes(rec, dummies):
    """Follow one successor cycle; dummy depots delimit routes, customers are 1-based."""
    seen, paths, path, node = set(), [], [], 0
    for _ in rec:
        require(0 <= node < len(rec) and node not in seen, 'invalid/disconnected successor cycle')
        seen.add(node)
        if node >= dummies:
            path.append(node - dummies + 1)
        elif path:
            paths.append(path)
            path = []
        node = rec[node]
    require(node == 0, 'successor cycle does not close at depot 0')
    return paths + ([path] if path else [])


def replay(row, paths):
    """Recompute feasibility and Euclidean cost from the original (unaugmented) NPZ row."""
    xy = row['locs'].astype(np.float64)
    delivery = row['demand_linehaul']
    pickup = row.get('demand_backhaul', np.zeros_like(delivery))
    capacity, speed = row['vehicle_capacity'].item(), row['speed'].item()
    opened = bool(row.get('open_route', False))
    limit = row.get('distance_limit', np.array(math.inf)).item()
    windows = row.get('time_windows', np.tile([0., math.inf], (len(xy), 1)))
    service = row.get('service_time', np.zeros(len(xy)))
    total = 0.
    for path in paths:
        delivered = picked = length = 0.
        clock, prev = float(windows[0, 0]), 0
        for node in path:
            edge = math.dist(xy[prev], xy[node])
            length += edge
            clock = max(clock + edge / speed, float(windows[node, 0]))
            require(clock <= float(windows[node, 1]) + TOL, f'late service at {node}')
            clock += float(service[node])
            demand = float(delivery[node - 1])
            require(not (picked > 0 and demand > 0), f'delivery after pickup at {node}')
            delivered += demand
            picked += float(pickup[node - 1])
            prev = node
        back = 0. if opened else math.dist(xy[prev], xy[0])
        length += back
        require(max(delivered, picked) <= capacity + TOL, f'capacity exceeded: {path}')
        require(length <= limit + TOL, f'distance limit exceeded: {path}')
        require(clock + back / speed <= float(windows[0, 1]) + TOL, f'past depot deadline: {path}')
        total += length
    return total


def check_case(agent, problem, path):
    opts = agent.opts
    torch.manual_seed(opts.seed)
    np.random.seed(opts.seed)
    random.seed(opts.seed)
    sample = make_validation_dataset(problem, opts, str(path))[0]
    variant = path.parents[1].name
    require(sample['problem_type'].tolist() == [variant == 'ovrpbltw'] * 4, 'unexpected O/B/L/TW flags')
    batch = default_collate([sample])  # Only row 0 goes through the policy.
    with np.load(path, allow_pickle=False) as z:
        row = {key: z[key][0] for key in z.files}

    # Observe a learned matrix multiplication inside the real actor, and its sampled action.
    calls = []

    def on_linear(layer, inputs, output):
        require(layer.weight.device == inputs[0].device == output.device == opts.device,
                'actor embedding did not execute on the selected GPU')
        calls.append(output.shape[0])

    def on_actor(actor, inputs, output):
        require(inputs[2].device == inputs[3].device == output[0].device == opts.device,
                'policy features, successors or sampled action are off GPU')

    with agent.actor.embedder.embedder.register_forward_hook(on_linear), agent.actor.register_forward_hook(on_actor):
        best, history, _, record, *_ = agent.rollout(
            problem, STEPS, VIEWS, opts.stall_limit, batch, record=True, best_reset_limit=opts.best_reset_limit)
    torch.cuda.synchronize(opts.device)
    require(calls == [VIEWS] * STEPS, f'expected {STEPS} GPU forwards of {VIEWS} views, observed {calls}')
    final_recs = record[1][-1]  # best feasible successor map per view, not the last move
    require(final_recs.shape == (VIEWS, problem.size), 'missing final per-view incumbents')
    candidates = [routes(rec, problem.dummy_size) for rec in final_recs.tolist()]
    costs = [replay(row, paths) for paths in candidates]
    view = int(np.argmin(costs))
    model_cost, replay_cost = best.item(), costs[view]
    require(abs(model_cost - replay_cost) <= TOL, f'cost mismatch: model={model_cost}, replay={replay_cost}')
    print(f'PASS N{opts.graph_size} {variant} row=0 {opts.device} forwards={len(calls)} views={VIEWS} '
          f'initial={history[0, 0, 1].item():.6f} best={model_cost:.6f} replay={replay_cost:.6f} '
          f'error={abs(model_cost - replay_cost):.2e} best_view={view}')
    print('  routes:', candidates[view])


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is required for policy inference; no CPU fallback.')
    device = torch.device('cuda', torch.cuda.current_device())
    print(f'GPU: {device} ({torch.cuda.get_device_name(device)}), torch {torch.__version__}')
    profile = json.loads((ROOT / 'inference/profiles.json').read_text())
    for n in (50, 100):
        size = profile['sizes'][str(n)]
        opts = get_options([*profile['common_args'], '--graph_size', str(n), '--val_size', '1',
                            '--dummy_rate', str(size['dummy_rate']), '--best_reset_limit', str(size['best_reset_limit'])])
        require(opts.eval_only and opts.use_cuda and not opts.allow_partial_actor_load and opts.val_m == VIEWS,
                'expected strict single-GPU evaluation with five views')
        opts.device = device
        problem = VRP(n, opts.init_val_met, DUMMY_RATE=opts.dummy_rate, problem=opts.problem,
                      method=opts.method, k=opts.k, zeta=opts.zeta)
        agent = PPO(problem, opts)
        agent.load(str(ROOT / f'pretrained/vrp_{n}.pt'))  # strict actor load in evaluation mode
        agent.eval()
        problem.eval()
        for variant in ('cvrp', 'ovrpbltw'):
            check_case(agent, problem, ROOT / f'data/{variant}/val/{n}.npz')
    print('PASS 4/4 GPU cases; all 20 final per-view incumbents independently feasible.')


if __name__ == '__main__':
    # Even the runner's debug dumps on a malformed tour stay outside the checkout.
    with TemporaryDirectory(prefix='mtl2s-check-') as tmp, chdir(tmp):
        main()
