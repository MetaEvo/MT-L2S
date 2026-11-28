from __future__ import annotations

import argparse
import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from agent.ppo import PPO
from agent.utils import validate
from options import get_options
from problems.problem_vrp import VRP
from utils.experiment_logger import create_experiment_logger
from utils.utils import get_inner_model, torch_load_cpu


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='VRPLIB evaluation helper')
    parser.add_argument('--vrplib_dir', type=str, required=True,
                        help='Directory containing VRPLIB .vrp instances')
    parser.add_argument('--problem', default='vrp',
                        help="The problem to solve, default 'vrp'")
    parser.add_argument('--dummy_rate', type=float, default=0.5)
    parser.add_argument('--init_val_met', choices=['greedy', 'random'], default='random')
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--no_tb', action='store_true')
    parser.add_argument('--no_saving', action='store_true')
    parser.add_argument('--use_assert', action='store_true')
    parser.add_argument('--seed', type=int, default=6666)

    parser.add_argument('--val_m', type=int, default=1)
    parser.add_argument('--stall_limit', '--stall', type=int, default=10)
    parser.add_argument('--best_reset_limit', type=int, default=0,
                        help='Reset the current solution to the best solution after this many consecutive non-improving steps; 0 disables')
    parser.add_argument('--k', type=int, default=2)
    parser.add_argument('--pos_embedder', default='DACT', choices=['DACT'],
                        help='Use DACT cyclic position encoding (default)')
    parser.add_argument('--regular_weight', type=float, default=0.05)
    parser.add_argument('--bonus_weight', type=float, default=0.05)
    parser.add_argument('--wo_RNN', action='store_true')
    parser.add_argument('--wo_feature1', action='store_true')
    parser.add_argument('--wo_feature3', action='store_true')

    parser.add_argument('--embedding_dim', type=int, default=128)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--n_encode_layers', type=int, default=3)
    parser.add_argument('--normalization', default='layer')
    parser.add_argument('--v_range', type=float, default=6.0)
    parser.add_argument('--critic_head_num', type=int, default=4)
    parser.add_argument('--actor_head_num', type=int, default=4)

    parser.add_argument('--load_path', default=None,
                        help='Path to load model parameters from')
    parser.add_argument('--resume', default=None,
                        help='Resume checkpoint path (aliases load_path for evaluation)')

    parser.add_argument('--record', action='store_true')
    parser.add_argument('--run_name', default='vrplib_eval')
    parser.add_argument('--log_dir', default='logs')
    parser.add_argument('--output_dir', default='outputs')
    parser.add_argument('--no_progress_bar', action='store_true')
    parser.add_argument('--summary_path', default=None,
                        help='Optional path to save the aggregated summary JSON')
    parser.add_argument('--transfer_graph_size', type=int, default=None,
                        help='If set, force evaluation with this customer size; larger VRPLIB instances are projected to this size.')

    parser.add_argument('--method', type=str, default='remove_reinsert', choices=['k_opt', 'remove_reinsert'])
    parser.add_argument('--decoder_context', action='store_true', default=False)
    parser.add_argument('--mask_tw', action='store_true', default=False)
    parser.add_argument('--mask_b', action='store_true', default=False)
    parser.add_argument('--mask_l', action='store_true', default=False)
    parser.add_argument('--mask_c', action='store_true', default=False)
    parser.add_argument('--mask_hard_infeasible', action='store_true', default=False)
    parser.add_argument('--mask_nearby_routes', action='store_true', default=False)
    parser.add_argument('--nearby_route_customer_fraction', type=float, default=0.25)
    parser.add_argument('--insertion_cost_bias', action='store_true', default=False)
    parser.add_argument('--insertion_cost_bias_scale', type=float, default=1.0)
    parser.add_argument('--greedy_sampling', action='store_true', default=False)
    parser.add_argument('--attention_logit_scale', type=float, default=1.0)
    parser.add_argument('--zeta', type=float, default=0.01)
    parser.add_argument('--soft_infeasible_threshold_union', action='store_true', default=False)
    parser.add_argument('--epsilon_weight', type=float, default=1.0)
    parser.add_argument('--c_epsilon_weight', type=float, default=1.0)
    parser.add_argument('--b_epsilon_weight', type=float, default=1.0)
    parser.add_argument('--l_epsilon_weight', type=float, default=1.0)
    parser.add_argument('--tw_epsilon_weight', type=float, default=1.0)

    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--wandb_project', type=str, default='MT-L2S')
    parser.add_argument('--wandb_entity', type=str, default=None)
    parser.add_argument('--wandb_group', type=str, default=None)
    parser.add_argument('--wandb_name', type=str, default=None)
    parser.add_argument('--wandb_mode', type=str, default='offline', choices=['online', 'offline', 'disabled'])
    parser.add_argument('--wandb_tags', type=str, nargs='*', default=None)

    return parser


def build_base_opts(cli_args: argparse.Namespace):
    base_opts = get_options([])
    for key, value in vars(cli_args).items():
        setattr(base_opts, key, value)

    base_opts.eval_only = True
    base_opts.val_size = 1
    base_opts.val_batch_size = 1
    base_opts.no_DDP = True
    base_opts.world_size = 1
    base_opts.distributed = False
    base_opts.use_cuda = torch.cuda.is_available() and not base_opts.no_cuda
    base_opts.device = torch.device('cuda' if base_opts.use_cuda else 'cpu')
    base_opts.compile_model = False
    base_opts.compile_mode = 'default'
    base_opts.optimizer = 'adamw'
    base_opts.lr_model = 8e-5
    base_opts.lr_critic = 2e-5
    base_opts.gamma = 0.999
    base_opts.T_max = 1000
    base_opts.val_dataset = None
    return base_opts


def collect_vrplib_instances(vrplib_dir: str) -> list[Path]:
    root = Path(vrplib_dir)
    if root.is_file():
        return [root] if root.suffix.lower() == '.vrp' else []
    return sorted(path for path in root.rglob('*.vrp') if path.is_file())


def infer_graph_size(instance_path: Path) -> int:
    import vrplib

    instance = vrplib.read_instance(str(instance_path), instance_format='vrplib')
    dimension = int(instance['dimension'])
    if dimension < 2:
        raise ValueError(f'Invalid VRPLIB dimension in {instance_path}: {dimension}')
    return dimension - 1


def filtered_load_actor(agent: PPO, load_path: str) -> None:
    checkpoint = torch_load_cpu(load_path)
    actor_state = checkpoint.get('actor', checkpoint)
    model_actor = get_inner_model(agent.actor)
    current_state = model_actor.state_dict()
    filtered_state = {
        key: value
        for key, value in actor_state.items()
        if key in current_state and current_state[key].shape == value.shape
    }
    missing = sorted(set(current_state) - set(filtered_state))
    skipped = sorted(set(actor_state) - set(filtered_state))
    model_actor.load_state_dict(filtered_state, strict=False)
    print(f'Loaded actor weights from {load_path}')
    if skipped:
        print(f'Skipped {len(skipped)} incompatible keys: {skipped[:5]}{" ..." if len(skipped) > 5 else ""}')
    if missing:
        print(f'Kept {len(missing)} default-initialized keys: {missing[:5]}{" ..." if len(missing) > 5 else ""}')


def make_problem_and_agent(opts):
    problem = VRP(
        p_size=opts.graph_size,
        init_val_met=opts.init_val_met,
        with_assert=opts.use_assert,
        DUMMY_RATE=opts.dummy_rate,
        k=opts.k,
        with_bonus=opts.bonus_weight,
        with_regular=opts.regular_weight,
        problem=opts.problem,
        method=opts.method,
        zeta=opts.zeta,
        c_epsilon_weight=opts.c_epsilon_weight,
        b_epsilon_weight=opts.b_epsilon_weight,
        l_epsilon_weight=opts.l_epsilon_weight,
        tw_epsilon_weight=opts.tw_epsilon_weight,
        soft_infeasible_threshold_union=opts.soft_infeasible_threshold_union,
        epsilon_weight=opts.epsilon_weight,
    )
    agent = PPO(problem, opts)
    checkpoint_path = opts.load_path or opts.resume
    if checkpoint_path is not None:
        filtered_load_actor(agent, checkpoint_path)
    return problem, agent


def run_one_instance(opts, problem, agent, instance_path: Path, tb_logger=None) -> float:
    dataset_name = os.path.splitext(str(instance_path))[0]
    return validate(
        0,
        problem,
        agent,
        str(instance_path),
        tb_logger,
        distributed=False,
        _id=None,
        dataset_name=dataset_name,
    )


def main() -> None:
    parser = build_parser()
    cli_opts = parser.parse_args()
    opts = build_base_opts(cli_opts)

    torch.manual_seed(opts.seed)
    np.random.seed(opts.seed)
    random.seed(opts.seed)

    instance_paths = collect_vrplib_instances(opts.vrplib_dir)
    if not instance_paths:
        raise FileNotFoundError(f'No .vrp files found in {opts.vrplib_dir}')

    grouped_paths: dict[int, list[Path]] = {}
    if opts.transfer_graph_size is not None:
        grouped_paths[opts.transfer_graph_size] = instance_paths
    else:
        for instance_path in instance_paths:
            graph_size = infer_graph_size(instance_path)
            grouped_paths.setdefault(graph_size, []).append(instance_path)

    all_results: list[dict[str, object]] = []
    for graph_size in sorted(grouped_paths):
        size_opts = copy.deepcopy(opts)
        size_opts.graph_size = graph_size
        size_opts.val_size = 1
        size_opts.val_batch_size = 1
        size_opts.run_name = f'{opts.run_name}_{graph_size}'
        size_opts.save_dir = os.path.join(
            size_opts.output_dir,
            f'{size_opts.problem}_{size_opts.graph_size}',
            size_opts.run_name,
        ) if not size_opts.no_saving else None

        problem, agent = make_problem_and_agent(size_opts)

        tb_logger = None
        if not size_opts.no_tb:
            tb_log_dir = os.path.join(
                size_opts.log_dir,
                f'{size_opts.problem}_{size_opts.graph_size}',
                size_opts.run_name,
            )
            tb_logger = create_experiment_logger(size_opts, tb_log_dir, rank=0)

        try:
            print(f'\n=== VRPLIB graph_size={graph_size} ({len(grouped_paths[graph_size])} instances) ===')
            size_results = []
            for instance_path in grouped_paths[graph_size]:
                print(f'\n--- Evaluating {instance_path} ---')
                cost = run_one_instance(size_opts, problem, agent, instance_path, tb_logger)
                result = {
                    'instance': str(instance_path),
                    'graph_size': graph_size,
                    'best_cost': float(cost),
                }
                size_results.append(result)
                all_results.append(result)
                print(f'Instance result: {result}')

            size_costs = np.asarray([item['best_cost'] for item in size_results], dtype=np.float64)
            print(
                f'\nGroup summary for graph_size={graph_size}: '
                f'count={len(size_results)}, mean={size_costs.mean():.6f}, '
                f'std={size_costs.std(ddof=0):.6f}, min={size_costs.min():.6f}, max={size_costs.max():.6f}'
            )
        finally:
            if tb_logger is not None:
                tb_logger.close()

    all_costs = np.asarray([item['best_cost'] for item in all_results], dtype=np.float64)
    summary = {
        'vrplib_dir': str(Path(opts.vrplib_dir)),
        'total_instances': len(all_results),
        'group_count': len(grouped_paths),
        'mean_best_cost': float(all_costs.mean()),
        'std_best_cost': float(all_costs.std(ddof=0)),
        'min_best_cost': float(all_costs.min()),
        'max_best_cost': float(all_costs.max()),
        'results': all_results,
    }

    print('\n=== VRPLIB dataset summary ===')
    print(json.dumps({k: v for k, v in summary.items() if k != 'results'}, indent=2, ensure_ascii=False))

    if opts.summary_path is not None:
        summary_path = Path(opts.summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open('w', encoding='utf-8') as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
        print(f'Summary saved to {summary_path}')


if __name__ == '__main__':
    main()
