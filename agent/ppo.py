import os
from tqdm import tqdm
import warnings
import torch
from torch import distributed
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.multiprocessing.spawn import spawn
from typing import Any
import numpy as np
import random

from utils import clip_grad_norms
from nets.actor_network import Actor
from nets.critic_network import Critic
from utils import torch_load_cpu, get_inner_model, move_to
from utils.logger import log_to_tb_train
from utils.experiment_logger import create_experiment_logger
from agent.utils import validate, gather_tensor_and_concat
from problems.problem_vrp import total_history, VRP
from utils.context import Context
from utils.datasets import make_training_dataset

feasibility_history_base = [True] * (total_history)
SummaryWriter = Any


class Memory:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs: list[torch.Tensor] = []
        self.rewards = []
        self.obj = []
        self.context = []
        self.context2 = []

    def clear_memory(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.obj[:]
        del self.context[:]
        del self.context2[:]


class PPO:
    def __init__(self, problem, opts):

        # figure out the options
        self.opts = opts

        # figure out the actor
        self.actor = Actor(
            problem=problem,
            embedding_dim=opts.embedding_dim,
            hidden_dim=opts.hidden_dim,
            n_heads_actor=opts.actor_head_num,
            n_layers=opts.n_encode_layers,
            normalization=opts.normalization,
            v_range=opts.v_range,
            seq_length=problem.size,
            k=opts.k,
            with_RNN=not opts.wo_RNN,
            with_feature1=not opts.wo_feature1,
            with_feature3=not opts.wo_feature3,
            pos_embedder=opts.pos_embedder,
            decoder_context=opts.decoder_context,
            mask_tw=opts.mask_tw,
            mask_b=opts.mask_b,
            mask_l=opts.mask_l,
            mask_c=opts.mask_c,
            mask_hard_infeasible=opts.mask_hard_infeasible,
            mask_nearby_routes=getattr(opts, 'mask_nearby_routes', False),
            nearby_route_customer_fraction=getattr(
                opts, 'nearby_route_customer_fraction', 0.25),
            insertion_cost_bias=getattr(opts, 'insertion_cost_bias', False),
            insertion_cost_bias_scale=getattr(
                opts, 'insertion_cost_bias_scale', 1.0),
            greedy_sampling=getattr(opts, 'greedy_sampling', False),
            attention_logit_scale=getattr(opts, 'attention_logit_scale', 1.0),
        )

        if not opts.eval_only:
            # figure out the critic
            self.critic = Critic(
                embedding_dim=opts.embedding_dim,
                hidden_dim=opts.hidden_dim,
                n_heads=opts.critic_head_num,
                n_layers=opts.n_encode_layers,
                normalization=opts.normalization,
                with_regular=opts.regular_weight,
                with_bonus=opts.bonus_weight
            )

            if opts.optimizer == 'adam':
                Optimizer = torch.optim.Adam
            elif opts.optimizer == 'adamw':
                Optimizer = torch.optim.AdamW
            else:
                raise ValueError(f"Unknown optimizer: {opts.optimizer}")

            self.optimizer = Optimizer(
                [{'params':  self.actor.parameters(), 'lr': opts.lr_model}] +
                [{'params':  self.critic.parameters(), 'lr': opts.lr_critic}])

            self.lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(
                self.optimizer, opts.lr_decay, last_epoch=-1,)

        print(f'Distributed: {opts.distributed}')
        if opts.use_cuda and not opts.distributed:
            self.actor.to(opts.device)
            if not opts.eval_only:
                self.critic.to(opts.device)

        # Apply torch.compile if enabled
        if opts.compile_model and not opts.distributed:
            print(f"Using torch.compile with mode: {opts.compile_mode}")
            self.actor = torch.compile(self.actor, mode=opts.compile_mode)
            if not opts.eval_only:
                self.critic = torch.compile(
                    self.critic, mode=opts.compile_mode)

    def load(self, load_path):

        assert load_path is not None
        load_data = torch_load_cpu(load_path)

        # load data for actor
        model_actor = get_inner_model(self.actor)
        actor_state = {**load_data.get('actor', {})}
        if getattr(self.opts, 'allow_partial_actor_load', False):
            current_actor_state = model_actor.state_dict()
            compatible_actor_state = {
                key: value
                for key, value in actor_state.items()
                if key in current_actor_state
                and current_actor_state[key].shape == value.shape
            }
            skipped_actor = sorted(set(actor_state) - set(compatible_actor_state))
            missing_actor = sorted(set(current_actor_state) - set(compatible_actor_state))
            model_actor.load_state_dict(compatible_actor_state, strict=False)
            if skipped_actor:
                print(
                    f" [*] Skipped {len(skipped_actor)} incompatible actor keys: "
                    f"{skipped_actor[:5]}{' ...' if len(skipped_actor) > 5 else ''}"
                )
            if missing_actor:
                print(
                    f" [*] Kept {len(missing_actor)} default actor keys: "
                    f"{missing_actor[:5]}{' ...' if len(missing_actor) > 5 else ''}"
                )
        else:
            model_actor.load_state_dict(actor_state)  # type:ignore

        if not self.opts.eval_only:
            # load data for critic
            model_critic = get_inner_model(self.critic)
            critic_state = {**load_data.get('critic', {})}
            if getattr(self.opts, 'allow_partial_actor_load', False):
                current_critic_state = model_critic.state_dict()
                compatible_critic_state = {
                    key: value
                    for key, value in critic_state.items()
                    if key in current_critic_state
                    and current_critic_state[key].shape == value.shape
                }
                skipped_critic = sorted(
                    set(critic_state) - set(compatible_critic_state))
                missing_critic = sorted(
                    set(current_critic_state) - set(compatible_critic_state))
                model_critic.load_state_dict(compatible_critic_state, strict=False)
                if skipped_critic:
                    print(
                        f" [*] Skipped {len(skipped_critic)} incompatible critic keys: "
                        f"{skipped_critic[:5]}{' ...' if len(skipped_critic) > 5 else ''}"
                    )
                if missing_critic:
                    print(
                        f" [*] Kept {len(missing_critic)} default critic keys: "
                        f"{missing_critic[:5]}{' ...' if len(missing_critic) > 5 else ''}"
                    )
                print(" [*] Partial load enabled; optimizer and RNG state were not restored.")
                print(' [*] Loading data from {}'.format(load_path))
                return
            model_critic.load_state_dict(critic_state)  # type:ignore
            # load data for optimizer
            self.optimizer.load_state_dict(load_data['optimizer'])
            # load data for torch and cuda
            torch.set_rng_state(load_data['rng_state'])
            if self.opts.use_cuda:
                try:
                    # 检查CUDA设备数量是否匹配
                    saved_cuda_states = load_data['cuda_rng_state']
                    current_device_count = torch.cuda.device_count()

                    if len(saved_cuda_states) == current_device_count:
                        torch.cuda.set_rng_state_all(saved_cuda_states)
                    else:
                        print(
                            f"Warning: Saved CUDA device count ({len(saved_cuda_states)}) doesn't match current ({current_device_count}). Skipping CUDA RNG state restoration.")
                except Exception as e:
                    print(f"Warning: Failed to restore CUDA RNG state: {e}")
                    # 继续执行，不终止程序
        # done
        print(' [*] Loading data from {}'.format(load_path))

    def save(self, epoch):
        print('Saving model and state...')
        torch.save(
            {
                'actor': get_inner_model(self.actor).state_dict(),
                'critic': get_inner_model(self.critic).state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'rng_state': torch.get_rng_state(),
                'cuda_rng_state': torch.cuda.get_rng_state_all(),
            },
            os.path.join(self.opts.save_dir, 'epoch-{}.pt'.format(epoch))
        )

    def eval(self):
        torch.set_grad_enabled(False)
        self.actor.eval()
        if not self.opts.eval_only:
            self.critic.eval()

    def train(self):
        torch.set_grad_enabled(True)
        self.actor.train()
        if not self.opts.eval_only:
            self.critic.train()

    def rollout(self, problem: VRP, T, val_m, stall_limit, batch, record=False, show_bar=False, best_reset_limit=0):
        bs, gs, _ = batch['coordinates'].size()
        batch = move_to(batch, self.opts.device)
        batch_aug_same = problem.augment(batch, val_m, only_copy=True)
        batch_aug = problem.augment(batch, val_m)
        batch_feature = problem.input_feature_encoding(batch_aug)

        solutions: torch.Tensor = move_to(problem.get_initial_solutions(
            batch_aug_same), self.opts.device)  # type:ignore
        solution_best = solutions.clone()

        obj, context = problem.get_costs(
            batch_aug_same, solutions, get_context=True, check_full_feasibility=True)
        obj = torch.cat((obj[:, None], obj[:, None], obj[:, None]), -1).clone()
        context2 = torch.zeros(bs*val_m, 9).to(solutions.device)
        context2[:, -1] = 1
        feasibility_history = torch.tensor(feasibility_history_base).view(
            -1, total_history).expand(bs*val_m, total_history).to(obj.device)

        solution_history = [solutions.clone()]
        solution_best_history = [solution_best.clone()]
        obj_history = [obj.clone()]
        removal_entropy_history = []
        insertion_entropy_history = []
        removal_ll_history = []
        insertion_ll_history = []
        feasible_history_recorded = [feasibility_history[:, 0]]
        action = None
        reward = []
        stall_cnt_ins = torch.zeros(bs * val_m).to(solution_best.device)
        best_reset_limit = int(best_reset_limit or 0)
        best_reset_cnt = torch.zeros(bs * val_m, device=solution_best.device, dtype=torch.long)
        has_full_customer_pool = (
            'full_customer_coordinates' in batch
            and batch['full_customer_coordinates'].size(1) > problem.real_size
        )
        rollout_keys = [
            'problem_type', 'coordinates', 'demand', 'tw_start',
            'tw_end', 'service_time', 'l_depot_end'
        ]

        def _take_rows(data_dict, row_idx):
            return {k: data_dict[k][row_idx] for k in rollout_keys}

        def _assign_context_rows(target_context, row_idx, source_context):
            target_context.route_plan_0x[row_idx] = source_context.route_plan_0x
            target_context.visited_time[row_idx] = source_context.visited_time
            target_context.cum_demand[row_idx] = source_context.cum_demand
            target_context.partial_sum_wrt_route_plan[row_idx] = source_context.partial_sum_wrt_route_plan
            target_context.service_end[row_idx] = source_context.service_end
            target_context.partial_sum_time_route_plan[row_idx] = source_context.partial_sum_time_route_plan
            target_context.cum_cost[row_idx] = source_context.cum_cost
            target_context.partial_sum_cost_route_plan[row_idx] = source_context.partial_sum_cost_route_plan

        # New variables for constraint violation tracking
        constraint_violations_history = []  # Track constraint violations over time
        infeasible_node_sum_history = []  # Track infeasible node sum over time
        equivalent_violating_demand_nodes_history = []
        equivalent_violating_backhaul_nodes_history = []
        equivalent_violating_l_nodes_history = []
        equivalent_violating_tw_nodes_history = []
        non_feasible_backhaul_nodes_total_history = []

        feasible_states_history = []  # Track feasibility states over time
        cost_history = []  # Track cost values over time
        last_action = None
        mask_stats_history = []

        for t in tqdm(range(T), disable=self.opts.no_progress_bar or not show_bar, desc='rollout', dynamic_ncols=True):
            with torch.inference_mode():
                with torch.amp.autocast("cuda") if "cuda" in str(solutions.device) else torch.inference_mode():
                    action, log_p, _, entropy, mask_stats = self.actor(problem,
                                                                       batch_aug_same,
                                                                       batch_feature,
                                                                       solutions,
                                                                       context,
                                                                       context2,
                                                                       last_action,
                                                                       require_entropy=True)

            solutions, rewards, obj, feasibility_history, context, context2, info = problem.step(batch_aug_same,
                                                                                                 solutions,
                                                                                                 action,
                                                                                                 obj,
                                                                                                 feasibility_history,
                                                                                                 t,
                                                                                                 weights=0)
            last_action = action.clone()
            index = rewards[:, 0] > 0.0
            solution_best[index] = solutions[index].clone()

            # record informations
            reward.append(rewards.clone())
            obj_history.append(obj.clone())
            if record:
                solution_history.append(solutions.clone())
                solution_best_history.append(solution_best.clone())
                feasible_history_recorded.append(
                    feasibility_history[:, 0].clone())

            # Record constraint violations and cost data
            # non_feasible_items: shape (bs*val_m, 5)
            constraint_violations = info[-7]
            infeasible_node_sum = info[-6]
            equivalent_violating_demand_nodes = info[-5]
            equivalent_violating_backhaul_nodes = info[-4]
            equivalent_violating_l_nodes = info[-3]
            equivalent_violating_tw_nodes = info[-2]
            non_feasible_backhaul_nodes_total = info[-1]
            # Current feasibility state
            feasible_state = feasibility_history[:, 0]
            current_cost = obj[:, 0]  # Current cost value

            if not self.opts.no_detailed_log:
                constraint_violations_history.append(constraint_violations.clone())
                infeasible_node_sum_history.append(infeasible_node_sum.clone())
                equivalent_violating_demand_nodes_history.append(
                    equivalent_violating_demand_nodes.clone())
                equivalent_violating_backhaul_nodes_history.append(
                    equivalent_violating_backhaul_nodes.clone())
                equivalent_violating_l_nodes_history.append(
                    equivalent_violating_l_nodes.clone())
                equivalent_violating_tw_nodes_history.append(
                    equivalent_violating_tw_nodes.clone())
                non_feasible_backhaul_nodes_total_history.append(
                    non_feasible_backhaul_nodes_total.clone())
                if problem.method == 'remove_reinsert':
                    removal_entropy_history.append(entropy[0].clone().reshape(-1))
                    insertion_entropy_history.append(entropy[1].clone().reshape(-1))
                    removal_ll_history.append(log_p[0].clone().reshape(-1))
                    insertion_ll_history.append(log_p[1].clone().reshape(-1))
                else:
                    # For k_opt or other methods, use dummy zeros to maintain consistency
                    # These will be disabled in the logger
                    dummy = torch.zeros_like(current_cost)
                    removal_entropy_history.append(dummy)
                    insertion_entropy_history.append(dummy)
                    removal_ll_history.append(dummy)
                    insertion_ll_history.append(dummy)

                feasible_states_history.append(feasible_state.clone())
                cost_history.append(current_cost.clone())
                if mask_stats is not None:
                    mask_stats_history.append({k: v.clone()
                                              for k, v in mask_stats.items()})

            if best_reset_limit > 0:
                best_reset_cnt = best_reset_cnt + (~index).long()
                best_reset_cnt[index] = 0
                index_reset = best_reset_cnt >= best_reset_limit
                if index_reset.any():
                    reset_solution = solution_best[index_reset].clone()
                    reset_batch = _take_rows(batch_aug_same, index_reset)
                    reset_obj, reset_context = problem.get_costs(
                        reset_batch,
                        reset_solution,
                        get_context=True,
                        check_full_feasibility=True
                    )

                    solutions[index_reset] = reset_solution
                    obj[index_reset, 0] = reset_obj
                    obj[index_reset, 1] = reset_obj
                    _assign_context_rows(context, index_reset, reset_context)
                    context2[index_reset] = 0
                    context2[index_reset, -1] = 1
                    feasibility_history[index_reset] = torch.tensor(
                        feasibility_history_base,
                        device=feasibility_history.device,
                        dtype=feasibility_history.dtype
                    ).view(1, -1).expand(int(index_reset.sum().item()), -1)
                    best_reset_cnt[index_reset] = 0
                    last_action = None

            # augment if stall>0 (checking every step)
            if stall_limit > 0:
                stall_cnt_ins = stall_cnt_ins * (1 - index.float()) + 1
                index_aug = stall_cnt_ins >= stall_limit
                if index_aug.any():
                    if has_full_customer_pool:
                        refreshed_base_idx = torch.nonzero(index_aug, as_tuple=False).view(-1) // val_m
                        refreshed_base_idx = torch.unique(refreshed_base_idx)

                        for base_idx in refreshed_base_idx.tolist():
                            customer_pool_size = batch['full_customer_coordinates'].size(1)
                            selected_idx = torch.randperm(customer_pool_size, device=solutions.device)[:problem.real_size]
                            selected_idx, _ = torch.sort(selected_idx)

                            dummy_size = problem.dummy_size
                            batch['coordinates'][base_idx] = torch.cat([
                                batch['coordinates'][base_idx, :dummy_size],
                                batch['full_customer_coordinates'][base_idx, selected_idx]
                            ], dim=0)
                            batch['demand'][base_idx] = torch.cat([
                                batch['demand'][base_idx, :dummy_size],
                                batch['full_customer_demand'][base_idx, selected_idx]
                            ], dim=0)
                            batch['tw_start'][base_idx] = torch.cat([
                                batch['tw_start'][base_idx, :dummy_size],
                                batch['full_customer_tw_start'][base_idx, selected_idx]
                            ], dim=0)
                            batch['tw_end'][base_idx] = torch.cat([
                                batch['tw_end'][base_idx, :dummy_size],
                                batch['full_customer_tw_end'][base_idx, selected_idx]
                            ], dim=0)
                            batch['service_time'][base_idx] = torch.cat([
                                batch['service_time'][base_idx, :dummy_size],
                                batch['full_customer_service_time'][base_idx, selected_idx]
                            ], dim=0)

                        batch_aug_temp = problem.augment(batch, val_m)
                        batch_aug_same_temp = problem.augment(batch, val_m, only_copy=True)

                        refreshed_rows = torch.zeros(bs * val_m, dtype=torch.bool, device=solutions.device)
                        for base_idx in refreshed_base_idx.tolist():
                            start = base_idx * val_m
                            refreshed_rows[start:start + val_m] = True

                        for key in rollout_keys:
                            batch_aug[key][refreshed_rows] = batch_aug_temp[key][refreshed_rows]
                            batch_aug_same[key][refreshed_rows] = batch_aug_same_temp[key][refreshed_rows]

                        sub_batch = _take_rows(batch_aug_same, refreshed_rows)
                        refreshed_solution = move_to(
                            problem.get_initial_solutions(sub_batch),
                            solutions.device
                        )
                        refreshed_obj, refreshed_context = problem.get_costs(
                            sub_batch,
                            refreshed_solution,
                            get_context=True,
                            check_full_feasibility=True
                        )

                        solutions[refreshed_rows] = refreshed_solution
                        solution_best[refreshed_rows] = refreshed_solution
                        obj[refreshed_rows] = torch.cat((
                            refreshed_obj[:, None],
                            refreshed_obj[:, None],
                            refreshed_obj[:, None]
                        ), -1)
                        _assign_context_rows(context, refreshed_rows, refreshed_context)
                        context2[refreshed_rows] = 0
                        context2[refreshed_rows, -1] = 1
                        feasibility_history[refreshed_rows] = torch.tensor(
                            feasibility_history_base,
                            device=feasibility_history.device,
                            dtype=feasibility_history.dtype
                        ).view(1, -1).expand(int(refreshed_rows.sum().item()), -1)
                        last_action = None
                    else:
                        batch_aug_temp = problem.augment(batch, val_m)
                        batch_aug['coordinates'][index_aug] = batch_aug_temp['coordinates'][index_aug]

                    batch_feature = problem.input_feature_encoding(batch_aug)
                    stall_cnt_ins[index_aug] = 0

        # assert
        best_length = problem.get_costs(
            batch_aug_same, solution_best, get_context=False, check_full_feasibility=True)
        assert (
            best_length - obj[:, 1] < 1e-5).all(), (best_length, obj, best_length - obj[:, 1])
        assert (problem.augment(batch, val_m, only_copy=True)[
                'coordinates'] == batch_aug_same['coordinates']).all()

        # Prepare new data for return
        if not self.opts.no_detailed_log:
            constraint_violations_tensor = torch.stack(
                constraint_violations_history, 1)  # shape: (bs*val_m, T, 5)
            infeasible_node_sum_tensor = torch.stack(
                infeasible_node_sum_history, 1)  # shape: (bs*val_m, T)
            equivalent_violating_demand_nodes_tensor = torch.stack(
                equivalent_violating_demand_nodes_history, 1)
            equivalent_violating_backhaul_nodes_tensor = torch.stack(
                equivalent_violating_backhaul_nodes_history, 1)
            equivalent_violating_l_nodes_tensor = torch.stack(
                equivalent_violating_l_nodes_history, 1)
            equivalent_violating_tw_nodes_tensor = torch.stack(
                equivalent_violating_tw_nodes_history, 1)
            non_feasible_backhaul_nodes_total_tensor = torch.stack(
                non_feasible_backhaul_nodes_total_history, 1)

            removal_entropy_tensor = torch.stack(
                removal_entropy_history, 1)  # shape: (bs*val_m, T)
            insertion_entropy_tensor = torch.stack(
                insertion_entropy_history, 1)  # shape: (bs*val_m, T)

            feasible_states_tensor = torch.stack(
                feasible_states_history, 1)  # shape: (bs*val_m, T)
            cost_tensor = torch.stack(cost_history, 1)  # shape: (bs*val_m, T)

            constraint_violations_batch = constraint_violations_tensor.view(
                bs, val_m, T, 5)
            infeasible_node_sum_batch = infeasible_node_sum_tensor.view(
                bs, val_m, T, 4)
            equivalent_violating_demand_nodes_batch = equivalent_violating_demand_nodes_tensor.view(
                bs, val_m, T)
            equivalent_violating_backhaul_nodes_batch = equivalent_violating_backhaul_nodes_tensor.view(
                bs, val_m, T)
            equivalent_violating_l_nodes_batch = equivalent_violating_l_nodes_tensor.view(
                bs, val_m, T)
            equivalent_violating_tw_nodes_batch = equivalent_violating_tw_nodes_tensor.view(
                bs, val_m, T)
            non_feasible_backhaul_nodes_total_batch = non_feasible_backhaul_nodes_total_tensor.view(
                bs, val_m, T)

            removal_entropy_batch = removal_entropy_tensor.view(bs, val_m, T)
            insertion_entropy_batch = insertion_entropy_tensor.view(bs, val_m, T)
            removal_ll_batch = torch.stack(
                removal_ll_history, 1).view(bs, val_m, T)
            insertion_ll_batch = torch.stack(
                insertion_ll_history, 1).view(bs, val_m, T)

            feasible_states_batch = feasible_states_tensor.view(bs, val_m, T)
            cost_batch = cost_tensor.view(bs, val_m, T)

            if len(mask_stats_history) > 0:
                mask_stats_batch = {
                    k: torch.stack([step[k] for step in mask_stats_history], 1).view(
                        bs, val_m, T)
                    for k in mask_stats_history[0].keys()
                }
            else:
                mask_stats_batch = None
        else:
            constraint_violations_batch = None
            infeasible_node_sum_batch = None
            equivalent_violating_demand_nodes_batch = None
            equivalent_violating_backhaul_nodes_batch = None
            equivalent_violating_l_nodes_batch = None
            equivalent_violating_tw_nodes_batch = None
            non_feasible_backhaul_nodes_total_batch = None
            feasible_states_batch = None
            cost_batch = None
            removal_entropy_batch = None
            insertion_entropy_batch = None
            removal_ll_batch = None
            insertion_ll_batch = None
            mask_stats_batch = None

        out = (obj[:, 1].reshape(bs, val_m).min(1)[0],  # batch_size, 1
               torch.stack(obj_history, 1).view(
                   bs, val_m, T+1, -1).min(1)[0],  # batch_size, T, 2/3
               torch.stack(reward, 1).view(
                   bs, val_m, T, 3).max(1)[0],  # batch_size, T
               None if not record else (
                   solution_history, solution_best_history, feasible_history_recorded),
               # New data for constraint violation tracking
               constraint_violations_batch,  # shape: (bs, val_m, T, 5)
               infeasible_node_sum_batch,  # shape: (bs, val_m, T)
               equivalent_violating_demand_nodes_batch,
               equivalent_violating_backhaul_nodes_batch,
               equivalent_violating_l_nodes_batch,
               equivalent_violating_tw_nodes_batch,
               non_feasible_backhaul_nodes_total_batch,
               feasible_states_batch,  # shape: (bs, val_m, T)
               cost_batch,  # shape: (bs, val_m, T)
               removal_entropy_batch,  # shape: (bs, val_m, T)
               insertion_entropy_batch,  # shape: (bs, val_m, T)
               removal_ll_batch,  # shape: (bs, val_m, T)
               insertion_ll_batch,  # shape: (bs, val_m, T)
               mask_stats_batch,  # New mask stats
               )

        return out

    def start_inference(self, problem, val_dataset, tb_logger):
        # Extract dataset name from val_dataset string for logging purposes
        # Use the full relative path without file extension as unique dataset identifier
        if val_dataset:
            # Remove file extension and use relative path as dataset name
            dataset_name = os.path.splitext(val_dataset)[0]
        else:
            dataset_name = "unknown"
        # Use the full relative path without file extension as unique dataset identifier
        if val_dataset:
            # Remove file extension and use relative path as dataset name
            dataset_name = os.path.splitext(val_dataset)[0]
        else:
            dataset_name = "unknown"
        if self.opts.distributed:
            spawn(validate, nprocs=self.opts.world_size, args=(
                problem, self, val_dataset, tb_logger, True, None, dataset_name))
        else:
            validate(0, problem, self, val_dataset, tb_logger,
                     distributed=False, _id=None, dataset_name=dataset_name)

    def start_training(self, problem: VRP, val_dataset, tb_logger):
        if self.opts.distributed:
            spawn(train, nprocs=self.opts.world_size, args=(
                problem, self, val_dataset, tb_logger))
        else:
            train(0, problem, self, val_dataset, tb_logger)


def train(rank, problem, agent, val_dataset, tb_logger):

    opts = agent.opts
    logger_created_here = False
    warnings.filterwarnings("ignore")
    if opts.resume is None:
        torch.manual_seed(opts.seed)
        random.seed(opts.seed)
        np.random.seed(opts.seed)

    if opts.distributed:
        device = torch.device("cuda", rank)
        distributed.init_process_group(
            backend='nccl', world_size=opts.world_size, rank=rank)
        torch.cuda.set_device(rank)
        agent.actor.to(device)
        agent.critic.to(device)
        for state in agent.optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(device)

        agent.actor = torch.nn.parallel.DistributedDataParallel(agent.actor,
                                                                device_ids=[rank])
        if not opts.eval_only:
            agent.critic = torch.nn.parallel.DistributedDataParallel(agent.critic,
                                                                     device_ids=[rank])

    if rank == 0 and tb_logger is None:
        tb_logger = create_experiment_logger(opts, os.path.join(opts.log_dir, "{}_{}".format(opts.problem,
                                                                            opts.graph_size), opts.run_name), rank=rank)
        logger_created_here = tb_logger is not None
    if tb_logger is None:
        for state in agent.optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(opts.device)

    if opts.distributed:
        distributed.barrier()
    if rank == 0 and not opts.no_saving:
        agent.save('init')

    # Start the actual training loop
    batch_reward = None
    best_vals = []
    last_saved_epoch = opts.epoch_start - 1 if opts.epoch_start > 0 else None
    for epoch in range(opts.epoch_start, opts.epoch_end):

        agent.lr_scheduler.step(epoch)

        # Training mode
        if rank == 0:
            print('\n\n')
            print("|", format(f" Training epoch {epoch} ", "*^60"), "|")
            print("Training with actor lr={:.3e} critic lr={:.3e} for run {}".format(agent.optimizer.param_groups[0]['lr'],
                                                                                     agent.optimizer.param_groups[1]['lr'], opts.run_name), flush=True)
        # prepare training data
        training_dataset = make_training_dataset(problem, opts)
        if opts.distributed:
            train_sampler = DistributedSampler(training_dataset, shuffle=False)
            training_dataloader = DataLoader(training_dataset, batch_size=opts.batch_size // opts.world_size, shuffle=False,
                                             num_workers=0,
                                             pin_memory=True,
                                             sampler=train_sampler)
        else:
            training_dataloader = DataLoader(training_dataset, batch_size=opts.batch_size, shuffle=False,
                                             num_workers=0,
                                             pin_memory=True)

        # start training
        step = epoch * (opts.epoch_size // opts.batch_size)
        pbar = tqdm(total=(opts.K_epochs) * (opts.epoch_size // opts.batch_size) * (opts.T_train // opts.n_step), dynamic_ncols=True,
                    disable=opts.no_progress_bar or rank != 0, desc='training',
                    bar_format='{l_bar}{bar:20}{r_bar}{bar:-20b}')

        for batch_id, batch in enumerate(training_dataloader):
            if batch_reward is None:
                batch_reward = []
                weights = 0
            else:
                batch_reward = torch.cat(batch_reward)
                if opts.distributed:
                    distributed.barrier()
                    batch_reward = gather_tensor_and_concat(
                        batch_reward.contiguous())
                    distributed.barrier()
                weights = batch_reward.mean()
                batch_reward = []

            train_batch(rank,
                        problem,
                        agent,
                        epoch,
                        step,
                        batch,
                        tb_logger,
                        opts,
                        pbar,
                        batch_reward,
                        weights
                        )
            step += 1

        pbar.close()

        # validate the new model
        if rank == 0:
            avg_cost = 0
            n_val = 0
            dataset_costs = []
            # Check if val_dataset is a list of datasets
            if val_dataset is not None:
                # Process each dataset separately
                for vd in val_dataset:
                    # Extract dataset name from val_dataset string for logging purposes
                    # Use the full relative path without file extension as unique dataset identifier
                    dataset_name = os.path.splitext(vd)[0] if vd else "unknown"
                    cost = validate(rank, problem, agent, vd, tb_logger,
                                    _id=epoch, dataset_name=dataset_name)
                    avg_cost += cost
                    dataset_costs.append(cost)
                    n_val += 1
            else:
                # Single dataset case (legacy support)
                dataset_name = os.path.splitext(
                    val_dataset)[0] if val_dataset else "unknown"
                cost = validate(rank, problem, agent, val_dataset, tb_logger,
                                _id=epoch, dataset_name=dataset_name)
                avg_cost += cost
                dataset_costs.append(cost)
                n_val += 1

            if n_val > 0:
                avg_cost /= n_val

                # Extra aggregate logging for multi-dataset validation.
                if tb_logger is not None and len(dataset_costs) > 1:
                    tb_logger.add_scalar(
                        'validation/avg_best_cost_all_datasets',
                        float(np.mean(dataset_costs)),
                        epoch
                    )

                best_vals.append((avg_cost, epoch))
                best_vals.sort(key=lambda x: x[0])

                if not opts.no_saving:
                    agent.save(epoch)

                    top_5_epochs = [x[1] for x in best_vals[:5]]
                    if last_saved_epoch is not None and last_saved_epoch not in top_5_epochs and last_saved_epoch != epoch:
                        path = os.path.join(
                            agent.opts.save_dir, 'epoch-{}.pt'.format(last_saved_epoch))
                        if os.path.exists(path):
                            os.remove(path)
                    last_saved_epoch = epoch

                if len(best_vals) > 5:
                    discard = best_vals.pop(-1)
                    discard_epoch = discard[1]
                    if discard_epoch != epoch:
                        path = os.path.join(
                            agent.opts.save_dir, 'epoch-{}.pt'.format(discard_epoch))
                        if os.path.exists(path):
                            os.remove(path)

        # syn
        if opts.distributed:
            distributed.barrier()

        if logger_created_here and tb_logger is not None:
            tb_logger.close()


def train_batch(
        rank,
        problem,
        agent,
        epoch,
        step,
        batch,
        tb_logger: SummaryWriter,
        opts,
        pbar,
        batch_reward,
        weights
):
    # params for training
    gamma = opts.gamma
    n_step = opts.n_step
    T = opts.T_train
    K_epochs = opts.K_epochs
    eps_clip = opts.eps_clip

    # prepare the instances
    batch = move_to(batch, rank) if opts.distributed else move_to(
        batch, opts.device)  # batch_size, graph_size, 2
    batch_feature: torch.Tensor = problem.input_feature_encoding(batch).cuda(
    ) if opts.distributed else move_to(problem.input_feature_encoding(batch), opts.device)  # type:ignore
    bs, gs, _ = batch_feature.size()

    # initial solution
    solution: torch.Tensor = move_to(problem.get_initial_solutions(batch), rank) if opts.distributed else move_to(
        problem.get_initial_solutions(batch), opts.device)  # type:ignore
    solution_best = solution.clone()

    # preapare input
    obj, context = problem.get_costs(batch, solution, get_context=True)
    obj = torch.cat((obj[:, None], obj[:, None], obj[:, None]), -1).clone()
    context2 = torch.zeros(bs, 9).to(solution.device)
    context2[:, -1] = 1
    feasibility_history = torch.tensor(
        feasibility_history_base).view(-1, total_history).expand(bs, total_history).to(obj.device)
    action = None
    last_action = None

    # CL stage
    agent.eval()
    problem.eval()
    for w in range(int(epoch // opts.warm_up)):
        # get model output
        action, _, _, _ = agent.actor(problem,
                                      batch,
                                      batch_feature,
                                      solution,
                                      context,
                                      context2,
                                      last_action)
        last_action = action.clone()
        # state transient
        solution, rewards, obj, feasibility_history, context, context2, info = problem.step(
            batch, solution, action, obj, feasibility_history, w, weights=0)
        index = rewards[:, 0] > 0.0
        solution_best[index] = solution[index].clone()

    # re-init input
    solution = solution_best.clone()
    obj, context = problem.get_costs(
        batch, solution, get_context=True, check_full_feasibility=True)
    obj = torch.cat((obj[:, None], obj[:, None], obj[:, None]), -1).clone()
    context2 = torch.zeros(bs, 9).to(solution.device)
    context2[:, -1] = 1
    feasibility_history = torch.tensor(
        feasibility_history_base).view(-1, total_history).expand(bs, total_history).to(obj.device)
    action = None
    last_action = None
    initial_cost = obj.clone()

    agent.train()
    problem.train()

    # sample trajectory
    t = 0
    memory = Memory()
    mask_stats_total = None
    while t < T:

        t_s = t
        total_cost = 0
        total_cost_wo_feasible = 0
        entropy = []
        bl_val_detached = []
        bl_val = []
        if last_action is not None:
            memory.actions.append(last_action.clone())
        else:
            memory.actions.append(None)

        while t - t_s < n_step and not (t == T):
            # pass actor
            memory.states.append(solution.clone())
            if context is not None:
                if isinstance(context, Context):
                    memory.context.append(context.clone())
                else:
                    memory.context.append(tuple(t.clone() for t in context))
                memory.context2.append(context2.clone())
            else:
                memory.context.append(None)
                memory.context2.append(None)

            action, log_lh, _to_critic, entro_p, mask_stats = agent.actor(problem,
                                                                          batch,
                                                                          batch_feature,
                                                                          solution,
                                                                          context,
                                                                          context2,
                                                                          last_action,
                                                                          require_entropy=True,
                                                                          to_critic=True)
            last_action = action.clone()

            if mask_stats is not None:
                if mask_stats_total is None:
                    mask_stats_total = {k: [v.clone()]
                                        for k, v in mask_stats.items()}
                else:
                    for k, v in mask_stats.items():
                        mask_stats_total[k].append(v.clone())

            memory.actions.append(action.clone())
            memory.logprobs.append(log_lh.clone())
            memory.obj.append(obj.clone())
            entropy.append(entro_p.clone())

            # pass critic
            baseline_val_detached, baseline_val = agent.critic(
                _to_critic, obj, context2)
            bl_val_detached.append(baseline_val_detached.clone())
            bl_val.append(baseline_val.clone())

            # state transient
            solution, rewards, obj, feasibility_history, context, context2, info = problem.step(batch,
                                                                                                solution,
                                                                                                action,
                                                                                                obj,
                                                                                                feasibility_history,
                                                                                                t,
                                                                                                weights=weights)
            batch_reward.append(rewards[:, 0].clone())
            memory.rewards.append(rewards.clone())

            total_cost = total_cost + obj[:, 1]
            total_cost_wo_feasible = total_cost_wo_feasible + obj[:, 2]

            # next
            t = t + 1

        # store info
        t_time = t - t_s
        total_cost = total_cost / t_time
        total_cost_wo_feasible = total_cost_wo_feasible / t_time

        # convert list to tensor
        old_logprobs = torch.stack(memory.logprobs).sum(1).detach().view(-1)
        old_obj = torch.stack(memory.obj)
        old_value = None

        if mask_stats_total is not None:
            mask_stats_avg = {k: torch.stack(v).float().mean(
                0) for k, v in mask_stats_total.items()}
        else:
            mask_stats_avg = None

        # Optimize ppo policy for K mini-epochs:
        for _k in range(K_epochs):

            current_step = int(step * T / n_step * K_epochs +
                               (t-1)//n_step * K_epochs + _k)

            if _k == 0:

                logprobs = memory.logprobs

            else:

                # Evaluating old actions and values :
                logprobs = []
                entropy = []
                bl_val_detached = []
                bl_val = []

                for tt in range(t_time):
                    # get new action_prob
                    action_tt, log_p, _to_critic, entro_p, _ = agent.actor(problem,
                                                                           batch,
                                                                           batch_feature,
                                                                           memory.states[tt],
                                                                           memory.context[tt],
                                                                           memory.context2[tt],
                                                                           last_action=memory.actions[tt],
                                                                           fixed_action=memory.actions[tt+1],
                                                                           require_entropy=True,  # take same action
                                                                           to_critic=True)

                    assert (action_tt == memory.actions[tt+1]).all()
                    logprobs.append(log_p.clone())  # Add .clone()
                    entropy.append(entro_p.clone())  # Add .clone()
                    # Clone tensor to prevent CUDA Graphs overwriting
                    _to_critic_cloned = _to_critic.clone()
                    baseline_val_detached, baseline_val = agent.critic(
                        _to_critic_cloned, old_obj[tt], memory.context2[tt])
                    bl_val_detached.append(
                        baseline_val_detached.clone())  # Add .clone()
                    bl_val.append(baseline_val.clone())  # Add .clone()
            logprobs = torch.stack(logprobs).sum(1).view(-1)
            entropy = torch.stack(entropy)  # type: ignore
            bl_val_detached = torch.stack(bl_val_detached)  # type: ignore
            bl_val = torch.stack(bl_val)

            # get traget value for critic
            Reward = []
            reward_reversed = memory.rewards[::-1]
            c_cost_logger = torch.tensor(0.) if weights == 0 else (
                torch.stack(memory.rewards)[:, :, 1].mean()/weights*-1)

            # estimate return
            new_to_critic = agent.actor(
                problem, batch, batch_feature, solution, context, context2, None, only_critic=True)
            # Clone tensor to prevent CUDA Graphs overwriting
            new_to_critic = new_to_critic.clone()
            R = agent.critic(new_to_critic, obj, context2)[0]
            for r in range(len(reward_reversed)):
                R = R * gamma + reward_reversed[r]
                Reward.append(R.clone())

            # clip the target:
            Reward = torch.stack(Reward[::-1], 0)  # n_step, bs, 3

            # Finding the ratio (pi_theta / pi_theta__old):
            ratios = torch.exp(logprobs - old_logprobs.detach())

            # Finding Surrogate Loss:
            advantages = (Reward.sum(-1) - bl_val_detached.sum(-1)).view(-1)

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-eps_clip, 1+eps_clip) * advantages

            reinforce_loss = - torch.min(surr1, surr2).mean()

            # define baseline loss
            if old_value is None:
                baseline_loss = ((bl_val - Reward) ** 2).sum(-1).mean()
                old_value = bl_val.detach()
            else:
                vpredclipped = old_value + \
                    torch.clamp(bl_val - old_value, - eps_clip, eps_clip)
                baseline_loss = torch.max(
                    ((bl_val - Reward) ** 2).sum(-1),
                    ((vpredclipped - Reward) ** 2).sum(-1)
                ).mean()

            # check K-L divergence
            approx_kl_divergence = (.5 * (old_logprobs.detach() -
                                    logprobs) ** 2).mean().detach()
            approx_kl_divergence[torch.isinf(approx_kl_divergence)] = 0

            # calculate loss
            loss = baseline_loss + reinforce_loss

            # update gradient step
            agent.optimizer.zero_grad()
            loss.backward()

            # Clip gradient norm and get (clipped) gradient norms for logging
            grad_norms = clip_grad_norms(
                agent.optimizer.param_groups, opts.max_grad_norm)

            # perform gradient descent
            agent.optimizer.step()

            # Logging to tensorboard
            if rank == 0 and tb_logger is not None:
                if _k == 0 and current_step % opts.log_step == 0:
                    log_to_tb_train(tb_logger, agent, Reward, ratios, bl_val_detached, total_cost, total_cost_wo_feasible, grad_norms, entropy, approx_kl_divergence,
                                    reinforce_loss, baseline_loss, c_cost_logger, weights, memory.logprobs, initial_cost, info, current_step + 1, mask_stats=mask_stats_avg)

            if rank == 0:
                pbar.update(1)

        # end update
        memory.clear_memory()
        mask_stats_total = None
