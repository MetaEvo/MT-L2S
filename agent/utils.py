import time
import torch
import os
from tqdm import tqdm
import random
import numpy as np
from utils.logger import log_to_screen, log_to_tb_val
from utils.experiment_logger import create_experiment_logger
from utils.datasets import make_validation_dataset
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler


def gather_tensor_and_concat(tensor):
    gather_t = [torch.ones_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gather_t, tensor)
    return torch.cat(gather_t)


def validate(rank, problem, agent, val_dataset, tb_logger, distributed=False, _id=None, dataset_name=None):

    # Validate mode
    opts = agent.opts
    logger_created_here = False
    # Use dataset_name if provided, otherwise use the filename
    current_dataset_name = dataset_name or val_dataset or "unknown"
    if rank == 0:
        print(
            f'\nValidating on dataset: {current_dataset_name}...', flush=True)
    agent.eval()
    problem.eval()
    if opts.eval_only:
        torch.manual_seed(opts.seed)
        random.seed(opts.seed)
        np.random.seed(opts.seed)

    try:
        val_dataset = make_validation_dataset(problem, opts, val_dataset)
    except Exception as e:
        if rank == 0:
            print(f"Error loading dataset {current_dataset_name}: {str(e)}")
            print(f"Skipping dataset {current_dataset_name}")
        return

    if distributed and opts.distributed:
        device = torch.device("cuda", rank)
        dist.init_process_group(
            backend='nccl', world_size=opts.world_size, rank=rank)
        torch.cuda.set_device(rank)
        agent.actor.to(device)
        agent.actor = torch.nn.parallel.DistributedDataParallel(
            agent.actor, device_ids=[rank])
        if rank == 0 and tb_logger is None:
            tb_logger = create_experiment_logger(opts, os.path.join(opts.log_dir, "{}_{}".format(opts.problem,
                                                                                opts.graph_size), opts.run_name), rank=rank)
            logger_created_here = tb_logger is not None
        assert opts.val_batch_size % opts.world_size == 0
        train_sampler = DistributedSampler(val_dataset, shuffle=False)
        val_dataloader = DataLoader(val_dataset, batch_size=opts.val_batch_size // opts.world_size, shuffle=False,
                                    num_workers=0,
                                    pin_memory=True,
                                    sampler=train_sampler)
    else:
        val_dataloader = DataLoader(val_dataset, batch_size=opts.val_batch_size, shuffle=False,
                                    num_workers=0,
                                    pin_memory=True)

    s_time = time.time()

    bv = []
    obj_history = []
    r = []
    constraint_violations = []
    infeasible_node_sum = []
    equivalent_violating_demand_nodes = []
    equivalent_violating_backhaul_nodes = []
    equivalent_violating_l_nodes = []
    equivalent_violating_tw_nodes = []
    non_feasible_backhaul_nodes_total = []
    removal_entropy = []
    insertion_entropy = []
    removal_ll = []
    insertion_ll = []
    mask_stats = []

    feasible_states = []
    cost_history = []
    problem_types = []

    # Initialize info list to store the renamed variable
    info = []

    for batch in tqdm(val_dataloader, desc='inference', dynamic_ncols=True):
        problem_type = batch.get('problem_type')
        if problem_type is None:
            # Backward compatibility: legacy CVRP/TSP pickle datasets may not carry problem_type.
            bs = batch['coordinates'].size(0)
            problem_type = torch.zeros(bs, 4, dtype=torch.bool)
        problem_types.append(problem_type)
        bv_, obj_history_, r_, info_, cv_, infeasible_node_sum_, eq_viol_demand_, eq_viol_backhaul_, eq_viol_l_, eq_viol_tw_, non_feasible_backhaul_nodes_total_, fs_, ch_, removal_entropy_, insertion_entropy_, removal_ll_, insertion_ll_, mask_stats_ = agent.rollout(problem,
                                                                                                                                                                                                                                                                          T=opts.T_max,
                                                                                                                                                                                                                                                                          val_m=opts.val_m,
                                                                                                                                                                                                                                                                          stall_limit=opts.stall_limit,
                                                                                                                                                                                                                                                                          best_reset_limit=getattr(opts, 'best_reset_limit', 0),
                                                                                                                                                                                                                                                                          batch=batch,
                                                                                                                                                                                                                                                                          record=opts.record,
                                                                                                                                                                                                                                                                          show_bar=rank == 0)
        bv.append(bv_)
        obj_history.append(obj_history_)
        r.append(r_)
        info.append(info_)
        constraint_violations.append(cv_)
        infeasible_node_sum.append(infeasible_node_sum_)
        equivalent_violating_demand_nodes.append(eq_viol_demand_)
        equivalent_violating_backhaul_nodes.append(eq_viol_backhaul_)
        equivalent_violating_l_nodes.append(eq_viol_l_)
        equivalent_violating_tw_nodes.append(eq_viol_tw_)
        non_feasible_backhaul_nodes_total.append(
            non_feasible_backhaul_nodes_total_)
        removal_entropy.append(removal_entropy_)
        insertion_entropy.append(insertion_entropy_)
        removal_ll.append(removal_ll_)
        insertion_ll.append(insertion_ll_)
        mask_stats.append(mask_stats_)

        feasible_states.append(fs_)
        cost_history.append(ch_)

    bv = torch.cat(bv, 0)
    obj_history = torch.cat(obj_history, 0)
    r = torch.cat(r, 0)
    problem_types = torch.cat(problem_types, 0)
    # shape: (total_bs, val_m, T, 5)
    if len(constraint_violations) > 0 and constraint_violations[0] is not None:
        constraint_violations = torch.cat(constraint_violations, 0)
        # shape: (total_bs, val_m, T)
        infeasible_node_sum = torch.cat(infeasible_node_sum, 0)
        equivalent_violating_demand_nodes = torch.cat(
            equivalent_violating_demand_nodes, 0)
        equivalent_violating_backhaul_nodes = torch.cat(
            equivalent_violating_backhaul_nodes, 0)
        equivalent_violating_l_nodes = torch.cat(
            equivalent_violating_l_nodes, 0)
        equivalent_violating_tw_nodes = torch.cat(
            equivalent_violating_tw_nodes, 0)
        non_feasible_backhaul_nodes_total = torch.cat(
            non_feasible_backhaul_nodes_total, 0)
        # shape: (total_bs, val_m, T)
        removal_entropy = torch.cat(removal_entropy, 0)
        # shape: (total_bs, val_m, T)
        insertion_entropy = torch.cat(insertion_entropy, 0)
        removal_ll = torch.cat(removal_ll, 0)  # shape: (total_bs, val_m, T)
        # shape: (total_bs, val_m, T)
        insertion_ll = torch.cat(insertion_ll, 0)
        # shape: (total_bs, val_m, T)
        feasible_states = torch.cat(feasible_states, 0)
        # shape: (total_bs, val_m, T)
        cost_history = torch.cat(cost_history, 0)
    else:
        constraint_violations = None
        infeasible_node_sum = None
        equivalent_violating_demand_nodes = None
        equivalent_violating_backhaul_nodes = None
        equivalent_violating_l_nodes = None
        equivalent_violating_tw_nodes = None
        non_feasible_backhaul_nodes_total = None
        removal_entropy = None
        insertion_entropy = None
        removal_ll = None
        insertion_ll = None
        feasible_states = None
        cost_history = None

    if mask_stats[0] is not None:
        mask_stats_aggregated = {
            k: torch.cat([batch_stats[k] for batch_stats in mask_stats], 0)
            for k in mask_stats[0].keys()
        }
    else:
        mask_stats_aggregated = None

    # Aggregate info variable (recorded solution history data)
    if opts.record:
        if len(info) > 0 and info[0] is not None:
            # Get number of time steps from the first batch's solution history
            num_steps = len(info[0][0])
            # Initialize aggregated lists
            aggregated_solution_history = []
            aggregated_solution_best_history = []
            aggregated_feasible_history_recorded = []

            # Concatenate each time step across all batches
            for t in range(num_steps):
                # Solution history aggregation
                sol_hist_t = torch.cat(
                    [batch_info[0][t] for batch_info in info if batch_info is not None], 0)
                aggregated_solution_history.append(sol_hist_t)

                # Solution best history aggregation
                sol_best_hist_t = torch.cat(
                    [batch_info[1][t] for batch_info in info if batch_info is not None], 0)
                aggregated_solution_best_history.append(sol_best_hist_t)

                # Feasible history recorded aggregation
                feas_hist_t = torch.cat(
                    [batch_info[2][t] for batch_info in info if batch_info is not None], 0)
                aggregated_feasible_history_recorded.append(feas_hist_t)

            # Create aggregated info tuple
            info_aggregated = (aggregated_solution_history,
                               aggregated_solution_best_history, aggregated_feasible_history_recorded)
        else:
            info_aggregated = None
    else:
        info_aggregated = None

    if distributed and opts.distributed:
        dist.barrier()
        initial_cost = gather_tensor_and_concat(
            obj_history[:, 0, 0].contiguous())
        time_used = gather_tensor_and_concat(
            torch.tensor([time.time() - s_time]).cuda())
        bv = gather_tensor_and_concat(bv.contiguous())
        costs_history = gather_tensor_and_concat(
            obj_history[:, :, 0].contiguous())
        search_history = gather_tensor_and_concat(
            obj_history[:, :, 1].contiguous())
        soft_search_history = gather_tensor_and_concat(
            obj_history[:, :, 2].contiguous())
        reward = gather_tensor_and_concat(r.contiguous())
        problem_types = gather_tensor_and_concat(problem_types.contiguous())

        # Gather new data
        if constraint_violations is not None:
            constraint_violations = gather_tensor_and_concat(
                constraint_violations.contiguous())
            infeasible_node_sum = gather_tensor_and_concat(
                infeasible_node_sum.contiguous())
            equivalent_violating_demand_nodes = gather_tensor_and_concat(
                equivalent_violating_demand_nodes.contiguous())
            equivalent_violating_backhaul_nodes = gather_tensor_and_concat(
                equivalent_violating_backhaul_nodes.contiguous())
            equivalent_violating_l_nodes = gather_tensor_and_concat(
                equivalent_violating_l_nodes.contiguous())
            equivalent_violating_tw_nodes = gather_tensor_and_concat(
                equivalent_violating_tw_nodes.contiguous())
            non_feasible_backhaul_nodes_total = gather_tensor_and_concat(
                non_feasible_backhaul_nodes_total.contiguous())
            removal_entropy = gather_tensor_and_concat(
                removal_entropy.contiguous())
            insertion_entropy = gather_tensor_and_concat(
                insertion_entropy.contiguous())
            removal_ll = gather_tensor_and_concat(removal_ll.contiguous())
            insertion_ll = gather_tensor_and_concat(insertion_ll.contiguous())

            feasible_states = gather_tensor_and_concat(
                feasible_states.contiguous())
            cost_history = gather_tensor_and_concat(cost_history.contiguous())

        if mask_stats_aggregated is not None:
            mask_stats_aggregated = {
                k: gather_tensor_and_concat(v.contiguous())
                for k, v in mask_stats_aggregated.items()
            }

        # Handle info aggregation in distributed case if record is enabled
        if opts.record and info_aggregated is not None:
            # For each of the three components in info_aggregated
            aggregated_solution_history_dist = []
            aggregated_solution_best_history_dist = []
            aggregated_feasible_history_recorded_dist = []

            # Get the number of time steps from the first component
            num_steps = len(info_aggregated[0])

            for t in range(num_steps):
                # Gather and concatenate solution history for this time step
                sol_hist_t = gather_tensor_and_concat(
                    info_aggregated[0][t].contiguous())
                aggregated_solution_history_dist.append(sol_hist_t)

                # Gather and concatenate solution best history for this time step
                sol_best_hist_t = gather_tensor_and_concat(
                    info_aggregated[1][t].contiguous())
                aggregated_solution_best_history_dist.append(sol_best_hist_t)

                # Gather and concatenate feasible history recorded for this time step
                feas_hist_t = gather_tensor_and_concat(
                    info_aggregated[2][t].contiguous())
                aggregated_feasible_history_recorded_dist.append(feas_hist_t)

            # Update info_aggregated with distributed-gathered data
            info_aggregated = (aggregated_solution_history_dist,
                               aggregated_solution_best_history_dist, aggregated_feasible_history_recorded_dist)

        dist.barrier()
    else:
        initial_cost = obj_history[:, 0, 0]  # bs
        time_used = torch.tensor([time.time() - s_time])  # bs
        bv = bv
        costs_history = obj_history[:, :, 0]
        search_history = obj_history[:, :, 1]
        soft_search_history = obj_history[:, :, 2]

        reward = r
        # New data already concatenated

    # save search history in csv
    if rank == 0 and opts.eval_only:
        # Ensure log directory exists
        log_dir = os.path.join(
            opts.log_dir, f"{opts.problem}_{opts.graph_size}", opts.run_name)
        os.makedirs(log_dir, exist_ok=True)

        # Prepare filename
        sanitized_dataset_name = current_dataset_name.replace(
            '/', '_').replace('\\', '_')
        epoch_str = f"epoch_{_id}" if _id is not None else "no_epoch"
        csv_filename = f"search_history_{sanitized_dataset_name}_{epoch_str}.csv"
        csv_filepath = os.path.join(log_dir, csv_filename)

        # Convert to numpy and save
        search_history_np = search_history.cpu().numpy()
        np.savetxt(csv_filepath, search_history_np, delimiter=",")
        print(f"Search history saved to {csv_filepath}")

    # log to screen
    if rank == 0:
        print(f"\n=== Results for dataset: {current_dataset_name} ===")
        log_to_screen(time_used,
                      initial_cost,
                      bv,
                      reward,
                      costs_history,
                      search_history,
                      batch_size=opts.val_size,
                      T=opts.T_max)

    # log to tb
    if rank == 0 and tb_logger is not None:
        log_to_tb_val(tb_logger,
                      time_used,
                      initial_cost,
                      bv,
                      reward,
                      costs_history,
                      search_history,
                      val_size=opts.val_size,
                      T=opts.T_max,
                      epoch=_id,
                      dataset_name=current_dataset_name,
                      constraint_violations=constraint_violations,
                      infeasible_node_sum=infeasible_node_sum,
                      equivalent_violating_demand_nodes=equivalent_violating_demand_nodes,
                      equivalent_violating_backhaul_nodes=equivalent_violating_backhaul_nodes,
                      equivalent_violating_l_nodes=equivalent_violating_l_nodes,
                      equivalent_violating_tw_nodes=equivalent_violating_tw_nodes,
                      non_feasible_backhaul_nodes_total=non_feasible_backhaul_nodes_total,
                      removal_entropy=removal_entropy,
                      insertion_entropy=insertion_entropy,
                      removal_ll=removal_ll,
                      insertion_ll=insertion_ll,
                      feasible_states=feasible_states,
                      soft_search_history=soft_search_history,
                      mask_stats=mask_stats_aggregated,
                      eval_only=opts.eval_only,
                      method=opts.method,
                      problem_types=problem_types)

    # Save optimal solutions to log folder when record and eval_only are true
    if opts.record and opts.eval_only and rank == 0:
        if info_aggregated is not None:
            # Get the final optimal solutions (last step of best solution history)
            final_optimal_solutions = info_aggregated[1][-1]
            final_optimal_solutions_np = final_optimal_solutions.cpu().numpy()

            # Create log directory path with dataset name
            log_dir = os.path.join(opts.log_dir, f"{opts.problem}_{opts.graph_size}",
                                   opts.run_name, current_dataset_name.replace('/', '_').replace('\\', '_'))
            os.makedirs(log_dir, exist_ok=True)

            # Generate filename with timestamp, epoch info and dataset name
            timestamp = int(time.time())
            epoch_str = f"epoch_{_id}" if _id is not None else "no_epoch"
            # Fix: Move backslash replacement outside f-string
            sanitized_dataset_name = current_dataset_name.replace(
                '/', '_').replace('\\', '_')
            filename = f"optimal_solutions_{sanitized_dataset_name}_{epoch_str}_{timestamp}.txt"
            filepath = os.path.join(log_dir, filename)

            # Save the solutions in a clear format
            with open(filepath, 'w') as f:
                f.write(f"Optimal Solutions Log\n")
                f.write(f"Problem: {opts.problem}\n")
                f.write(f"Graph Size: {opts.graph_size}\n")
                f.write(f"Dataset: {current_dataset_name}\n")
                f.write(f"Epoch: {_id}\n")
                f.write(f"Timestamp: {timestamp}\n")
                f.write(
                    f"Number of Solutions: {final_optimal_solutions_np.shape[0]}\n")
                f.write(
                    f"Solution Shape: {final_optimal_solutions_np.shape}\n")
                f.write("\n" + "="*50 + "\n\n")

                # Write each solution
                for i, solution in enumerate(final_optimal_solutions_np):
                    f.write(f"Solution {i+1}:\n")
                    f.write(f"{solution.tolist()}\n\n")

            print(
                f"\nOptimal solutions for dataset {current_dataset_name} saved to: {filepath}")

    if logger_created_here and tb_logger is not None:
        tb_logger.close()

    return bv.mean().item()
