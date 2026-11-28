import torch
import math


def log_to_screen(time_used, init_value, best_value, reward, costs_history, search_history, batch_size, T):
    # reward
    reward = reward.sum(-1)
    print('\n', '-'*60)
    print('Avg total reward:'.center(35), '{:<10f} +- {:<10f}'.format(
        reward.sum(1).mean(), torch.std(reward.sum(1)) / math.sqrt(batch_size)))
    print('Avg step reward:'.center(35), '{:<10f} +- {:<10f}'.format(
        reward.mean(), torch.std(reward) / math.sqrt(batch_size)))

    # cost
    print('-'*60)
    print('Avg init cost:'.center(35), '{:<10f} +- {:<10f}'.format(
        init_value.mean(), torch.std(init_value) / math.sqrt(batch_size)))
    for per in range(500, T+1, 500):
        cost_ = costs_history[:, per]
        print(f'Avg cost after T={per} steps:'.center(35), '{:<10f} +- {:<10f}'.format(
            cost_.mean(),
            torch.std(cost_) / math.sqrt(batch_size)))
    # best cost
    print('-'*60)

    for per in range(500, T+1, 500):
        cost_ = search_history[:, per]
        print(f'Avg best cost after T={per} steps:'.center(35), '{:<10f} +- {:<10f}'.format(
            cost_.mean(),
            torch.std(cost_) / math.sqrt(batch_size)))
    print('Avg final best cost:'.center(35), '{:<10f} +- {:<10f}'.format(
        best_value.mean(), torch.std(best_value) / math.sqrt(batch_size)))

    # time
    print('-'*60)
    print('Avg used time:'.center(35), '{:f}s'.format(
        time_used.mean() / batch_size))
    print('-'*60, '\n')


def log_to_tb_train(tb_logger, agent, Reward, ratios, bl_val_detached, total_cost, total_cost_wo_feasible, grad_norms,
                    entropy, approx_kl_divergence, reinforce_loss, baseline_loss, c_cost_logger, weights, log_likelihood, initial_cost, info, mini_step, mask_stats=None):
    # tb_logger.add_scalar(
    #     'learnrate_pg', agent.optimizer.param_groups[0]['lr'], mini_step)
    tb_logger.add_scalar(
        'train/avg_cost', (total_cost).mean().item(), mini_step)
    tb_logger.add_scalar('train/avg_cost_wo_feasible',
                         (total_cost_wo_feasible).mean().item(), mini_step)
    tb_logger.add_scalar('train/target_return',
                         Reward.sum(-1).mean().item(), mini_step)
    tb_logger.add_scalar('train/training_reward',
                         Reward[..., 0].mean().item(), mini_step)
    tb_logger.add_scalar('train/training_regulation_reward',
                         Reward[..., 1].mean().item(), mini_step)
    tb_logger.add_scalar('train/training_bonus_reward',
                         Reward[..., 2].mean().item(), mini_step)

    if mask_stats is not None:
        mask_scalars = {k: v.mean().item() for k, v in mask_stats.items()}
        tb_logger.add_scalars('train/mask_violations_avg',
                              mask_scalars, mini_step)

    # tb_logger.add_scalar('train/ratios', ratios.mean().item(), mini_step)
    # tb_logger.add_scalar('train/init_cost', initial_cost.mean(), mini_step)
    # tb_logger.add_scalar('train/c_cost_logger',
    #                      c_cost_logger.item(), mini_step)
    # tb_logger.add_scalar('train/weights', weights, mini_step)
    # tb_logger.add_scalar('train/entropy', entropy.mean().item(), mini_step)
    # tb_logger.add_scalar('train/removal_entropy',
    #                      entropy[:, 0].mean().item(), mini_step)
    # tb_logger.add_scalar('train/insertion_entropy',
    #                      entropy[:, 1].mean().item(), mini_step)
    tb_logger.add_scalar('train/approx_kl_divergence',
                         approx_kl_divergence.item(), mini_step)
    # tb_logger.add_histogram('train/bl_val', bl_val_detached.cpu(), mini_step)
    tb_logger.add_scalar(
        'loss/total_loss', (reinforce_loss+baseline_loss).item(), mini_step)
    log_likelihood = torch.stack(log_likelihood)
    tb_logger.add_scalar(
        'loss/nll', -log_likelihood.sum(1).mean().item(), mini_step)
    if agent.opts.method == 'remove_reinsert':
        tb_logger.add_scalar('loss/removal_nll', -
                             log_likelihood[:, 0].sum(1).mean().item(), mini_step)
        tb_logger.add_scalar('loss/insertion_nll', -
                             log_likelihood[:, 1].sum(1).mean().item(), mini_step)
    tb_logger.add_scalar('loss/actor_loss', reinforce_loss.item(), mini_step)
    tb_logger.add_scalar('loss/critic_loss', baseline_loss.item(), mini_step)
    grad_norms, grad_norms_clipped = grad_norms
    tb_logger.add_scalar('grad/actor', grad_norms[0], mini_step)
    tb_logger.add_scalar('grad_clipped/actor',
                         grad_norms_clipped[0], mini_step)
    tb_logger.add_scalar('grad/critic', grad_norms[1], mini_step)
    tb_logger.add_scalar('grad_clipped/critic',
                         grad_norms_clipped[1], mini_step)
    if info is not None:
        tb_logger.add_scalar('info/if_if', info[0].mean(), mini_step)
        tb_logger.add_scalar('info/if_f', info[1].mean(), mini_step)
        tb_logger.add_scalar('info/f_if', info[2].mean(), mini_step)
        tb_logger.add_scalar('info/f_f', info[3].mean(), mini_step)
        tb_logger.add_scalar('info/if_if_2', info[4].mean(), mini_step)
        tb_logger.add_scalar('info/if_f_2', info[5].mean(), mini_step)
        tb_logger.add_scalar('info/f_if_2', info[6].mean(), mini_step)
        tb_logger.add_scalar('info/f_f_2', info[7].mean(), mini_step)

        # Log constraint violations
        if len(info) >= 15:  # Check if info contains constraint violation data
            # non_feasible_items: shape (bs, 5)
            constraint_violations = info[-7]
            # shape: (bs, 5) - number of violated nodes per constraint type
            non_feasible_nodes = info[-6]
            equivalent_violating_demand_nodes = info[-5]
            equivalent_violating_backhaul_nodes = info[-4]
            equivalent_violating_l_nodes = info[-3]
            equivalent_violating_tw_nodes = info[-2]
            non_feasible_backhaul_nodes_total = info[-1]

            tb_logger.add_scalar('train/equivalent_violating_demand_nodes',
                                 equivalent_violating_demand_nodes.mean(), mini_step)
            tb_logger.add_scalar('train/equivalent_violating_backhaul_nodes',
                                 equivalent_violating_backhaul_nodes.mean(), mini_step)
            tb_logger.add_scalar('train/equivalent_violating_l_nodes',
                                 equivalent_violating_l_nodes.mean(), mini_step)
            tb_logger.add_scalar('train/equivalent_violating_tw_nodes',
                                 equivalent_violating_tw_nodes.mean(), mini_step)
            tb_logger.add_scalar('train/non_feasible_backhaul_nodes_total',
                                 non_feasible_backhaul_nodes_total.float().mean(), mini_step)

            constraint_types = ['capacity', 'backhaul_capacity',
                                'route_time', 'time_window', 'backhaul_nodes']
        elif len(info) >= 14:  # Check if info contains constraint violation data
            # non_feasible_items: shape (bs, 5)
            constraint_violations = info[-6]
            # shape: (bs, 5) - number of violated nodes per constraint type
            non_feasible_nodes = info[-1]
            constraint_types = ['capacity', 'backhaul_capacity',
                                'route_time', 'time_window', 'backhaul_nodes']

            for i, constraint_type in enumerate(constraint_types):
                # Log average constraint violation
                avg_violation = constraint_violations[:, i].mean().item()
                tb_logger.add_scalar(
                    f'train/constraint_violation/{constraint_type}', avg_violation, mini_step)

                # Log violation fraction (number of instances with violation > 0)
                violation_fraction = (
                    constraint_violations[:, i] > 0).float().mean().item()
                tb_logger.add_scalar(
                    f'train/constraint_violation_fraction/{constraint_type}', violation_fraction, mini_step)

                if i < 4:
                    # Log average number of violated nodes per constraint type
                    avg_violated_nodes = non_feasible_nodes[:, i].float(
                    ).mean().item()
                    tb_logger.add_scalar(
                        f'train/violated_nodes/{constraint_type}', avg_violated_nodes, mini_step)


def log_to_tb_val(tb_logger, time_used, init_value, best_value, reward,
                  costs_history, search_history, val_size, T, epoch,
                  constraint_violations,
                  infeasible_node_sum,
                  equivalent_violating_demand_nodes,
                  equivalent_violating_backhaul_nodes,
                  equivalent_violating_l_nodes,
                  equivalent_violating_tw_nodes,
                  non_feasible_backhaul_nodes_total,
                  removal_entropy, insertion_entropy,
                  removal_ll, insertion_ll,
                  feasible_states, soft_search_history,
                  mask_stats=None,
                  dataset_name=None, eval_only=False,
                  method='remove_reinsert',
                  problem_types=None):

    is_tsp_dataset = dataset_name is not None and 'tsp' in dataset_name.lower()

    def get_problem_name(pt):
        if is_tsp_dataset:
            return 'TSP'
        name = "VRP"
        if pt[0]:
            name = "O" + name
        if pt[1]:
            name += "B"
        if pt[2]:
            name += "L"
        if pt[3]:
            name += "TW"
        if name == "VRP":
            name = "CVRP"
        return name

    def log_subset(prefix, indices=None):
        def s(data):
            if data is None:
                return None
            if indices is None:
                return data
            return data[indices]

        # Slice data
        _init_value = s(init_value)
        _best_value = s(best_value)
        _reward = s(reward)
        _costs_history = s(costs_history)
        _search_history = s(search_history)
        _constraint_violations = s(constraint_violations)
        _infeasible_node_sum = s(infeasible_node_sum)
        _equivalent_violating_demand_nodes = s(
            equivalent_violating_demand_nodes)
        _equivalent_violating_backhaul_nodes = s(
            equivalent_violating_backhaul_nodes)
        _equivalent_violating_l_nodes = s(equivalent_violating_l_nodes)
        _equivalent_violating_tw_nodes = s(equivalent_violating_tw_nodes)
        _non_feasible_backhaul_nodes_total = s(
            non_feasible_backhaul_nodes_total)
        _removal_entropy = s(removal_entropy)
        _insertion_entropy = s(insertion_entropy)
        _removal_ll = s(removal_ll)
        _insertion_ll = s(insertion_ll)
        _feasible_states = s(feasible_states)
        _mask_stats = None
        if mask_stats is not None:
            _mask_stats = {k: s(v) for k, v in mask_stats.items()}

        # Basic metrics
        if indices is None:  # Only log time for global
            tb_logger.add_scalar(f'{prefix}/avg_time',
                                 time_used.mean() / val_size, epoch)

        tb_logger.add_scalar(f'{prefix}/avg_total_reward',
                             _reward.sum(-1).sum(1).mean(), epoch)
        tb_logger.add_scalar(f'{prefix}/avg_step_reward',
                             _reward.sum(-1).mean(), epoch)
        tb_logger.add_scalar(f'{prefix}/avg_init_cost',
                             _init_value.mean(), epoch)
        tb_logger.add_scalar(f'{prefix}/avg_best_cost',
                             _best_value.mean(), epoch)

        # Log equivalent violating nodes
        if _constraint_violations is not None:
            tb_logger.add_scalar(f'{prefix}/avg_equivalent_violating_demand_nodes',
                                 _equivalent_violating_demand_nodes.mean(), epoch)
            tb_logger.add_scalar(f'{prefix}/avg_equivalent_violating_backhaul_nodes',
                                 _equivalent_violating_backhaul_nodes.mean(), epoch)
            tb_logger.add_scalar(f'{prefix}/avg_equivalent_violating_l_nodes',
                                 _equivalent_violating_l_nodes.mean(), epoch)
            tb_logger.add_scalar(f'{prefix}/avg_equivalent_violating_tw_nodes',
                                 _equivalent_violating_tw_nodes.mean(), epoch)
            tb_logger.add_scalar(f'{prefix}/avg_non_feasible_backhaul_nodes_total',
                                 _non_feasible_backhaul_nodes_total.float().mean(), epoch)

        # Reward breakdown
        tb_logger.add_scalar(f'{prefix}/avg_main_reward',
                             _reward[..., 0].sum(1).mean(), epoch)
        tb_logger.add_histogram(f'{prefix}/main_reward',
                                _reward[..., 0].mean(0), epoch)
        tb_logger.add_scalar(f'{prefix}/avg_regulation_reward',
                             _reward[..., 1].sum(1).mean(), epoch)
        tb_logger.add_histogram(
            f'{prefix}/regulation_reward', _reward[..., 1].mean(0), epoch)
        tb_logger.add_scalar(f'{prefix}/avg_bonus_reward',
                             _reward[..., 2].sum(1).mean(), epoch)
        tb_logger.add_histogram(f'{prefix}/bonus_reward',
                                _reward[..., 2].mean(0), epoch)

        # Cost at different percentages of T
        for per in range(20, 100, 20):
            cost_ = _costs_history[:, round(T * per / 100)]
            tb_logger.add_scalar(
                f'{prefix}/avg_.{per}_cost', cost_.mean(), epoch)

        if _feasible_states is not None:
            tb_logger.add_histogram(
                f'{prefix}/feasible_fraction', _feasible_states.float().mean((0, 1)), epoch)

        # Get time steps dimension
        num_time_steps = T
        if eval_only:
            # Sampling interval for curves to save space
            curve_sampling_interval = 20

            # Log mask violation curves in validation
            if _mask_stats is not None:
                num_steps = _costs_history.size(-1) - 1  # T
                for t in range(curve_sampling_interval - 1, num_steps, curve_sampling_interval):
                    mask_scalars = {k: v[..., t].float().mean().item()
                                    for k, v in _mask_stats.items()}
                    tb_logger.add_scalars(
                        f'{prefix}/mask_violations_avg_curve', mask_scalars, t + 1)

            # Log cost histories over time steps
            for t in range(curve_sampling_interval - 1, num_time_steps, curve_sampling_interval):
                # Log costs_history over time steps
                tb_logger.add_scalars(
                    f'{prefix}/costs_history_curve', {f'{epoch}': _costs_history[:, t].mean()}, t)
                if indices is None:  # Only log batch0 for global
                    tb_logger.add_scalars(f'{prefix}/costs_history_curve_batch0',
                                          {f'{epoch}': _costs_history[0, t].mean()}, t)

                # Log search_history over time steps
                tb_logger.add_scalars(
                    f'{prefix}/search_history_curve', {f'{epoch}': _search_history[:, t].mean()}, t)
                if indices is None:
                    tb_logger.add_scalars(f'{prefix}/search_history_curve_batch0',
                                          {f'{epoch}': _search_history[0, t].mean()}, t)

                if method == 'remove_reinsert' and t > 0 and _removal_entropy is not None:
                    # Log removal_entropy over time steps
                    tb_logger.add_scalars(
                        f'{prefix}/removal_entropy_curve', {f'{epoch}': _removal_entropy[..., t-1].mean()}, t)
                    if indices is None:
                        tb_logger.add_scalars(f'{prefix}/removal_entropy_curve_batch0',
                                              {f'{epoch}': _removal_entropy[0, 0, t-1].mean()}, t)

                    # Log insertion_entropy over time steps
                    tb_logger.add_scalars(f'{prefix}/insertion_entropy_curve',
                                          {f'{epoch}': _insertion_entropy[..., t-1].mean()}, t)
                    if indices is None:
                        tb_logger.add_scalars(f'{prefix}/insertion_entropy_curve_batch0',
                                              {f'{epoch}': _insertion_entropy[0, 0, t-1].mean()}, t)

                    # Log removal_ll over time steps
                    tb_logger.add_scalars(
                        f'{prefix}/removal_ll_curve', {f'{epoch}': _removal_ll[..., t-1].mean()}, t)
                    if indices is None:
                        tb_logger.add_scalars(
                            f'{prefix}/removal_ll_curve_batch0', {f'{epoch}': _removal_ll[0, 0, t-1].mean()}, t)

                    # Log insertion_ll over time steps
                    tb_logger.add_scalars(
                        f'{prefix}/insertion_ll_curve', {f'{epoch}': _insertion_ll[..., t-1].mean()}, t)
                    if indices is None:
                        tb_logger.add_scalars(
                            f'{prefix}/insertion_ll_curve_batch0', {f'{epoch}': _insertion_ll[0, 0, t-1].mean()}, t)

            # Constraint violation analysis
            constraint_types = ['capacity', 'backhaul_capacity',
                                'route_time', 'time_window', 'backhaul_nodes']

            if _constraint_violations is not None:
                for i, constraint_type in enumerate(constraint_types):
                    # Time-step curves
                    for t in range(curve_sampling_interval - 1, num_time_steps, curve_sampling_interval):
                        # Track for entire batch
                        tb_logger.add_scalars(
                            f'{prefix}/{constraint_type}_violation_curve',
                            {f'{epoch}': _constraint_violations[..., t, i].mean(
                            )},
                            t
                        )
                        tb_logger.add_scalars(
                            f'{prefix}/{constraint_type}_violation_fraction_curve',
                            {f'{epoch}': (
                                _constraint_violations[..., t, i] > 0).float().mean()},
                            t
                        )

                        if i < 4:
                            tb_logger.add_scalars(
                                f'{prefix}/{constraint_type}_infeasible_node_sum_curve',
                                {f'{epoch}': _infeasible_node_sum[..., t, i].float(
                                ).mean()},
                                t
                            )

                        if indices is None:  # Only log batch0 for global
                            # Track for batch[0] instance (new functionality)
                            tb_logger.add_scalars(
                                f'{prefix}/{constraint_type}_violation_curve_batch0',
                                {f'{epoch}': _constraint_violations[0, ..., t, i].mean(
                                )},
                                t
                            )
                            tb_logger.add_scalars(
                                f'{prefix}/{constraint_type}_violation_fraction_curve_batch0',
                                {f'{epoch}': (
                                    _constraint_violations[0, ..., t, i] > 0).float().mean()},
                                t
                            )

                            if i < 4:
                                tb_logger.add_scalars(
                                    f'{prefix}/{constraint_type}_infeasible_node_sum_curve_batch0',
                                    {f'{epoch}': _infeasible_node_sum[0, ..., t, i].float(
                                    ).mean()},
                                    t
                                )

    # Use dataset_name if provided, otherwise use default 'validation'
    prefix = f'validation/{dataset_name}' if dataset_name else 'validation'

    # Log global metrics
    log_subset(prefix)

    # Log per problem type metrics
    if problem_types is not None:
        unique_types = torch.unique(problem_types, dim=0)
        # Iterate over unique types
        for pt in unique_types:
            # Create mask for this problem type
            # Assuming problem_types is (bs, 4)
            mask = (problem_types == pt).all(dim=1)

            if not mask.any():
                continue

            name = get_problem_name(pt)
            sub_prefix = f"{prefix}/{name}"
            log_subset(sub_prefix, mask)
