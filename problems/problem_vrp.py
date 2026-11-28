from typing import List, Tuple
from torch.utils.data import Dataset
import torch
from torch import Tensor
import pickle
import os
from pathlib import Path
import numpy as np
from utils import augmentation
from utils.context import Context

try:
    import vrplib
except ImportError:  # pragma: no cover
    vrplib = None


CAPACITIES = {
    20: 30.,
    50: 40.,
    100: 50.,
    200: 70.,
}

EPSILON = {
    20: 0.33,
    50: 0.625,
    100: 1.0,
    200: 1.429
}

EPSILON_L = {  # epsilon #VRPTW修改：新增修改！！
    20: 0.481,
    50: 1.202,
    100: 2.405,
    200: 4.809,
}

EPSILON_TW = {  # epsilon #VRPTW修改：新增修改！！
    20: 0.74,
    50: 1.85,
    100: 3.7,
    200: 7.4,
}

EPSILON_B = {
    20: 1.0,
    50: 2.0,
    100: 5.0,
    200: 10.0,
}

total_history = 25  # (T_ES in the paper)


def _interpolate_scale_value(table: dict[int, float], p_size: int) -> float:
    if p_size in table:
        return table[p_size]

    sorted_sizes = sorted(table)
    if p_size <= sorted_sizes[0]:
        return table[sorted_sizes[0]]
    if p_size >= sorted_sizes[-1]:
        return table[sorted_sizes[-1]]

    lower_size = max(size for size in sorted_sizes if size < p_size)
    upper_size = min(size for size in sorted_sizes if size > p_size)
    lower_value = table[lower_size]
    upper_value = table[upper_size]
    ratio = (p_size - lower_size) / float(upper_size - lower_size)
    return lower_value + ratio * (upper_value - lower_value)


class VRP(object):
    def __init__(self, p_size, init_val_met='random', with_assert=False, DUMMY_RATE=0.5, k=5, with_bonus=0.05, with_regular=0.05, problem='vrp', method='k_opt', zeta=0.1, c_epsilon_weight=1.0, b_epsilon_weight=1.0, l_epsilon_weight=1.0, tw_epsilon_weight=1.0, soft_infeasible_threshold_union=False, epsilon_weight=1.0):
        self.method = method
        self.name = problem
        self.is_tsp = (self.name == 'tsp')
        # the number of real nodes plus dummy nodes in cvrp
        self.size = int(np.ceil(p_size * (1 + DUMMY_RATE)))
        self.real_size = p_size
        self.dummy_size = self.size - self.real_size
        self.init_val_met = init_val_met
        self.k_max = k
        self.state = 'eval'
        self.epsilon_weight = float(epsilon_weight)
        if not 0.0 <= self.epsilon_weight <= 1.0:
            raise ValueError(
                f'epsilon_weight must be in [0, 1], got {epsilon_weight}')
        if self.is_tsp:
            # TSP does not use epsilon-based soft-feasibility terms.
            self.epsilon = 0.0
            self.epsilon_l = 0.0
            self.epsilon_tw = 0.0
            self.epsilon_b = 0.0
        else:
            self.epsilon = (
                _interpolate_scale_value(EPSILON, p_size)
                * self.epsilon_weight
            )
            self.epsilon_l = (
                _interpolate_scale_value(EPSILON_L, p_size)
                * self.epsilon_weight
            )  # VRPTW修改
            self.epsilon_tw = (
                _interpolate_scale_value(EPSILON_TW, p_size)
                * self.epsilon_weight
            )  # VRPTW修改
            epsilon_b = _interpolate_scale_value(EPSILON_B, p_size)
            self.epsilon_b = 1.0 + (
                epsilon_b - 1.0) * self.epsilon_weight
        self.with_bonus = with_bonus
        self.with_regular = with_regular
        self.with_assert = with_assert
        self.zeta = zeta
        self.c_epsilon_weight = c_epsilon_weight
        self.b_epsilon_weight = b_epsilon_weight
        self.l_epsilon_weight = l_epsilon_weight
        self.tw_epsilon_weight = tw_epsilon_weight
        self.soft_infeasible_threshold_union = soft_infeasible_threshold_union
        assert self.real_size + self.dummy_size == self.size
        print(f'{self.name} with {p_size} nodes and {self.dummy_size} dummy depots (total {self.size}).\n',
              f'Regulation weight: {self.with_regular} Bonus weight: {self.with_bonus} Do assert: {self.with_assert}.\n',
              f'Zeta: {self.zeta}.\n',
              f'Soft infeasible threshold union: {self.soft_infeasible_threshold_union}.\n',
              f'Epsilon weight: {self.epsilon_weight}.\n',
              f'Weights - C: {self.c_epsilon_weight} B: {self.b_epsilon_weight} L: {self.l_epsilon_weight} TW: {self.tw_epsilon_weight}.\n',
              f'MAX {self.k_max}-opt.\n')

    def train(self):
        self.state = 'train'

    def eval(self):
        self.state = 'eval'

    def augment(self, batch, val_m, only_copy=False):  # VRPALL修改3：实例扩增
        bs, gs, dim = batch['coordinates'].size()
        if only_copy:
            coordinates = batch['coordinates'].unsqueeze(1).expand(
                bs, val_m, gs, dim).clone().reshape(-1, gs, dim)
        else:
            coordinates = batch['coordinates'].unsqueeze(
                1).expand(bs, val_m, gs, dim).clone()
            coordinates = augmentation(coordinates, val_m).reshape(-1, gs, dim)
        ###### 代码改######
        problem_type_raw = batch.get('problem_type')
        if problem_type_raw is None:
            # Backward compatibility for legacy CVRP datasets without problem_type.
            problem_type_raw = torch.zeros(bs, 4, dtype=torch.bool, device=batch['coordinates'].device)
        problem_type = problem_type_raw.unsqueeze(
            1).expand(bs, val_m, 4).clone().reshape(-1, 4)
        demand = batch['demand'].unsqueeze(1).expand(
            bs, val_m, -1).clone().reshape(bs*val_m, -1)
        tw_start = batch['tw_start'].unsqueeze(1).expand(
            bs, val_m, -1).clone().reshape(bs*val_m, -1)
        tw_end = batch['tw_end'].unsqueeze(1).expand(
            bs, val_m, -1).clone().reshape(bs*val_m, -1)
        service_time = batch['service_time'].unsqueeze(1).expand(
            bs, val_m, -1).clone().reshape(bs*val_m, -1)
        l_depot_end = batch['l_depot_end'].unsqueeze(1).expand(
            bs, val_m, -1).clone().reshape(bs*val_m, -1)
        external_actions = None
        if 'external_actions' in batch:
            external_actions = batch['external_actions'].unsqueeze(1).expand(
                bs, val_m, -1).clone().reshape(bs * val_m, -1)
        full_customer_coordinates = None
        full_customer_demand = None
        full_customer_tw_start = None
        full_customer_tw_end = None
        full_customer_service_time = None
        if 'full_customer_coordinates' in batch:
            full_customer_coordinates = batch['full_customer_coordinates'].unsqueeze(1).expand(
                bs, val_m, -1, -1).clone().reshape(bs * val_m, -1, dim)
            full_customer_demand = batch['full_customer_demand'].unsqueeze(1).expand(
                bs, val_m, -1).clone().reshape(bs * val_m, -1)
            full_customer_tw_start = batch['full_customer_tw_start'].unsqueeze(1).expand(
                bs, val_m, -1).clone().reshape(bs * val_m, -1)
            full_customer_tw_end = batch['full_customer_tw_end'].unsqueeze(1).expand(
                bs, val_m, -1).clone().reshape(bs * val_m, -1)
            full_customer_service_time = batch['full_customer_service_time'].unsqueeze(1).expand(
                bs, val_m, -1).clone().reshape(bs * val_m, -1)

        out = {'problem_type': problem_type,
               'coordinates': coordinates,
               'demand': demand,
               'tw_start': tw_start,
               'tw_end': tw_end,
               'service_time': service_time,
               'l_depot_end': l_depot_end
               }
        if external_actions is not None:
            out['external_actions'] = external_actions
        if full_customer_coordinates is not None:
            out['full_customer_coordinates'] = full_customer_coordinates
            out['full_customer_demand'] = full_customer_demand
            out['full_customer_tw_start'] = full_customer_tw_start
            out['full_customer_tw_end'] = full_customer_tw_end
            out['full_customer_service_time'] = full_customer_service_time
        return out

    def input_feature_encoding(self, batch):
        """
        Encode input features based on the problem type for the VRP model.

        Args:
            batch (dict): Dictionary containing batch data with the following keys:
                - 'problem_type' (Tensor): Problem type tensor of shape (batch_size, 4) where each dimension indicates:
                    [0]: Whether the route is open (O)
                    [1]: Whether backhaul is included (B)
                    [2]: Whether there's a distance limit (L)
                    [3]: Whether time windows are present (TW)
                - 'coordinates' (Tensor): Coordinates tensor of shape (batch_size, num_nodes, 2)
                - 'demand' (Tensor): Demand tensor of shape (batch_size, num_nodes)
                - 'tw_start' (Tensor): Time window start tensor of shape (batch_size, num_nodes)
                - 'tw_end' (Tensor): Time window end tensor of shape (batch_size, num_nodes)
                - 'service_time' (Tensor): Service time tensor of shape (batch_size, num_nodes)
                - 'l_depot_end' (Tensor): Distance limit tensor of shape (batch_size, 1)

        Returns:
            Tensor: Encoded feature tensor of shape (batch_size, num_nodes, 7) where the feature dimensions are:
                [0]: x-coordinate
                [1]: y-coordinate
                [2]: demand
                [3]: time window start (0 if not applicable)
                [4]: time window end (0 if not applicable)
                [5]: service time (0 if not applicable)
                [6]: distance limit (0 if not applicable)
                [7]: is open (0 if route is closed)
        """
        # problem type
        problem_type = batch['problem_type'].clone()
        # vrp feature
        coordinates = batch['coordinates'].clone()
        # vrp(b) feature
        demand = batch['demand'].clone()
        # vrpl feature
        l_depot_end = torch.where(
            problem_type[:, [2]], batch['l_depot_end'].clone(), 0).expand(-1, self.size)
        # vrptw feature
        tw_start = torch.where(
            problem_type[:, [3]], batch['tw_start'].clone(), 0)
        tw_end = torch.where(problem_type[:, [3]], batch['tw_end'].clone(), 0)
        service_time = torch.where(
            problem_type[:, [3]], batch['service_time'].clone(), 0)
        return torch.stack([
            coordinates[:, :, 0],
            coordinates[:, :, 1],
            demand,
            tw_start,
            tw_end,
            service_time,
            l_depot_end,
            problem_type[:, [0]].expand_as(service_time)
        ], dim=2)

    def _external_actions_to_rec(self, external_actions: torch.Tensor) -> torch.Tensor:
        """
        Convert external route actions (e.g. Moses format) into the internal linked-list rec format.

        External format assumptions:
        - 0 denotes depot separators
        - -1 denotes padding
        - customers are 1..real_size and appear exactly once
        """
        if external_actions.dim() == 1:
            external_actions = external_actions.unsqueeze(0)

        batch_size = external_actions.size(0)
        rec = torch.zeros(batch_size, self.size, dtype=torch.long)
        customer_offset = self.dummy_size - 1

        for b in range(batch_size):
            row = external_actions[b].tolist()
            tokens = [int(x) for x in row if int(x) >= 0]

            while len(tokens) > 0 and tokens[-1] == 0:
                tokens.pop()
            while len(tokens) > 0 and tokens[0] == 0:
                tokens = tokens[1:]

            route_nodes = []
            used_customers = set()
            used_depots = set()
            next_dummy_depot = 1
            prev_is_depot = True

            for token in tokens:
                if token == 0:
                    if prev_is_depot:
                        continue
                    if next_dummy_depot >= self.dummy_size:
                        raise ValueError(
                            f"External actions require more dummy depots than configured: needed >= {next_dummy_depot + 1}, available {self.dummy_size}."
                        )
                    route_nodes.append(next_dummy_depot)
                    used_depots.add(next_dummy_depot)
                    next_dummy_depot += 1
                    prev_is_depot = True
                    continue

                if token < 1 or token > self.real_size:
                    raise ValueError(
                        f"External action token out of range: {token}, expected in [0, {self.real_size}] (or -1 padding)."
                    )
                mapped_customer = token + customer_offset
                if mapped_customer in used_customers:
                    raise ValueError(
                        f"Duplicate customer in external actions for sample {b}: customer id {token}."
                    )
                used_customers.add(mapped_customer)
                route_nodes.append(mapped_customer)
                prev_is_depot = False

            if len(used_customers) != self.real_size:
                raise ValueError(
                    f"External actions for sample {b} contain {len(used_customers)} unique customers, expected {self.real_size}."
                )

            for depot_id in range(1, self.dummy_size):
                if depot_id not in used_depots:
                    route_nodes.append(depot_id)

            if len(route_nodes) != self.size - 1:
                raise ValueError(
                    f"Converted route length mismatch for sample {b}: got {len(route_nodes)}, expected {self.size - 1}."
                )

            current = 0
            for nxt in route_nodes:
                rec[b, current] = nxt
                current = nxt
            rec[b, current] = 0

        return rec

    def get_initial_solutions(self, batch, methods=None):

        batch_size = batch['coordinates'].size(0)

        methods = methods if methods is not None else self.init_val_met
        if methods == 'external':
            if 'external_actions' not in batch:
                raise ValueError(
                    "init_val_met=external requires batch['external_actions']. "
                    "Provide --init_sol_file or a sidecar *_sol_moses.npz with an 'actions' key."
                )
            external_actions = batch['external_actions'].cpu().long()
            return self._external_actions_to_rec(external_actions)

        def get_solution(methods):
            p_size = self.size  # DUMMT=0.5

            candidates = torch.ones(
                batch_size, self.size).bool()  # (batch_size, size)
            candidates[:, :self.dummy_size] = False

            # (batch_size, size)
            rec = torch.zeros(batch_size, self.size).long()
            selected_node = torch.zeros(
                batch_size, 1).long()  # (batch_size, 1)
            # 客户需求 (batch_size, 3),  分别表示访问仓库次数,demand_linehaul, demand_backhaul
            cum_demand = torch.zeros(batch_size, 3)
            # cum_demand = torch.zeros(batch_size, 2) # 客户需求 (batch_size, 2)

            ###### 代码改######

            speed = 1.0  # 待修改！！

            problem_type = batch['problem_type'].cpu()
            coordinates = batch['coordinates'].cpu()
            demand = batch['demand'].cpu()
            tw_start = batch['tw_start'].cpu()
            tw_end = batch['tw_end'].cpu()
            service_time = batch['service_time'].cpu()
            l_depot_end = batch['l_depot_end'].cpu()

            diff = coordinates.unsqueeze(2) - coordinates.unsqueeze(1)
            # Match get_costs/preprocessing. cdist's matrix-multiplication path
            # loses precision for nearby nodes and can admit an initial route
            # that already violates the unchanged distance/time tolerances.
            distance_matrix = diff.norm(p=2, dim=-1) / speed
            service_end = torch.zeros(batch_size, 1)  # 累计时间 (batch_size, 1)
            cum_cost = torch.zeros(batch_size, 1)  # 累计成本 (batch_size, 1)
            to_depot = distance_matrix[:, 0, :]
            selected_demand = demand.gather(1, selected_node)
            is_open = problem_type[:, [0]]
            backhaul_visited = torch.zeros(batch_size, 1).bool()
            is_linehaul = demand > 0
            is_backhaul = demand < 0
            #################

            for i in range(self.size - 1):
                ###### 代码改######
                # temp = demand.clone() # VRPB
                # temp[~candidates] = -1
                # cum_demand[:,-1:] = torch.where((selected_demand == 0) & ((temp < 0).all(1).unsqueeze(-1)), torch.ones_like(cum_demand[:,-1:]),  cum_demand[:,-1:]) # VRPB 若当前节点为仓库节点，且余下的点都为负值，则累计需求置为1（空车从仓库离开）
                #################
                travel_time = distance_matrix[torch.arange(batch_size).unsqueeze(
                    1), selected_node, :].squeeze(1)  # VRPTW/VRPL 当前点到任意点的距离
                arrive_time = torch.max(
                    service_end + travel_time, tw_start)  # VRPTW 到达时间
                if methods == 'random':
                    # (batch_size, size)
                    dists = torch.arange(
                        p_size).view(-1, p_size).expand(batch_size, p_size).clone()
                elif methods == 'greedy':
                    dists = arrive_time.clone()
                else:
                    raise NotImplementedError()
                # dists = tw_start.clone()
                dists[is_backhaul] = 1e3  # VRPB 反向节点设置为1e3
                dists.scatter_(1, selected_node, 1e5)  # 将选择了的节点的设置为1e5
                dists[~candidates] = 1e5  # 将非候选集的节点设置为1e5
                dists[cum_demand[:, 1:2] + demand >
                      1.] = 1e5  # 将超过容量的正向节点设置为1e5，
                # 将访问过反向节点的正向节点设置为1e5
                dists[is_linehaul & backhaul_visited] = 1e5
                dists[cum_demand[:, 2:] + demand < -
                      1.] = 1e5  # 将超过容量的反向节点设置为1e5，
                # 代码改######，当前代码建立在speed = 1.0的基础上，否则需要修改
                # VRPTW/VRPL 到达时间 > 下个点晚期时间窗 -> 不可行
                dists[(arrive_time > tw_end)] = 1e5
                # dists[(arrive_time + service_time + to_depot > l_depot_end)] = 1e5 # VRPTW/VRPL 到达时间 + 服务时间 + 到仓库时间 > 仓库结束时间 -> 不可行
                arrive_cost = cum_cost + travel_time  # VRPTW/VRPL 到达成本
                dists[(arrive_cost + torch.where(is_open, torch.zeros_like(to_depot), to_depot)) >
                      l_depot_end] = 1e5  # VRPL 到达路程 + 到仓库路程 > 仓库结束路程 -> 不可行

                # dists[cum_demand[:,-1:] + demand < 0.] = 1e5 # 将超过承载量的节点设置为1e5，

                #################
                # 将下个可选仓库节点设置为1e4
                dists.scatter_(1, cum_demand[:, :1].long() + 1, 1e4)
                next_selected_node = dists.min(-1)[1].view(-1, 1)  # 选出下一个节点
                selected_demand = demand.gather(1, next_selected_node)
                ###### 代码改######
                cum_demand[:, 1:2] = torch.where(selected_demand != 0, torch.clamp(
                    # VRPB 若不为仓库节点，则累计正向需求+正向需求，否则为0
                    selected_demand, min=0) + cum_demand[:, 1:2], 0 * cum_demand[:, 1:2])
                cum_demand[:, 2:] = torch.where(selected_demand != 0, torch.clamp(
                    # VRPB 若不为仓库节点，则累计反向需求+反向需求，否则为0
                    selected_demand, max=0) + cum_demand[:, 2:], 0 * cum_demand[:, 2:])
                # cum_demand[:,-1:] = torch.where(selected_demand != 0, selected_demand + cum_demand[:,-1:], 0 * cum_demand[:,-1:])# VRPB 若不为仓库节点，则累计需求+需求，否则为0
                # VRPB 若不为仓库节点，则保持不变，否则+1记录到仓库的次数
                cum_demand[:, :1] = torch.where(
                    selected_demand != 0, cum_demand[:, :1], cum_demand[:, :1] + 1)
                service_end = torch.where(selected_demand != 0, arrive_time.gather(
                    # 更新累计时间
                    1, next_selected_node) + service_time.gather(1, next_selected_node), 0*service_end)
                backhaul_visited = torch.where(selected_demand < 0, torch.ones_like(
                    # 更新反向节点访问记录
                    selected_demand), torch.zeros_like(selected_demand)).bool()
                # 更新累计时间，取最大值，若到达时间早于时间窗口开始时间，则等于时间窗口开始时间，否则等于到达时间；都要加上服务时间
                cum_cost = torch.where(selected_demand != 0, arrive_cost.gather(
                    1, next_selected_node), 0*cum_cost)  # 更新累计成本
                #################
                # 将选择的节点写入rec
                rec.scatter_(1, selected_node, next_selected_node)
                candidates.scatter_(1, next_selected_node, 0)  # 将选择的节点从候选集中去掉
                selected_node = next_selected_node  # 更新选择的节点
                pass

            return rec
        initial_solution = get_solution(methods).expand(
            batch_size, self.size).clone()
        return initial_solution

    def f(self, p):  # The entropy measure in Eq.(5)
        return torch.clamp(1 - 0.5 * torch.log2(2.5*np.pi*np.e*p*(1-p) + 1e-5), 0, 1)

    def backhaul_check(self, demand: Tensor, cum_backhaul_load: Tensor) -> Tensor:
        """ Check if the backhaul nodes are visited after the linehaul nodes.
        Args:
            demand (Tensor): The demand tensor of shape (batch_size, num_nodes).
            cum_backhaul_demand (Tensor): The backhaul load of the current solution at each nodes.
        Returns:
            Tensor: A boolean tensor of shape (batch_size,) indicating whether the backhaul nodes are visited after the linehaul nodes.
        """
        is_linehaul = demand > 0
        # True if the backhaul node is visited
        backhaul_visited = cum_backhaul_load < 0
        # True if the linehaul node is visited after the backhaul node
        infeasible_backhaul_nodes = is_linehaul & backhaul_visited
        return infeasible_backhaul_nodes.sum(dim=1)

    def step(self, batch, rec, action, obj, feasible_history, t, weights=0):
        device = rec.device
        pre_bsf = obj[:, 1:].clone()  # batch_size, 3 (current, bsf, soft_bsf)
        feasible_history = feasible_history.clone()  # bs, total_history

        if self.method == 'k_opt':
            # k-opt step
            next_state = self.k_opt(rec, action)
        elif self.method == 'remove_reinsert':
            # 1-0 interchange step
            next_state = self.remove_reinsert(rec, action)
        else:
            raise ValueError(f'Unknown method: {self.method}')
        next_obj, context = self.get_costs(batch, next_state, True)

        pre_bsf = obj[:, 1:].clone()  # batch_size, 3 (current, bsf, soft_bsf)
        feasible_history = feasible_history.clone()  # bs, total_history

        # MDP step
        ###### 代码改######
        tw_end = batch['tw_end']
        service_time = batch['service_time']
        l_depot_end = batch['l_depot_end']

        # coor_last = coordinates.gather(1, rec.argsort(1).long().unsqueeze(-1).expand(*rec.size(), 2))
        # segment = (coordinates - coor_last).norm(p=2, dim=2)
        non_feasible_capacity_node = torch.clamp_min(
            context[-6][..., 0] - 1.00001, 0.0)
        non_feasible_capacity_total = non_feasible_capacity_node.sum(-1)
        non_feasible_capacity_node_backhaul = - \
            torch.clamp_max(context[-6][..., 1] + 1.00001, 0.0)
        non_feasible_capacity_total_backhaul = non_feasible_capacity_node_backhaul.sum(
            -1)
        non_feasible_backhaul_nodes_total = self.backhaul_check(
            batch['demand'], context[-6][..., 1])
        non_feasible_cost_node = torch.clamp_min(
            context[-1] - l_depot_end - 0.00001, 0.0)
        non_feasible_cost_total = non_feasible_cost_node.sum(-1)
        service_end = context[-4]
        service_start = service_end - service_time
        non_feasible_l_tw_node = torch.clamp_min(
            service_start - tw_end - 0.00001, 0.0)
        non_feasible_l_tw_total = non_feasible_l_tw_node.sum(-1)
        non_feasible_items = torch.stack((non_feasible_capacity_total,
                                          non_feasible_capacity_total_backhaul,
                                          non_feasible_cost_total,
                                          non_feasible_l_tw_total,
                                          non_feasible_backhaul_nodes_total), -1)
        non_feasible_nodes = (torch.stack((non_feasible_capacity_node,
                                          non_feasible_capacity_node_backhaul,
                                          non_feasible_cost_node.gather(
                                              1, context[0]),
                                          non_feasible_l_tw_node), -1) <= 0).sum(-2)  # shape: (bs, 5)
        feasible_by_sub_items = non_feasible_items <= 0
        feasible = feasible_by_sub_items.all(dim=1)  # 是否可行
        now_obj = pre_bsf.clone()
        now_obj[feasible, 0] = next_obj[feasible].clone()  # 第一列为可行最优解
        # 第二列为带penalty的cost
        linehaul_cnt = (batch['demand'] > 0).sum(-1)
        mean_linehaul_demand = torch.where(
            linehaul_cnt > 0,
            batch['demand'].clamp_min(0).sum(-1) / linehaul_cnt.clamp_min(1),
            torch.ones_like(next_obj)
        )
        equivalent_violating_demand_nodes = torch.where(
            linehaul_cnt > 0,
            non_feasible_capacity_total / (mean_linehaul_demand + 1e-5),
            torch.zeros_like(next_obj)
        )
        backhaul_cnt = (batch['demand'] < 0).sum(-1)
        mean_backhaul_demand = torch.where(
            backhaul_cnt > 0,
            batch['demand'].clamp_max(0).sum(-1) / backhaul_cnt.clamp_min(1),
            -torch.ones_like(next_obj)
        )
        equivalent_violating_backhaul_nodes = torch.where(
            backhaul_cnt > 0,
            -non_feasible_capacity_total_backhaul / (mean_backhaul_demand + 1e-5),
            torch.zeros_like(next_obj)
        )
        mean_node_cost = next_obj / self.real_size
        equivalent_violating_l_nodes = non_feasible_cost_total / mean_node_cost
        weight_C = self.c_epsilon_weight * equivalent_violating_demand_nodes
        weight_B = self.b_epsilon_weight * \
            (equivalent_violating_backhaul_nodes +
             non_feasible_backhaul_nodes_total)
        weight_L = self.l_epsilon_weight * equivalent_violating_l_nodes
        # time_slack:torch.Tensor = (tw_end - service_start).clamp_min(0)
        # time_slack[:,:self.dummy_size] = 0
        # mean_time_slack = time_slack.sum(-1) / mean_node_cost
        equivalent_violating_tw_nodes = (
            non_feasible_l_tw_node > 0).sum(-1).float()
        weight_TW = self.tw_epsilon_weight * equivalent_violating_tw_nodes
        weight_sum = weight_C + weight_B + weight_L + weight_TW
        soft_infeasible = self.get_soft_infeasible(
            non_feasible_items, weight_sum)

        now_obj[soft_infeasible, 1] = next_obj[soft_infeasible]
        now_bsf = torch.min(pre_bsf, now_obj)
        # bs,2(feasible_reward,infeasible_reward) 保留最优解
        rewards = (pre_bsf - now_bsf)

        # feasible history step
        feasible_history[:, 1:] = feasible_history[:, :total_history-1].clone()
        feasible_history[:, 0] = feasible.clone()

        # compute the ES features
        feasible_history_pre = feasible_history[:, 1:]  # (bs, total_history-1)
        feasible_history_post = feasible_history[:, :total_history-1]
        f_to_if = ((feasible_history_pre == True) & (feasible_history_post == False)).sum(
            1, True) / (total_history-1)  # 可行到不可行
        f_to_f = ((feasible_history_pre == True) & (feasible_history_post == True)).sum(
            1, True) / (total_history-1)  # 可行到可行
        if_to_f = ((feasible_history_pre == False) & (
            # 不可行到可行
            feasible_history_post == True)).sum(1, True) / (total_history-1)
        if_to_if = ((feasible_history_pre == False) & (
            # 不可行到可行
            feasible_history_post == False)).sum(1, True) / (total_history-1)
        f_to_if_2 = f_to_if / (f_to_if + f_to_f + 1e-5)  # 计算在可行的占比
        f_to_f_2 = f_to_f / (f_to_if + f_to_f + 1e-5)
        if_to_f_2 = if_to_f / (if_to_f + if_to_if + 1e-5)  # 计算在不可行的占比
        if_to_if_2 = if_to_if / (if_to_f + if_to_if + 1e-5)

        # update info to decoder
        active = (t >= (total_history - 2))
        context2 = torch.cat((  # 到记录上限貌似context2才会有内容（最后一列除外，用于记录feasible）
            (if_to_if * active),
            (if_to_if_2 * active),
            (f_to_f * active),
            (f_to_f_2 * active),
            (if_to_f * active),
            (if_to_f_2 * active),
            (f_to_if * active),
            (f_to_if_2 * active),
            feasible.unsqueeze(-1).float(),
        ), -1)  # 9 ES features

        # update regulation
        reg = self.f(f_to_f_2) + self.f(if_to_if_2)  # 计算文章中的H[P]，用于计算reg损失

        reward = torch.cat((rewards[:, :1],  # reward
                            # regulation, alpha = self.with_regular
                            -1 * reg * weights * self.with_regular,
                            # bonus, beta = self.with_bonus
                            rewards[:, 1:2] * self.with_bonus,
                            ), -1)  # 奖励计算

        out = (next_state,  # new solution
               reward,  # 奖励
               # 当前解和历史最优（可行和epsilon不可行）
               torch.cat((next_obj[:, None], now_bsf), -1),
               feasible_history,
               context,
               context2,  # ES features的子特征（受active控制）以及feasible
               (if_to_if, if_to_f, f_to_if, f_to_f, if_to_if_2, if_to_f_2, f_to_if_2, f_to_f_2,
                non_feasible_items, non_feasible_nodes,
                equivalent_violating_demand_nodes,
                equivalent_violating_backhaul_nodes,
                equivalent_violating_l_nodes,
                equivalent_violating_tw_nodes,
                non_feasible_backhaul_nodes_total)  # ES features
               )

        return out

    def get_soft_infeasible(self, non_feasible_items, weight_sum):
        """Classify infeasible solutions admitted by the soft objective.

        The default preserves the weighted-zeta rule.  The optional threshold
        rule treats the per-constraint soft regions as a union, while requiring
        a strictly positive violation so that feasible sub-items do not make an
        otherwise hard-infeasible solution soft-infeasible.
        """
        if not self.soft_infeasible_threshold_union:
            return (weight_sum > 0) & (
                weight_sum < self.zeta * self.real_size)

        thresholds = non_feasible_items.new_tensor((
            self.epsilon,
            self.epsilon,
            self.epsilon_l,
            self.epsilon_tw,
            self.epsilon_b,
        ))
        within_soft_region = (
            (non_feasible_items > 0)
            & (non_feasible_items < thresholds)
        )
        return within_soft_region.any(dim=-1)

    def k_opt(self, rec, action):

        # action bs * (K_index, K_from, K_to)
        selected_index = action[:, :self.k_max]
        left = action[:, self.k_max:2*self.k_max]
        right = action[:, 2*self.k_max:]

        # prepare
        rec_next = rec.clone()
        right_nodes = rec.gather(1, selected_index)
        argsort = rec.argsort()

        # new rec
        rec_next.scatter_(1, left, right)
        cur = left[:, :1].clone()
        for i in range(self.size - 2):  # self.size - 2 is already correct
            next_cur = rec_next.gather(1, cur)
            pre_next_wrt_old = argsort.gather(1, next_cur)
            reverse_link_condition = ((cur != pre_next_wrt_old) & ~(
                (next_cur == right_nodes).any(-1, True)))
            next_next_cur = rec_next.gather(1, next_cur)
            rec_next.scatter_(1, next_cur, torch.where(
                reverse_link_condition, pre_next_wrt_old, next_next_cur))
            # if i >= self.size - 2: assert (reverse_link_condition == False).all()
            cur = next_cur

        return rec_next

    def remove_reinsert(self, rec, action):
        bs, gs = rec.shape
        device = rec.device
        selected_index = action[:, :self.k_max]
        current_rec = rec.clone()
        stopped = torch.zeros(bs, 1, device=device, dtype=torch.bool)
        for i in range(1, self.k_max):
            reversed_current_rec = current_rec.argsort(-1)
            tmp_rec = current_rec.clone()
            v = selected_index[:, i-1:i]
            w = selected_index[:, i:i+1]
            v_pre = reversed_current_rec.gather(1, v)
            v_post = current_rec.gather(1, v)
            w_post = current_rec.gather(1, w)

            scatter_index = torch.cat((v_pre, w, v), dim=-1)
            scatter_value = torch.cat((v_post, v, w_post), dim=-1)
            tmp_rec.scatter_(1, scatter_index, scatter_value)

            stopped = stopped | (v == w) | (v_pre == w)
            current_rec = torch.where(stopped, current_rec, tmp_rec)
            pass
        return current_rec

    def get_order(self, rec, return_solution=False):

        bs, p_size = rec.size()
        visited_time = torch.zeros((bs, p_size), device=rec.device)
        pre = torch.zeros((bs), device=rec.device).long()
        for i in range(p_size - 1):
            visited_time[torch.arange(bs), rec[torch.arange(bs), pre]] = i + 1
            pre = rec[torch.arange(bs), pre]
        if return_solution:
            return visited_time.argsort()  # return decoded solution in sequence
        else:
            return visited_time.long()  # also return visited order

    def check_feasibility(self, rec, batch, cum_demand, partial_sum_wrt_route_plan, service_end, partial_sum_time_route_plan, cum_cost, partial_sum_cost_route_plan, basic=False):  # VRPALL修改5：各类约束验证
        p_size = self.size
        try:
            assert (
                (torch.arange(p_size, out=rec.new())).view(1, -1).expand_as(rec) ==
                rec.sort(1)[0]
            ).all(), ((
                (torch.arange(p_size, out=rec.new())).view(1, -1).expand_as(rec) ==
                rec.sort(1)[0]
            ).sum(-1), "not visiting all nodes")
        except AssertionError as e:
            torch.save(rec, 'rec.pt')
            torch.save(batch, 'batch.pt')
            torch.save(cum_demand, 'cum_demand.pt')
            torch.save(partial_sum_wrt_route_plan,
                       'partial_sum_wrt_route_plan.pt')
            torch.save(service_end, 'service_end.pt')
            torch.save(partial_sum_time_route_plan,
                       'partial_sum_time_route_plan.pt')
            torch.save(cum_cost, 'cum_cost.pt')
            torch.save(partial_sum_cost_route_plan,
                       'partial_sum_cost_route_plan.pt')

        real_solution = self.get_order(rec, True)

        assert (
            (torch.arange(p_size, out=rec.new())).view(1, -1).expand_as(rec) ==
            real_solution.sort(1)[0]
        ).all(), ((
            (torch.arange(p_size, out=rec.new())).view(1, -1).expand_as(rec) ==
            real_solution.sort(1)[0]
        ).sum(-1), "not valid tour")

        if not basic:
            l_depot_end = batch['l_depot_end']
            demand = batch['demand']
            assert (partial_sum_wrt_route_plan <= 1 + 1e-5).all(
            ), ("not satisfying capacity constraint", partial_sum_wrt_route_plan.max())
            assert (cum_demand <= 1 +
                    1e-5).all(), ("not satisfying capacity constraint", cum_demand.max())
            assert (cum_demand >= -1 -
                    1e-5).all(), ("not satisfying capacity constraint", cum_demand.min())
            assert (partial_sum_cost_route_plan <= (l_depot_end + 1e-5)).all(), ("not satisfying distance constraint",
                                                                                 partial_sum_cost_route_plan, partial_sum_cost_route_plan.max())
            assert ((cum_demand[..., 1] >= 0) | ((cum_demand[..., 1] < 0) & (demand <= 0))).all(
            ), ("not satisfying backhaul constraint", cum_demand[..., 1].min())
            tw_start = batch['tw_start']
            tw_end = batch['tw_end']
            service_time = batch['service_time']
            non_feasible_l_tw_total = torch.clamp_min(
                # 来到当前节点的事件早于lately期时间窗
                (service_end - service_time) - tw_end - 0.00001, 0.0)
            non_feasible_e_tw_total = torch.clamp_max(
                # 来到当前节点的事件晚于early时间窗
                (service_end - service_time) - tw_start + 0.00001, 0.0)
            assert ((non_feasible_l_tw_total <= 0.0).all() & (
                non_feasible_e_tw_total >= 0).all()), "not satisfying time window constraint"
            pass
        pass

    def get_costs(self, batch, rec, get_context=False, check_full_feasibility=False) -> Tensor | Tuple[torch.Tensor, Context]:

        coor = batch['coordinates']
        problem_type = batch['problem_type']
        coor_next = coor.gather(
            1, rec.long().unsqueeze(-1).expand(*rec.size(), 2))
        segment = (coor - coor_next).norm(p=2, dim=2)
        segment = torch.where(
            problem_type[:, 0].unsqueeze(-1), segment * (~(rec < self.dummy_size)), segment)
        cost = segment.sum(1)

        # check feasibility if needed
        if self.with_assert:
            self.check_feasibility(
                rec, batch, None, None, None, None, None, None, basic=True)

        # check full feasibility if needed
        if check_full_feasibility or get_context:
            # (route_plan, visited_time, demand, partial_sum_wrt_route_plan, service_end, partial_sum_time_route_plan, cum_cost, partial_sum_cost_route_plan)
            context = self.preprocessing(rec, batch)
            if check_full_feasibility:
                self.check_feasibility(
                    rec, batch, context[-6], context[-5], context[-4], context[-3], context[-2], context[-1], basic=False)

        # get CVRP context
        if get_context:
            return cost, Context.from_tuple(context)  # type: ignore
        else:
            return cost

    def get_dynamic_feature(self, rec, batch, context: Context):
        """
        Compute dynamic features for the VRP solution, including constraint violations and time window slacks.

        Args:
            rec (Tensor): A tensor of shape (batch_size, num_nodes) representing the node visit sequence.
            batch (dict): Dictionary containing batch data with the following keys:
                - 'demand' (Tensor): Demand tensor of shape (batch_size, num_nodes).
                - 'problem_type' (Tensor): Problem type tensor of shape (batch_size, 4).
                - 'tw_start' (Tensor): Time window start tensor of shape (batch_size, num_nodes).
                - 'tw_end' (Tensor): Time window end tensor of shape (batch_size, num_nodes).
                - 'service_time' (Tensor): Service time tensor of shape (batch_size, num_nodes).
                - 'coordinates' (Tensor): Coordinates tensor of shape (batch_size, num_nodes, 2).
                - 'l_depot_end' (Tensor): Distance limit tensor of shape (batch_size, 1).
            context (Context): Context object containing preprocessed information with the following attributes:
                - route_plan_0x (Tensor): Route plan with warehouse return counts.
                - visited_time (Tensor): Visited time for each node.
                - cum_demand (Tensor): Cumulative demand for each node.
                - partial_sum_wrt_route_plan (Tensor): Cumulative demand up to warehouse return.
                - service_end (Tensor): Service end time for each node.
                - partial_sum_cost_route_plan (Tensor): Cumulative cost up to warehouse return.

        Returns:
            tuple[Tensor, Tensor, Tensor]: A tuple containing:
                - visited_time (Tensor): Tensor of shape (batch_size, num_nodes) representing the visited time for each node.
                - dynamic_feature (Tensor): Tensor of shape (5, batch_size, num_nodes) containing dynamic features:
                    [0]: Linehaul capacity violation.
                    [1]: Backhaul capacity violation.
                    [2]: Linehaul visited in backhaul segment flag.
                    [3]: Distance limit violation.
                    [4]: Forward time window slack.
                    [5]: Service start time for each node.
                - removal_feature (Tensor): Tensor of shape (4, batch_size, num_nodes) containing removal features:
                    [0]: Linehaul capacity violation when node is removed.
                    [1]: Backhaul capacity violation when node is removed.
                    [2]: Distance limited violation when node is removed.
                    [3]: Forward time window slack when node is removed.
        """
        route_plan_0x = context.route_plan_0x
        visited_time = context.visited_time
        cum_demand = context.cum_demand
        partial_sum_wrt_route_plan = context.partial_sum_wrt_route_plan
        service_end = context.service_end
        partial_sum_time_route_plan = context.partial_sum_time_route_plan
        cum_cost = context.cum_cost
        partial_sum_cost_route_plan = context.partial_sum_cost_route_plan

        demand = batch['demand']
        is_O, is_B, is_L, is_TW = batch['problem_type'].split(
            1, dim=1)  # 是否为开放问题
        tw_start = batch['tw_start']
        tw_end = batch['tw_end']
        service_time = batch['service_time']
        coordinates = batch['coordinates']
        l_depot_end = batch['l_depot_end'].clone()
        l_depot_end = l_depot_end.expand_as(cum_cost)
        bs, gs = rec.size()

        service_start = service_end - service_time

        # route-shared information
        route_linehaul_demand = partial_sum_wrt_route_plan[:, :, 0].gather(
            1, route_plan_0x)
        route_backhaul_demand = partial_sum_wrt_route_plan[:, :, 1].gather(
            1, route_plan_0x)
        route_distance = partial_sum_cost_route_plan.gather(1, route_plan_0x)

        linehaul_capacity_violation = (route_linehaul_demand - 1)
        backhaul_capacity_violation = (route_backhaul_demand + 1)
        distance_limit_violation = (route_distance - l_depot_end)

        # linehaul Capacity violation when removed
        linehaul_capacity_violation_removal = (
            route_linehaul_demand - demand.clamp_min(0) - 1)
        # Backhaul capacity violation when removed
        backhaul_capacity_violation_removal = (
            route_backhaul_demand - demand.clamp_max(0) + 1)

        # Backhaul sequence violated
        # | ((cum_demand[:,:,0] < route_linehaul_demand) & (demand < 0))
        linehaul_visited_in_backhaul = (
            (cum_demand[:, :, 1] < 0) & (demand > 0))

        # additional L constraint
        distance_matrix = torch.cdist(coordinates, coordinates, p=2)
        distance_matrix[:, :, 0] = torch.where(
            is_O, distance_matrix[:, :, 0], 0)
        reversed_rec = rec.argsort(1)
        next_segment = distance_matrix.gather(2, rec[:, :, None]).squeeze(2)
        pre_segment = distance_matrix.gather(
            1, reversed_rec[:, None, :]).squeeze(1)
        pre_distance_matrix = distance_matrix.gather(
            1, reversed_rec[:, :, None].expand_as(distance_matrix))
        break_segment = pre_distance_matrix.gather(
            2, rec[:, :, None]).squeeze(2)
        additional_cost = next_segment + pre_segment - break_segment
        distance_limited_violation_removal = (
            route_distance - l_depot_end - additional_cost)

        # forward Time Window slack
        tw_slack = tw_end - service_start
        forward_nodes = (visited_time[:, None, :] >= visited_time[:, :, None]) & (
            route_plan_0x[:, None, :] == route_plan_0x[:, :, None])
        forward_tw_slack = torch.where(
            forward_nodes, tw_slack[:, None, :], tw_slack[:, :, None]).min(-1)[0]
        service_end_of_previous_node = service_end.gather(1, reversed_rec)
        arrive_time_of_next_node_when_removed = service_end_of_previous_node + break_segment
        time_saved_for_next_node = service_start.gather(
            1, rec) - arrive_time_of_next_node_when_removed
        max_tw_slack_space = service_start - tw_start
        individual_tw_slack_save = time_saved_for_next_node[:, :, None].expand(
            bs, gs, gs).clamp_max(max_tw_slack_space[:, None, :].expand(bs, gs, gs))
        individual_tw_slack_save = torch.diagonal_scatter(
            individual_tw_slack_save, max_tw_slack_space, dim1=1, dim2=2)
        tw_slack_save_of_following_nodes = torch.where((visited_time[:, None, :] > visited_time[:, :, None]) & (
            route_plan_0x[:, None, :] == route_plan_0x[:, :, None]), individual_tw_slack_save, 4.6).cummin(2)[0]
        forward_tw_slack_removal = torch.where(
            forward_nodes, tw_slack[:, None, :] + tw_slack_save_of_following_nodes, 4.6).min(-1)[0]

        # problem type masking
        backhaul_capacity_violation = torch.where(
            is_B, backhaul_capacity_violation, 0)
        linehaul_visited_in_backhaul = torch.where(
            is_B, linehaul_visited_in_backhaul, 0)
        distance_limit_violation = torch.where(
            is_L, distance_limit_violation, 0)
        forward_tw_slack = torch.where(is_TW, forward_tw_slack, 0)
        service_end = torch.where(is_TW, service_end, 0)

        backhaul_capacity_violation_removal = torch.where(
            is_B, backhaul_capacity_violation_removal, 0)
        distance_limited_violation_removal = torch.where(
            is_L, distance_limited_violation_removal, 0)
        forward_tw_slack_removal = torch.where(
            is_TW, forward_tw_slack_removal, 0)

        dynamic_feature = torch.stack([
            linehaul_capacity_violation,
            backhaul_capacity_violation,
            distance_limit_violation,
            forward_tw_slack,
            service_end
        ], dim=-1)
        removal_feature = torch.stack([
            linehaul_capacity_violation_removal,
            - additional_cost,
            linehaul_visited_in_backhaul,
            backhaul_capacity_violation_removal,
            distance_limited_violation_removal,
            forward_tw_slack_removal,
        ], dim=-1)
        # exclude dummy nodes since they won't be removed
        removal_feature[:, :self.dummy_size] = 0
        return visited_time, dynamic_feature, removal_feature

    @torch.compiler.disable
    @torch.no_grad()
    def get_insertion_violation_weight(
            self,
            rec: torch.Tensor,
            removed_idx: torch.Tensor,
            batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute every candidate's weight eagerly using the step() context."""
        bs, gs = rec.size()
        device = rec.device
        candidate_chunk_size = 8
        required_batch_keys = (
            'problem_type',
            'coordinates',
            'demand',
            'tw_start',
            'tw_end',
            'service_time',
            'l_depot_end',
        )
        all_weights = []

        for start in range(0, gs, candidate_chunk_size):
            insertion_nodes = torch.arange(
                start, min(start + candidate_chunk_size, gs), device=device)
            chunk_size = insertion_nodes.size(0)
            flat_rec = rec[:, None, :].expand(
                bs, chunk_size, gs).reshape(-1, gs).clone()
            flat_removed_idx = removed_idx[:, None, :].expand(
                bs, chunk_size, 1).reshape(-1, 1)
            flat_insertion_idx = insertion_nodes[None, :, None].expand(
                bs, chunk_size, 1).reshape(-1, 1)

            reversed_rec = flat_rec.argsort(-1)
            removal_predecessor = reversed_rec.gather(1, flat_removed_idx)
            removal_successor = flat_rec.gather(1, flat_removed_idx)
            insertion_successor = flat_rec.gather(1, flat_insertion_idx)
            scatter_index = torch.cat(
                (removal_predecessor, flat_insertion_idx, flat_removed_idx),
                dim=-1,
            )
            scatter_value = torch.cat(
                (removal_successor, flat_removed_idx, insertion_successor),
                dim=-1,
            )
            candidate_rec = flat_rec.clone()
            candidate_rec.scatter_(1, scatter_index, scatter_value)
            stopped = (
                (flat_removed_idx == flat_insertion_idx)
                | (removal_predecessor == flat_insertion_idx)
            )
            candidate_rec = torch.where(stopped, flat_rec, candidate_rec)

            candidate_batch = {
                key: batch[key][:, None].expand(
                    bs, chunk_size, *batch[key].shape[1:]
                ).reshape(bs * chunk_size, *batch[key].shape[1:])
                for key in required_batch_keys
            }
            candidate_cost, candidate_context = self.get_costs(
                candidate_batch, candidate_rec, get_context=True)
            candidate_weight = self._get_violation_weight(
                candidate_batch, candidate_cost, candidate_context)
            all_weights.append(candidate_weight.view(bs, chunk_size))

        return torch.cat(all_weights, dim=1)

    @torch.compiler.disable
    @torch.no_grad()
    def get_nearby_route_insertion_mask(
            self,
            rec: torch.Tensor,
            removed_idx: torch.Tensor,
            context: Context,
            batch: dict[str, torch.Tensor],
            max_customer_fraction: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bs, gs = rec.size()
        device = rec.device
        coordinates = batch['coordinates']
        route_plan_0x = context.route_plan_0x
        removed_route = route_plan_0x.gather(1, removed_idx)
        removed_coordinates = coordinates.gather(
            1, removed_idx[:, :, None].expand(-1, -1, coordinates.size(-1)))

        customer_mask = torch.arange(gs, device=device)[None, :] >= self.dummy_size
        customer_mask = customer_mask.expand(bs, gs)
        selected = torch.zeros(bs, gs, dtype=torch.bool, device=device)
        selected_customers = torch.zeros(bs, device=device, dtype=torch.long)
        selected_routes = torch.zeros(bs, device=device, dtype=torch.long)
        min_customer_budget = max(1, int(np.ceil(self.real_size * max_customer_fraction)))

        for row in range(bs):
            route_ids = route_plan_0x[row].unique()
            candidates = []
            for route_id in route_ids.tolist():
                if route_id == int(removed_route[row, 0].item()):
                    continue
                route_mask = route_plan_0x[row] == route_id
                route_customer_mask = route_mask & customer_mask[row]
                customer_count = int(route_customer_mask.sum().item())
                if customer_count == 0:
                    continue
                route_coordinates = coordinates[row, route_customer_mask]
                min_distance = torch.norm(
                    route_coordinates - removed_coordinates[row, 0], p=2, dim=-1
                ).min()
                candidates.append((float(min_distance.item()), route_id, customer_count))

            if not candidates:
                fallback_route = int(removed_route[row, 0].item())
                selected[row] = route_plan_0x[row] == fallback_route
                selected_customers[row] = (selected[row] & customer_mask[row]).sum()
                selected_routes[row] = 1
                continue

            customer_total = 0
            for _, route_id, customer_count in sorted(candidates):
                selected[row] |= route_plan_0x[row] == route_id
                customer_total += customer_count
                selected_routes[row] += 1
                if customer_total >= min_customer_budget:
                    break
            selected_customers[row] = customer_total

        return ~selected, selected_customers, selected_routes

    def get_insertion_additional_cost(
            self,
            rec: torch.Tensor,
            removed_idx: torch.Tensor,
            batch: dict[str, torch.Tensor]) -> torch.Tensor:
        coordinates = batch['coordinates']
        problem_type = batch['problem_type']
        is_open = problem_type[:, 0].unsqueeze(-1)
        distance_matrix = torch.cdist(coordinates, coordinates, p=2)
        distance_matrix[:, :, 0] = torch.where(
            is_open, torch.zeros_like(distance_matrix[:, :, 0]), distance_matrix[:, :, 0])

        reversed_rec = rec.argsort(-1)
        removal_predecessor = reversed_rec.gather(1, removed_idx)
        removal_successor = rec.gather(1, removed_idx)
        insertion_successor = rec

        removed_to_candidate = distance_matrix.gather(
            2, removed_idx[:, :, None].expand(-1, rec.size(1), 1)).squeeze(-1)
        removed_to_successor = distance_matrix.gather(
            1, removed_idx[:, :, None].expand_as(distance_matrix)
        ).gather(2, insertion_successor[:, :, None]).squeeze(-1)
        deleted_edge = distance_matrix.gather(
            2, insertion_successor[:, :, None]).squeeze(-1)

        removal_predecessor_to_removed = distance_matrix.gather(
            1, removal_predecessor[:, :, None].expand_as(distance_matrix)
        ).gather(2, removed_idx[:, :, None]).squeeze(-1)
        removed_to_removal_successor = distance_matrix.gather(
            1, removed_idx[:, :, None].expand_as(distance_matrix)
        ).gather(2, removal_successor[:, :, None]).squeeze(-1)
        restored_edge = distance_matrix.gather(
            1, removal_predecessor[:, :, None].expand_as(distance_matrix)
        ).gather(2, removal_successor[:, :, None]).squeeze(-1)
        removal_gain = (
            removal_predecessor_to_removed
            + removed_to_removal_successor
            - restored_edge
        )

        return removed_to_candidate + removed_to_successor - deleted_edge - removal_gain

    @staticmethod
    def get_normalized_insertion_cost_bias(
            additional_cost: torch.Tensor,
            blocked: torch.Tensor | None = None,
            eps: float = 1e-6) -> torch.Tensor:
        valid = torch.ones_like(additional_cost, dtype=torch.bool) if blocked is None else ~blocked
        valid_count = valid.sum(-1, keepdim=True).clamp_min(1)
        masked_cost = torch.where(valid, additional_cost, torch.zeros_like(additional_cost))
        mean = masked_cost.sum(-1, keepdim=True) / valid_count
        centered = torch.where(valid, additional_cost - mean, torch.zeros_like(additional_cost))
        variance = centered.square().sum(-1, keepdim=True) / valid_count
        bias = -(additional_cost - mean) / torch.sqrt(variance + eps)
        return torch.where(valid, bias, torch.zeros_like(bias))

    def _get_violation_weight(
            self,
            batch: dict[str, torch.Tensor],
            objective: torch.Tensor,
            context: Context) -> torch.Tensor:
        demand = batch['demand']
        non_feasible_capacity_total = torch.clamp_min(
            context.cum_demand[..., 0] - 1.00001, 0.0).sum(-1)
        non_feasible_capacity_total_backhaul = -torch.clamp_max(
            context.cum_demand[..., 1] + 1.00001, 0.0).sum(-1)
        non_feasible_backhaul_nodes_total = self.backhaul_check(
            demand, context.cum_demand[..., 1])
        non_feasible_cost_total = torch.clamp_min(
            context.partial_sum_cost_route_plan
            - batch['l_depot_end']
            - 0.00001,
            0.0,
        ).sum(-1)
        service_start = context.service_end - batch['service_time']
        equivalent_violating_tw_nodes = (
            service_start - batch['tw_end'] - 0.00001 > 0).sum(-1).float()

        linehaul_cnt = (demand > 0).sum(-1)
        mean_linehaul_demand = torch.where(
            linehaul_cnt > 0,
            demand.clamp_min(0).sum(-1) / linehaul_cnt.clamp_min(1),
            torch.ones_like(objective),
        )
        equivalent_violating_demand_nodes = torch.where(
            linehaul_cnt > 0,
            non_feasible_capacity_total / (mean_linehaul_demand + 1e-5),
            torch.zeros_like(objective),
        )
        backhaul_cnt = (demand < 0).sum(-1)
        mean_backhaul_demand = torch.where(
            backhaul_cnt > 0,
            demand.clamp_max(0).sum(-1) / backhaul_cnt.clamp_min(1),
            -torch.ones_like(objective),
        )
        equivalent_violating_backhaul_nodes = torch.where(
            backhaul_cnt > 0,
            -non_feasible_capacity_total_backhaul
            / (mean_backhaul_demand + 1e-5),
            torch.zeros_like(objective),
        )
        equivalent_violating_l_nodes = (
            non_feasible_cost_total / (objective / self.real_size)
        )

        return (
            self.c_epsilon_weight * equivalent_violating_demand_nodes
            + self.b_epsilon_weight * (
                equivalent_violating_backhaul_nodes
                + non_feasible_backhaul_nodes_total
            )
            + self.l_epsilon_weight * equivalent_violating_l_nodes
            + self.tw_epsilon_weight * equivalent_violating_tw_nodes
        )

    def preprocessing(self, solutions, batch):  # VRPALL修改4：增加了VRPB的特殊约束
        """
            Preprocesses the given solutions and batch data for the VRPALL problem, including special constraints for VRPB.
            Args:
                solutions (Tensor): A tensor of shape (batch_size, seq_length) representing the solutions.
                batch (dict): A dictionary containing the batch data with the following keys:
                    - 'demand' (Tensor): A tensor representing the demand for each node.
                    - 'coordinates' (Tensor): A tensor representing the coordinates of each node.
                    - 'tw_start' (Tensor): A tensor representing the start of the time window for each node.
                    - 'tw_end' (Tensor): A tensor representing the end of the time window for each node.
                    - 'service_time' (Tensor): A tensor representing the service time for each node.
            Returns:
                tuple: A tuple containing the following elements:
                    - route_plan_0x (Tensor): A tensor representing the route plan with warehouse return counts.
                    - visited_time (Tensor): A tensor representing the visited time for each node.
                    - cum_demand (Tensor): A tensor representing the cumulative demand for each node.
                    - partial_sum_wrt_route_plan (Tensor): A tensor representing the cumulative demand up to the warehouse return.
                    - service_end (Tensor): A tensor representing the service end time for each node.
                    - partial_sum_time_route_plan (Tensor): A tensor representing the cumulative time up to the warehouse return.
                    - cum_cost (Tensor): A tensor representing the cumulative cost for each node.
                    - partial_sum_cost_route_plan (Tensor): A tensor representing the cumulative cost up to the warehouse return.
        """
        batch_size, seq_length = solutions.size()
        demand = batch['demand']
        is_open = batch['problem_type'][:, 0]  # 是否为开放问题

        coordinates = batch['coordinates']
        tw_start = batch['tw_start']
        service_time = batch['service_time']
        new_coor_last = coordinates.gather(
            1, solutions.unsqueeze(-1).expand(*solutions.size(), 2))
        new_segment = (coordinates - new_coor_last).norm(p=2, dim=2)

        tensored_pre = torch.arange(seq_length, device=solutions.device).unsqueeze(
            0).expand(batch_size, -1)
        tensored_next = solutions.gather(1, tensored_pre)
        route = torch.zeros_like(tensored_pre)
        for i in range(1, seq_length):
            route[:, i:i+1] = tensored_next.gather(1, route[:, i-1:i])
        visited_time = route.sort(1)[1]
        mask = torch.triu(torch.ones(batch_size, seq_length, seq_length,
                          device=solutions.device, dtype=torch.bool), diagonal=1)
        not_visited_mask = mask.gather(1, visited_time.unsqueeze(-1).expand(-1, -1, seq_length)).gather(
            2, visited_time.unsqueeze(-2).expand(-1, seq_length, -1))
        visited_mask = ~not_visited_mask
        route_plan_0x_tensored = (visited_mask[:, :, :self.dummy_size] *
                                  # shape: (bs, gs)
                                  visited_time[:, None, :self.dummy_size]).argmax(-1)
        # shape: (bs, gs), seperating the sub-route
        route_plan_visited_time_tensored = visited_time.clone()
        same_partial_route = (
            route_plan_0x_tensored.unsqueeze(-1) == route_plan_0x_tensored.unsqueeze(-2))
        visited_same_partial_route = same_partial_route * visited_mask
        cum_demand_tensored = torch.zeros(
            # (batch_size, seq_length, 2)
            (batch_size, seq_length, 2), device=solutions.device)
        cum_demand_tensored[..., 0] = torch.clamp_min(
            demand.unsqueeze(1)*visited_same_partial_route, 0).sum(-1)
        cum_demand_tensored[..., 1] = torch.clamp_max(
            demand.unsqueeze(1)*visited_same_partial_route, 0).sum(-1)
        partial_sum_wrt_route_plan_tensored = torch.zeros(
            batch_size, self.dummy_size, 2, device=solutions.device)
        partial_sum_wrt_route_plan_tensored[..., 0] = (
            same_partial_route[:, :self.dummy_size] * cum_demand_tensored[..., 0].unsqueeze(1)).max(-1)[0]
        partial_sum_wrt_route_plan_tensored[..., 1] = (
            same_partial_route[:, :self.dummy_size] * cum_demand_tensored[..., 1].unsqueeze(1)).min(-1)[0]
        segment_mask = torch.diagonal_scatter(
            visited_same_partial_route,
            torch.zeros(batch_size, seq_length, device=solutions.device),
            0,
            1,
            2,
        )
        arrive_cost = (segment_mask * new_segment.unsqueeze(1)).sum(-1)
        arrive_time = arrive_cost + \
            (segment_mask * service_time.unsqueeze(1)).sum(-1)
        waiting_time = torch.clamp_min((tw_start - arrive_time), 0)
        tw_delay_mask = same_partial_route & (~segment_mask)
        waiting_time = (waiting_time.unsqueeze(-1) * tw_delay_mask).amax(1)
        service_start = arrive_time + waiting_time
        service_end = service_start + service_time
        partial_last_idx = solutions.argsort(
            1)[:, :self.dummy_size].roll(shifts=-1, dims=1)
        partial_sum_time_route_plan_tensored = service_end.gather(
            1, partial_last_idx)
        partial_sum_time_route_plan_tensored = partial_sum_time_route_plan_tensored + \
            new_segment.gather(1, partial_last_idx) * \
            ~is_open[:, None].expand(batch_size, self.dummy_size)
        partial_sum_cost_route_plan_tensored = arrive_cost.gather(1, partial_last_idx) + new_segment.gather(
            1, partial_last_idx) * ~is_open[:, None].expand(batch_size, self.dummy_size)
        #################
        tensored_out = (route_plan_0x_tensored,  # route plan 0xxxxx
                        route_plan_visited_time_tensored,  # visited time
                        cum_demand_tensored,  # cum_demand (inclusive)
                        partial_sum_wrt_route_plan_tensored,
                        service_end,  # 累计时间
                        partial_sum_time_route_plan_tensored,  # 累计时间
                        arrive_cost,  # 累计成本
                        partial_sum_cost_route_plan_tensored  # 累计成本
                        )
        return tensored_out

    @staticmethod
    def make_dataset(*args, **kwargs):
        return VRPDataset(*args, **kwargs)

    def update_dynamic_feature(self, dynamic_feature: torch.Tensor,
                               removal_feature: torch.Tensor,
                               removed_idx: torch.Tensor, context: Context,
                               batch: dict[str, torch.Tensor],
                               rec: torch.Tensor):

        bs, gs, device = *rec.size(), rec.device
        device = rec.device

        route_plan_0x = context.route_plan_0x
        visited_time = context.visited_time
        cum_demand = context.cum_demand
        service_end = context.service_end

        coordinates = batch['coordinates']
        tw_start = batch['tw_start']
        tw_end = batch['tw_end']
        service_time = batch['service_time']
        demand = batch['demand']
        l_depot_end = batch['l_depot_end'].nan_to_num(posinf=0)
        problem_type = batch['problem_type']
        is_O, is_B, is_L, is_TW = problem_type.split(1, 1)
        service_start = service_end - service_time

        depot_of_removed = route_plan_0x.gather(1, removed_idx)
        route_removal_feature_of_removed = removal_feature.gather(
            1, removed_idx[:, :, None].expand(-1, -1, 6))
        linehaul_capacity_violation_of_removed_route = route_removal_feature_of_removed[
            :, :, 0]
        backhaul_capacity_violation_of_removed_route = route_removal_feature_of_removed[
            :, :, 3]
        route_distance_limit_violation_of_removed_route = route_removal_feature_of_removed[
            :, :, 4]

        in_route_of_removal = route_plan_0x == depot_of_removed
        linehaul_capacity_violation_after_removal = torch.where(
            in_route_of_removal, linehaul_capacity_violation_of_removed_route, dynamic_feature[:, :, 0])
        backhaul_capacity_violation_after_removal = torch.where(
            in_route_of_removal, backhaul_capacity_violation_of_removed_route, dynamic_feature[:, :, 1])
        distance_limit_violation_after_removal = torch.where(
            in_route_of_removal, route_distance_limit_violation_of_removed_route, dynamic_feature[:, :, 2])

        removal_visited_time = visited_time.gather(1, removed_idx)
        node_follows_removal = in_route_of_removal & (
            visited_time > removal_visited_time)
        removed_demand = demand.gather(1, removed_idx)
        cum_backhaul_demand_after_removal = cum_demand[:, :, 1] - torch.where(
            node_follows_removal, removed_demand.clamp_max(0), 0)
        cum_linehaul_demand_after_removal = cum_demand[:, :, 0] - torch.where(
            node_follows_removal, removed_demand.clamp_min(0), 0)

        reversed_rec = rec.argsort(1)
        distance_matrix = torch.cdist(coordinates, coordinates, p=2)
        distance_matrix[:, :, 0] = torch.where(
            is_O, distance_matrix[:, :, 0], 0)
        # obtain the distance from predecessor to the successor of the removed customer
        removal_predecessor = reversed_rec.gather(1, removed_idx)
        removal_successor = rec.gather(1, removed_idx)
        break_segment = distance_matrix[torch.arange(
            bs, device=device)[:, None], removal_predecessor, removal_successor]
        service_end_of_predecessor = service_end.gather(1, removal_predecessor)
        service_start_of_successor = service_end_of_predecessor + break_segment
        time_saved_for_successor = service_start.gather(
            1, removal_successor) - service_start_of_successor
        max_tw_slack_space = service_start - tw_start
        individual_tw_slack_save = time_saved_for_successor.expand(
            bs, gs).clamp_max(max_tw_slack_space)
        tw_slack_save_of_following_nodes = torch.where((visited_time > removal_visited_time) & (route_plan_0x == depot_of_removed),
                                                       individual_tw_slack_save, time_saved_for_successor).cummin(1)[0]
        tw_slack_save = torch.where((visited_time > removal_visited_time) & (route_plan_0x == depot_of_removed),
                                    tw_slack_save_of_following_nodes, 0)
        tw_slack = tw_end - service_start
        tw_slack_after_removal = tw_slack + tw_slack_save
        tw_slack_after_removal.scatter_(1, removed_idx, 4.6)
        forward_tw_slack_after_removal = torch.where(
            (visited_time[:, None, :] >= visited_time[:, :, None]) & (
                route_plan_0x[:, None, :] == route_plan_0x[:, :, None]),
            tw_slack_after_removal[:, None, :], tw_slack_after_removal[:, :, None]).min(-1)[0]
        service_start_after_removal = tw_end - tw_slack_after_removal
        service_end_after_removal = service_start_after_removal + service_time

        linehaul_capacity_violation_after_insertion = linehaul_capacity_violation_after_removal + \
            removed_demand.clamp_min(0)
        backhaul_capacity_violation_after_insertion = backhaul_capacity_violation_after_removal + \
            removed_demand.clamp_max(0)
        backhaul_sequence_violation_after_insertion = ((cum_backhaul_demand_after_removal < 0) & (removed_demand > 0)) | (
            (cum_linehaul_demand_after_removal < (linehaul_capacity_violation_after_removal + 1)) & (removed_demand < 0))

        additional_cost_of_new_edge1 = distance_matrix.gather(
            2, removed_idx[:, :, None])
        additional_cost_of_deleted_edge = - \
            distance_matrix.gather(2, rec[:, :, None])
        additional_cost_of_new_edge2 = distance_matrix.gather(
            1, removed_idx[:, :, None].expand_as(distance_matrix)).gather(2, rec[:, :, None])
        additional_cost = additional_cost_of_new_edge1 + \
            additional_cost_of_deleted_edge + additional_cost_of_new_edge2
        additional_cost = additional_cost.squeeze(2)
        distance_limit_violation_after_insertion = distance_limit_violation_after_removal + additional_cost

        # forward_tw_slack_insert computation
        # initialization
        current_time = service_start_after_removal.clone()
        current_node = torch.arange(gs, device=device).expand(bs, gs)
        forward_tw_slack_insertion = tw_end - current_time
        # inserted node
        for i in range(gs):
            if i == 0:
                next_node = removed_idx.expand(bs, gs)
            elif i == 1:
                next_node = rec.clone()
            else:
                next_node = rec.gather(1, current_node)
            stopped = next_node < self.dummy_size
            if stopped.all():
                break
            distance_matrix_batch_index = torch.arange(
                bs, device=device)[:, None].expand(bs, gs)
            time_of_next_arrival = current_time + \
                distance_matrix[distance_matrix_batch_index, current_node,
                                next_node] + service_time.gather(1, current_node)
            current_time = torch.where(stopped, current_time, time_of_next_arrival.clamp_min(
                tw_start.gather(1, next_node)))
            forward_tw_slack_insertion = torch.where(stopped, forward_tw_slack_insertion, torch.min(
                forward_tw_slack_insertion, tw_end.gather(1, next_node) - current_time))
            current_node = torch.where(stopped, current_node, next_node)

        # apply problem type mask
        backhaul_capacity_violation_after_removal = torch.where(
            is_B, backhaul_capacity_violation_after_removal, 0)
        distance_limit_violation_after_removal = torch.where(
            is_L, distance_limit_violation_after_removal, 0)
        forward_tw_slack_after_removal = torch.where(
            is_TW, forward_tw_slack_after_removal, 0)
        service_end_after_removal = torch.where(
            is_TW, service_end_after_removal, 0)

        backhaul_capacity_violation_after_insertion = torch.where(
            is_B, backhaul_capacity_violation_after_insertion, 0)
        backhaul_sequence_violation_after_insertion = torch.where(
            is_B, backhaul_sequence_violation_after_insertion, 0)
        distance_limit_violation_after_insertion = torch.where(
            is_L, distance_limit_violation_after_insertion, 0)
        forward_tw_slack_insertion = torch.where(
            is_TW, forward_tw_slack_insertion, 0)

        dynamic_feature = torch.stack([
            linehaul_capacity_violation_after_removal,
            backhaul_capacity_violation_after_removal,
            distance_limit_violation_after_removal,
            forward_tw_slack_after_removal,
            service_end_after_removal
        ], dim=-1)

        insert_feature = torch.stack([
            linehaul_capacity_violation_after_insertion,
            additional_cost,
            backhaul_sequence_violation_after_insertion,
            backhaul_capacity_violation_after_insertion,
            distance_limit_violation_after_insertion,
            forward_tw_slack_insertion,
        ], dim=-1)
        return dynamic_feature, insert_feature


class VRPDataset(Dataset):  # 数据集生成器，VRPALL修改1：增加了各个属性生成
    def __init__(self, filename=None, size=20, num_samples=10000, offset=0, distribution=None, DUMMY_RATE=0.0, problem='VRP', seed=1234, use_fixed_seed=True, external_sol_file=None, external_sol_key='actions'):
        """
        Args:
            filename: Path to the dataset file. If None, generate random instances.
            size: Number of nodes in the graph (including depot).
            num_samples: Number of samples to generate if filename is None.
            offset: Offset for loading data from file.
            distribution: Distribution type (not used in current implementation).
            DUMMY_RATE: Rate of dummy nodes.
            problem: Problem type ('VRP', 'CVRP', 'VRPTW', etc.).
            seed: Random seed for generating consistent instances (default: 1234).
            use_fixed_seed: Whether to use the fixed seed for generation (default: True).
                            If True and filename is None, ensures generated instances are identical across runs.
        """
        assert DUMMY_RATE > 0 and DUMMY_RATE <= 1, "DUMMY_RATE should be in (0, 1]"
        super(VRPDataset, self).__init__()

        self.data = []
        self.real_size = size  # the number of real nodes in cvrp
        self.problem = problem
        self.size = int(np.ceil(size * (1 + DUMMY_RATE)))
        dummy_size = self.size - self.real_size  # dummy节点数量
        num_samples_new = num_samples
        if filename is not None:  # 加载
            if os.path.isdir(filename) or os.path.splitext(filename)[1].lower() in {'.vrp', '.sol'}:
                self._load_vrplib(filename, offset, num_samples_new)
                self.N = len(self.data)
                print(f'{self.N} instances initialized.')
                return
            if os.path.splitext(filename)[1] == '.pkl':
                with open(filename, 'rb') as f:
                    data = pickle.load(f)
                self.data = [self.make_instance(
                    args) for args in data[offset:offset+num_samples_new]]
            elif os.path.splitext(filename)[1] == '.pt':
                self.data = torch.load(filename)
            elif os.path.splitext(filename)[1] == '.npz':
                with open(filename, 'rb') as f:
                    data = dict(np.load(f))
                N = data['locs'].shape[0]
                sidecar_sol_file = external_sol_file
                if sidecar_sol_file is None:
                    candidate = os.path.join(
                        os.path.dirname(filename),
                        f'{self.real_size}_sol_moses.npz'
                    )
                    if os.path.exists(candidate):
                        sidecar_sol_file = candidate

                external_actions = None
                if sidecar_sol_file is not None:
                    with open(sidecar_sol_file, 'rb') as f:
                        sol_data = dict(np.load(f))
                    if external_sol_key not in sol_data:
                        raise KeyError(
                            f"External solution file {sidecar_sol_file} does not contain key '{external_sol_key}'."
                        )
                    external_actions = sol_data[external_sol_key]
                    if external_actions.shape[0] < N:
                        raise ValueError(
                            f"External solution rows ({external_actions.shape[0]}) are fewer than dataset instances ({N})."
                        )

                for i in range(N):
                    # Per-instance problem_type (O B L TW). Single-task datasets are
                    # uniform, so this reduces to the previous key-presence heuristic;
                    # mixed (mtvrp) datasets carry every key but vary per instance, so
                    # each flag is resolved from the instance's actual values.
                    problem_type = self._infer_problem_type(data, i)
                    coordinates = torch.from_numpy(data['locs'][i]).float()
                    coordinates = torch.cat(
                        (coordinates[:1].repeat(dummy_size, 1), coordinates[1:]), 0)
                    demand_linehaul = torch.from_numpy(
                        data['demand_linehaul'][i]).float()
                    if problem_type[1]:
                        demand_backhaul = torch.from_numpy(
                            data['demand_backhaul'][i]).float()
                        demand = demand_linehaul - demand_backhaul
                    else:
                        demand = demand_linehaul
                    demand = torch.cat((torch.zeros(dummy_size), demand))
                    if problem_type[2]:
                        l_depot_end = Tensor(
                            data['distance_limit'][i, 0:1]).float()
                    else:
                        l_depot_end = torch.full(
                            (1,), float('inf'), dtype=torch.float32)
                    if problem_type[3]:
                        tw_start = torch.from_numpy(
                            data['time_windows'][i, :, 0]).float()
                        tw_end = torch.from_numpy(
                            data['time_windows'][i, :, 1]).float()
                        service_time = torch.from_numpy(
                            data['service_time'][i]).float()
                        tw_start = torch.cat(
                            (torch.zeros(dummy_size - 1), tw_start))
                        tw_end = torch.cat(
                            # type: ignore
                            (tw_end[0:1].repeat(dummy_size - 1), tw_end))
                        service_time = torch.cat(
                            (torch.zeros(dummy_size - 1), service_time))
                    else:
                        tw_start = torch.zeros(self.size, dtype=torch.float32)
                        tw_end = torch.full((self.size,), float(
                            'inf'), dtype=torch.float32)
                        service_time = torch.zeros(
                            self.size, dtype=torch.float32)
                    sample = {'problem_type': problem_type,  # O B L TW
                              'coordinates': coordinates, 'demand': demand,  # CVRP
                              'tw_start': tw_start, 'tw_end': tw_end, 'service_time': service_time,  # VRPTW
                              'l_depot_end': l_depot_end}  # VRPL
                    if external_actions is not None:
                        sample['external_actions'] = torch.from_numpy(
                            external_actions[i]).long()
                    self.data.append(sample)

        else:
            # Set random seed if configured to ensure consistency
            rng_state = None
            if use_fixed_seed:
                # Save current RNG state to restore later (avoid side effects on other modules)
                rng_state = torch.get_rng_state()
                # Data generation uses CPU tensors. torch.manual_seed would
                # also reset CUDA policy RNGs, which are not restored here.
                torch.random.default_generator.manual_seed(seed)

            speed = 1.0
            depot_end = 2.8
            time_end = 4.6
            backhaul_ratio = 0.2
            service_time_min = 0.15
            service_time_max = 0.18
            tw_length_min = 0.18
            tw_length_max = 0.2
            demand_min = 1
            demand_max = 10

            self.data = []
            i = 0
            TW_flag = False
            problem_type = self.generate_problem_type()
            while i < num_samples_new:
                i = i + 1
                if (not TW_flag):  # 若违反时间窗约束，则重新生成，此时不更改问题类型
                    problem_type = self.generate_problem_type()  # O B L TW
                    # problem_type = Tensor([1,1,1,1]).bool() # O B L TW #临时，既OVRPBLTW
                else:
                    TW_flag = False
                # CVRP#
                coordinates = torch.cat((torch.FloatTensor(1, 2).uniform_(0, 1).repeat(dummy_size, 1),
                                        torch.FloatTensor(self.real_size, 2).uniform_(0, 1)), 0)
                demand = torch.cat((torch.zeros(dummy_size),
                                    torch.FloatTensor(self.real_size).uniform_(demand_min, demand_max).long() / CAPACITIES[self.real_size]), 0)
                l_depot_end = torch.full(
                    (1,), float('inf'), dtype=torch.float32)

                # VRPB#
                if (problem_type[1] == 1):
                    backhauls_index = torch.randperm(self.real_size)[:int(
                        (self.real_size)*backhaul_ratio)]+(self.size - self.real_size)
                    demand[backhauls_index] = -1 * demand[backhauls_index]

                # VRPL#
                if (problem_type[2] == 1):
                    to_depot = torch.cdist(
                        coordinates[dummy_size:, :], coordinates[:1, :], p=2) / speed
                    max_to_depot = torch.max(to_depot)
                    dist_lower_bound = 2*max_to_depot + 1e-6
                    max_l_depot_end = torch.maximum(torch.full_like(
                        dist_lower_bound, depot_end), dist_lower_bound).reshape(1)
                    # sample l_depot_end between dist_lower_bound and max_l_depot_end
                    l_depot_end = torch.rand(
                        1) * (max_l_depot_end - dist_lower_bound) + dist_lower_bound

                # VRPTW#
                if (problem_type[3] == 1):
                    service_time = service_time_min + (service_time_max-service_time_min) * \
                        torch.rand(self.real_size)
                    to_depot = torch.cdist(coordinates[dummy_size:, :], coordinates[:1, :], p=2).clamp_min(
                        1e-6).squeeze(-1) / speed
                    tw_length = tw_length_min + \
                        (tw_length_max-tw_length_min) * \
                        torch.rand(self.real_size)
                    h_max = (time_end - service_time - tw_length) / \
                        to_depot * speed - 1
                    tw_start = (
                        1+(h_max-1)*torch.rand(self.real_size)) * to_depot / speed
                    tw_end = tw_start + tw_length
                    tw_start = torch.cat(
                        (torch.zeros(dummy_size, dtype=torch.float32), tw_start), 0)
                    tw_end = torch.cat(
                        (torch.full((dummy_size,), time_end, dtype=torch.float32), tw_end), 0)
                    service_time = torch.cat(
                        (torch.zeros(dummy_size, dtype=torch.float32), service_time), 0)
                    to_depot_judge = torch.zeros_like(tw_start)
                    if problem_type[1] == 1:
                        to_depot_judge[dummy_size:] += to_depot
                    TW_flag = (tw_start + service_time +
                               to_depot_judge > time_end + 0.00001).any()
                else:
                    tw_start = torch.zeros(self.size, dtype=torch.float32)
                    tw_end = torch.full((self.size, 1), float(
                        'inf'), dtype=torch.float32).squeeze()
                    service_time = torch.zeros(self.size, dtype=torch.float32)

                if (TW_flag):
                    num_samples_new = num_samples_new + 1
                else:
                    self.data.append({'problem_type': problem_type,  # O B L TW
                                      'coordinates': coordinates, 'demand': demand,  # CVRP
                                      'tw_start': tw_start, 'tw_end': tw_end, 'service_time': service_time,  # VRPTW
                                      'l_depot_end': l_depot_end})  # VRPL

            # Restore random seed if it was changed
            if use_fixed_seed and rng_state is not None:
                torch.set_rng_state(rng_state)

        self.N = len(self.data)
        print(f'{self.N} instances initialized.')

    def _infer_problem_type(self, data, i):
        """Derive the per-instance problem_type (O, B, L, TW) from raw npz fields.

        Single-task datasets are uniform across instances, so this reduces to the
        previous key-presence heuristic and stays backward compatible. Mixed
        (mtvrp) datasets carry every key but the active constraints vary per
        instance, so each flag is resolved from the instance's actual values:
          O  -> open_route[i] is True
          B  -> any positive demand_backhaul[i]
          L  -> finite distance_limit[i]
          TW -> any finite time-window end or nonzero service_time[i]
        """
        is_open = bool(data['open_route'][i, 0]) if 'open_route' in data else False
        is_backhaul = bool((data['demand_backhaul'][i] > 0).any()) \
            if 'demand_backhaul' in data else False
        is_limited = bool(np.isfinite(data['distance_limit'][i, 0])) \
            if 'distance_limit' in data else False
        is_tw = False
        if 'time_windows' in data:
            is_tw = bool(np.isfinite(data['time_windows'][i, :, 1]).any()
                         or (data['service_time'][i] != 0).any())
        return torch.BoolTensor([is_open, is_backhaul, is_limited, is_tw])

    def _load_vrplib(self, filename, offset, num_samples_new):
        if vrplib is None:
            raise ImportError(
                'vrplib is required to load VRPLIB files. Please install it with `python -m pip install vrplib`.')

        source_path = Path(filename)
        if source_path.is_dir():
            instance_paths = sorted(source_path.rglob('*.vrp'))
        elif source_path.suffix.lower() == '.sol':
            instance_paths = [source_path.with_suffix('.vrp')]
        else:
            instance_paths = [source_path]

        instance_paths = instance_paths[offset:offset + num_samples_new]
        for instance_path in instance_paths:
            if not instance_path.exists():
                raise FileNotFoundError(f'VRPLIB instance file not found: {instance_path}')
            instance = vrplib.read_instance(str(instance_path), instance_format='vrplib')
            self.data.append(self._convert_vrplib_instance(instance))

    def _convert_vrplib_instance(self, instance):
        node_coord = torch.as_tensor(instance['node_coord'], dtype=torch.float32)
        demand = torch.as_tensor(instance['demand'], dtype=torch.float32)

        depot_indices = torch.as_tensor(instance.get('depot', [1]), dtype=torch.long).view(-1)
        depot_index = int(depot_indices[0].item())
        if depot_index >= node_coord.size(0):
            depot_index -= 1
        if depot_index < 0 or depot_index >= node_coord.size(0):
            raise ValueError(f'Invalid depot index in VRPLIB instance: {instance.get("depot")}')

        customer_indices = [idx for idx in range(node_coord.size(0)) if idx != depot_index]
        customer_coords = node_coord[customer_indices]
        customer_demand = demand[customer_indices]

        real_size = node_coord.size(0) - 1
        if real_size < self.real_size:
            raise ValueError(
                f'VRPLIB instance size mismatch: expected at least {self.real_size} customers, got {real_size}.')

        full_customer_coords = customer_coords
        full_customer_demand = customer_demand / float(instance.get('capacity', 1.0))

        if real_size > self.real_size:
            selected_idx = torch.randperm(real_size)[:self.real_size]
            selected_idx = torch.sort(selected_idx)[0]
            customer_coords = full_customer_coords[selected_idx]
            customer_demand = full_customer_demand[selected_idx]
        else:
            selected_idx = torch.arange(self.real_size, dtype=torch.long)
            customer_demand = full_customer_demand

        coordinates = torch.cat(
            (node_coord[depot_index:depot_index + 1].repeat(self.size - self.real_size, 1), customer_coords), 0)
        demand_tensor = torch.cat(
            (torch.zeros(self.size - self.real_size, dtype=torch.float32), customer_demand), 0)

        problem_type = torch.BoolTensor([
            'open' in str(instance.get('type', '')).lower(),
            'backhaul' in str(instance.get('type', '')).lower(),
            'distance' in str(instance.get('type', '')).lower(),
            'tw' in str(instance.get('type', '')).lower() or 'time_window' in instance,
        ])

        if 'time_window' in instance:
            time_window = torch.as_tensor(instance['time_window'], dtype=torch.float32)
            full_customer_tw_start = time_window[customer_indices, 0]
            full_customer_tw_end = time_window[customer_indices, 1]
            customer_tw_start = full_customer_tw_start[selected_idx]
            customer_tw_end = full_customer_tw_end[selected_idx]
            tw_start = torch.cat(
                (torch.zeros(self.size - self.real_size, dtype=torch.float32), customer_tw_start), 0)
            tw_end = torch.cat(
                (torch.full((self.size - self.real_size, ), float('inf'), dtype=torch.float32), customer_tw_end), 0)
        else:
            tw_start = torch.zeros(self.size, dtype=torch.float32)
            tw_end = torch.full((self.size,), float('inf'), dtype=torch.float32)
            full_customer_tw_start = torch.zeros(real_size, dtype=torch.float32)
            full_customer_tw_end = torch.full((real_size,), float('inf'), dtype=torch.float32)

        if 'service_time' in instance:
            service_time_raw = torch.as_tensor(instance['service_time'], dtype=torch.float32)
            full_customer_service = service_time_raw[customer_indices]
            customer_service = full_customer_service[selected_idx]
            service_time = torch.cat(
                (torch.zeros(self.size - self.real_size, dtype=torch.float32), customer_service), 0)
        else:
            service_time = torch.zeros(self.size, dtype=torch.float32)
            full_customer_service = torch.zeros(real_size, dtype=torch.float32)

        if 'distance_limit' in instance:
            l_depot_end = torch.as_tensor(instance['distance_limit'], dtype=torch.float32).view(-1)[:1]
        else:
            l_depot_end = torch.full((1,), float('inf'), dtype=torch.float32)

        sample = {'problem_type': problem_type,
                  'coordinates': coordinates,
                  'demand': demand_tensor,
                  'tw_start': tw_start,
                  'tw_end': tw_end,
                  'service_time': service_time,
                  'l_depot_end': l_depot_end}

        if real_size > self.real_size:
            sample['full_customer_coordinates'] = full_customer_coords
            sample['full_customer_demand'] = full_customer_demand
            sample['full_customer_tw_start'] = full_customer_tw_start
            sample['full_customer_tw_end'] = full_customer_tw_end
            sample['full_customer_service_time'] = full_customer_service

        return sample

    def generate_problem_type(self):
        if self.problem == 'vrp':
            return torch.rand(4) > 0.5
        if self.problem == 'mvmoe':
            rand_idx = torch.randint(0, 6, (1,))
            if rand_idx == 0:
                return torch.BoolTensor([0, 0, 0, 0])
            elif rand_idx == 1:
                return torch.BoolTensor([1, 0, 0, 0])
            elif rand_idx == 2:
                return torch.BoolTensor([0, 1, 0, 0])
            elif rand_idx == 3:
                return torch.BoolTensor([0, 0, 1, 0])
            elif rand_idx == 4:
                return torch.BoolTensor([0, 0, 0, 1])
            elif rand_idx == 5:
                return torch.BoolTensor([0, 1, 1, 1])
        is_open = 'o' in self.problem
        is_backhaul = 'b' in self.problem
        is_limited = 'l' in self.problem
        is_tw = 'tw' in self.problem
        return torch.BoolTensor([is_open, is_backhaul, is_limited, is_tw])

    def make_instance(self, args):
        depot, loc, demand, capacity, *args = args

        depot = torch.FloatTensor(depot)
        loc = torch.FloatTensor(loc)
        demand = torch.FloatTensor(demand)

        coordinates = torch.cat((depot.view(-1, 2).repeat(
            self.size - self.real_size, 1), loc), 0)
        demand = torch.cat((torch.zeros(self.size - self.real_size),
                           demand / capacity), 0)
        # Legacy CVRP tuples do not include optional O/B/L/TW fields; provide CVRP defaults.
        problem_type = torch.zeros(4, dtype=torch.bool)
        tw_start = torch.zeros(self.size, dtype=torch.float32)
        tw_end = torch.full((self.size,), float('inf'), dtype=torch.float32)
        service_time = torch.zeros(self.size, dtype=torch.float32)
        l_depot_end = torch.full((1,), float('inf'), dtype=torch.float32)

        return {
            'problem_type': problem_type,
            'coordinates': coordinates,
            'demand': demand,
            'tw_start': tw_start,
            'tw_end': tw_end,
            'service_time': service_time,
            'l_depot_end': l_depot_end,
        }

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        return self.data[idx]
