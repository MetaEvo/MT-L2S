from torch.utils.data import Dataset
import torch
import pickle
import os
import numpy as np
from utils import augmentation
from utils.context import Context


class TSP(object):

    NAME = 'tsp'

    def __init__(self, p_size, init_val_met='random', with_assert=False, DUMMY_RATE=0.0, k=4, with_bonus=False, with_regular=False, problem='tsp', method='k_opt', zeta=0.1, c_epsilon_weight=1.0, b_epsilon_weight=1.0, l_epsilon_weight=1.0, tw_epsilon_weight=1.0, soft_infeasible_threshold_union=False, epsilon_weight=1.0):
        self.name = problem
        self.method = method
        self.size = p_size
        self.real_size = p_size
        self.dummy_size = 0
        self.init_val_met = init_val_met
        self.k_max = k
        self.state = 'eval'
        self.do_assert = with_assert
        self.with_bonus = with_bonus
        self.with_regular = with_regular
        self.zeta = zeta
        self.c_epsilon_weight = c_epsilon_weight
        self.b_epsilon_weight = b_epsilon_weight
        self.l_epsilon_weight = l_epsilon_weight
        self.tw_epsilon_weight = tw_epsilon_weight
        self.soft_infeasible_threshold_union = soft_infeasible_threshold_union
        self.epsilon_weight = epsilon_weight
        print(f'TSP with {self.size} nodes.',
              f'MAX {self.k_max}-opt.',
              ' Do assert:', with_assert)

    def train(self):
        self.state = 'train'

    def eval(self):
        self.state = 'eval'

    def augment(self, batch, val_m, only_copy=False):
        bs, gs, dim = batch['coordinates'].size()
        if only_copy:
            coordinates = batch['coordinates'].unsqueeze(1).expand(
                bs, val_m, gs, dim).clone().reshape(-1, gs, dim)
        else:
            coordinates = batch['coordinates'].unsqueeze(1).expand(
                bs, val_m, gs, dim).clone()
            coordinates = augmentation(coordinates, val_m).reshape(-1, gs, dim)

        out = {'coordinates': coordinates}
        if 'problem_type' in batch:
            out['problem_type'] = batch['problem_type'].unsqueeze(1).expand(
                bs, val_m, -1).clone().reshape(-1, batch['problem_type'].size(-1))
        return out

    def input_feature_encoding(self, batch):
        coordinates = batch['coordinates'].clone()
        zeros = torch.zeros(
            coordinates.size(0), coordinates.size(1), 6, device=coordinates.device, dtype=coordinates.dtype)
        return torch.cat((coordinates, zeros), dim=-1)

    def get_initial_solutions(self, batch):
        coordinates = batch['coordinates']
        batch_size = coordinates.size(0)

        def get_solution(methods):
            if methods == 'random':
                order = torch.rand(batch_size, self.size, device=coordinates.device).argsort().long()
                rec = torch.zeros(batch_size, self.size, device=coordinates.device, dtype=torch.long)
                index = torch.zeros(batch_size, 1, device=coordinates.device, dtype=torch.long)
                for i in range(self.size - 1):
                    rec.scatter_(1, order.gather(1, index + i), order.gather(1, index + i + 1))
                rec.scatter_(1, order[:, -1].view(-1, 1), order.gather(1, index))
                return rec

            if methods == 'greedy':
                candidates = torch.ones(batch_size, self.size, device=coordinates.device, dtype=torch.bool)
                rec = torch.zeros(batch_size, self.size, device=coordinates.device, dtype=torch.long)
                selected_node = torch.zeros(batch_size, 1, device=coordinates.device, dtype=torch.long)
                candidates.scatter_(1, selected_node, 0)

                for _ in range(self.size - 1):
                    d1 = coordinates.gather(1, selected_node.unsqueeze(-1).expand(batch_size, self.size, 2))
                    dists = (d1 - coordinates).norm(p=2, dim=2)
                    dists[~candidates] = 1e5

                    next_selected_node = dists.min(-1)[1].view(-1, 1)
                    rec.scatter_(1, selected_node, next_selected_node)
                    candidates.scatter_(1, next_selected_node, 0)
                    selected_node = next_selected_node

                return rec

            raise NotImplementedError()

        return get_solution(self.init_val_met).expand(batch_size, self.size).clone()

    def step(self, batch, rec, action, obj, feasible_history, t, weights=0):
        bs = rec.size(0)
        pre_bsf = obj[:, 1:].clone()

        if self.method == 'k_opt':
            next_state = self.k_opt(rec, action)
        elif self.method == 'remove_reinsert':
            next_state = self.remove_reinsert(rec, action)
        else:
            raise NotImplementedError(f'Unknown method: {self.method}')

        next_obj, context = self.get_costs(batch, next_state, True)

        now_obj = pre_bsf.clone()
        now_obj[:, 0] = next_obj.clone()
        now_obj[:, 1] = next_obj.clone()
        now_bsf = torch.min(pre_bsf, now_obj)
        rewards = (pre_bsf - now_bsf)
        reward = torch.cat((rewards[:, :1], rewards[:, :1] * 0., rewards[:, :1] * 0.), -1)

        feasible_history = feasible_history.clone()
        context2 = torch.zeros(bs, 9, device=rec.device)
        context2[:, -1] = 1

        zeros_es = torch.zeros(bs, 1, device=rec.device)
        zeros_5 = torch.zeros(bs, 5, device=rec.device)
        zeros_4 = torch.zeros(bs, 4, device=rec.device)
        zeros_1 = torch.zeros(bs, device=rec.device)
        # Keep the info tuple layout compatible with VRP:
        # 8 ES features + 7 constraint-related entries.
        info = (
            zeros_es,
            zeros_es,
            zeros_es,
            zeros_es,
            zeros_es,
            zeros_es,
            zeros_es,
            zeros_es,
            zeros_5,
            zeros_4,
            zeros_1,
            zeros_1,
            zeros_1,
            zeros_1,
            zeros_1,
        )

        out = (
            next_state,
            reward,
            torch.cat((next_obj[:, None], now_bsf), -1),
            feasible_history,
            context,
            context2,
            info,
        )

        return out

    def k_opt(self, rec, action):
        selected_index = action[:, :self.k_max]
        left = action[:, self.k_max:2*self.k_max]
        right = action[:, 2*self.k_max:]

        rec_next = rec.clone()
        right_nodes = rec.gather(1, selected_index)
        argsort = rec.argsort()

        rec_next.scatter_(1, left, right)
        cur = left[:, :1].clone()
        for _ in range(self.size - 2):
            next_cur = rec_next.gather(1, cur)
            pre_next_wrt_old = argsort.gather(1, next_cur)
            reverse_link_condition = ((cur != pre_next_wrt_old) & ~((next_cur == right_nodes).any(-1, True)))
            next_next_cur = rec_next.gather(1, next_cur)
            rec_next.scatter_(1, next_cur, torch.where(reverse_link_condition, pre_next_wrt_old, next_next_cur))
            cur = next_cur

        return rec_next

    def remove_reinsert(self, rec, action):
        bs = rec.size(0)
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
        return current_rec

    def get_order(self, rec, return_solution=False):
        bs, p_size = rec.size()
        visited_time = torch.zeros((bs, p_size), device=rec.device)
        pre = torch.zeros((bs,), device=rec.device).long()
        batch_idx = torch.arange(bs, device=rec.device)
        for i in range(p_size - 1):
            visited_time[batch_idx, rec[batch_idx, pre]] = i + 1
            pre = rec[batch_idx, pre]
        if return_solution:
            return visited_time.argsort()
        return visited_time.long()

    def check_feasibility(self, rec):
        p_size = self.size
        assert (
            (torch.arange(p_size, out=rec.new())).view(1, -1).expand_as(rec) ==
            rec.sort(1)[0]
        ).all(), ((
            (torch.arange(p_size, out=rec.new())).view(1, -1).expand_as(rec) ==
            rec.sort(1)[0]
        ).sum(-1), 'not visiting all nodes')

        real_solution = self.get_order(rec, True)

        assert (
            (torch.arange(p_size, out=rec.new())).view(1, -1).expand_as(rec) ==
            real_solution.sort(1)[0]
        ).all(), ((
            (torch.arange(p_size, out=rec.new())).view(1, -1).expand_as(rec) ==
            real_solution.sort(1)[0]
        ).sum(-1), 'not valid tour')

    def _build_context(self, rec, batch):
        bs, p_size = rec.size()
        visited_time = self.get_order(rec, False)
        route_plan_0x = torch.zeros(bs, p_size, device=rec.device, dtype=torch.long)
        zeros_f = torch.zeros(bs, p_size, device=rec.device)
        zeros_route = torch.zeros(bs, p_size, 2, device=rec.device)
        zeros_single = torch.zeros(bs, 1, device=rec.device)
        return Context(
            route_plan_0x,
            visited_time,
            zeros_f,
            zeros_route,
            zeros_f,
            zeros_single,
            zeros_f,
            zeros_single,
        )

    def get_costs(self, batch, rec, get_context=False, check_full_feasibility=False):
        coor = batch['coordinates']
        real_solution = self.get_order(rec, True)
        real_coor = coor.gather(
            1, real_solution.long().unsqueeze(-1).expand(real_solution.size(0), real_solution.size(1), 2))
        real_next = real_coor.roll(shifts=-1, dims=1)
        cost = (real_coor - real_next).norm(p=2, dim=2).sum(1)

        if self.do_assert or check_full_feasibility:
            self.check_feasibility(rec)

        if get_context:
            return cost, self._build_context(rec, batch)
        return cost

    def get_dynamic_feature(self, rec, batch, context):
        bs, gs = rec.size()
        visited_time = context.visited_time if hasattr(context, 'visited_time') else self.get_order(rec, False)

        coordinates = batch['coordinates']
        distance_matrix = torch.cdist(coordinates, coordinates, p=2)
        reversed_rec = rec.argsort(1)
        next_segment = distance_matrix.gather(2, rec[:, :, None]).squeeze(2)
        pre_segment = distance_matrix.gather(1, reversed_rec[:, None, :]).squeeze(1)
        pre_distance_matrix = distance_matrix.gather(1, reversed_rec[:, :, None].expand_as(distance_matrix))
        break_segment = pre_distance_matrix.gather(2, rec[:, :, None]).squeeze(2)
        additional_cost = next_segment + pre_segment - break_segment

        dynamic_feature = torch.zeros(bs, gs, 5, device=rec.device)
        removal_feature = torch.zeros(bs, gs, 6, device=rec.device)
        removal_feature[:, :, 1] = -additional_cost
        return visited_time, dynamic_feature, removal_feature

    def update_dynamic_feature(self, dynamic_feature, removal_feature, removed_idx, context, batch, rec):
        bs, gs = rec.size()
        device = rec.device

        coordinates = batch['coordinates']
        distance_matrix = torch.cdist(coordinates, coordinates, p=2)

        additional_cost_of_new_edge1 = distance_matrix.gather(2, removed_idx[:, :, None])
        additional_cost_of_deleted_edge = -distance_matrix.gather(2, rec[:, :, None])
        additional_cost_of_new_edge2 = distance_matrix.gather(
            1, removed_idx[:, :, None].expand_as(distance_matrix)
        ).gather(2, rec[:, :, None])
        additional_cost = (
            additional_cost_of_new_edge1 +
            additional_cost_of_deleted_edge +
            additional_cost_of_new_edge2
        ).squeeze(2)

        dynamic_feature_tsp = torch.zeros_like(dynamic_feature)
        insert_feature_tsp = torch.zeros(bs, gs, 6, device=device)
        # Keep insertion feature compatible with Decoder: channel 1 stores insertion delta cost.
        insert_feature_tsp[:, :, 1] = additional_cost
        return dynamic_feature_tsp, insert_feature_tsp

    def get_insertion_violation_weight(
            self, rec, removed_idx, batch):
        return torch.zeros_like(rec, dtype=torch.float)

    def get_insertion_additional_cost(self, rec, removed_idx, batch):
        coordinates = batch['coordinates']
        distance_matrix = torch.cdist(coordinates, coordinates, p=2)
        removed_to_candidate = distance_matrix.gather(
            2, removed_idx[:, :, None]).squeeze(-1)
        deleted_edge = distance_matrix.gather(
            2, rec[:, :, None]).squeeze(-1)
        removed_to_successor = distance_matrix.gather(
            1, removed_idx[:, :, None].expand_as(distance_matrix)
        ).gather(2, rec[:, :, None]).squeeze(-1)
        return removed_to_candidate - deleted_edge + removed_to_successor

    @staticmethod
    def get_normalized_insertion_cost_bias(additional_cost, blocked=None, eps=1e-6):
        valid = torch.ones_like(additional_cost, dtype=torch.bool) if blocked is None else ~blocked
        valid_count = valid.sum(-1, keepdim=True).clamp_min(1)
        masked_cost = torch.where(valid, additional_cost, torch.zeros_like(additional_cost))
        mean = masked_cost.sum(-1, keepdim=True) / valid_count
        centered = torch.where(valid, additional_cost - mean, torch.zeros_like(additional_cost))
        variance = centered.square().sum(-1, keepdim=True) / valid_count
        bias = -(additional_cost - mean) / torch.sqrt(variance + eps)
        return torch.where(valid, bias, torch.zeros_like(bias))

    @staticmethod
    def make_dataset(*args, **kwargs):
        return TSPDataset(*args, **kwargs)


class TSPDataset(Dataset):
    def __init__(self, filename=None, size=20, num_samples=10000, offset=0, distribution=None, DUMMY_RATE=None, problem='tsp', seed=1234, use_fixed_seed=True, external_sol_file=None, external_sol_key='actions'):
        super(TSPDataset, self).__init__()

        self.data = []
        self.size = size
        self.problem = problem
        self.problem_type = torch.zeros(4, dtype=torch.bool)

        if filename is not None:
            ext = os.path.splitext(filename)[1]
            if ext == '.pkl':
                with open(filename, 'rb') as f:
                    data = pickle.load(f)
                self.data = [self.make_instance(args) for args in data[offset:offset+num_samples]]
            elif ext == '.npz':
                with open(filename, 'rb') as f:
                    data = dict(np.load(f))
                locs = data['locs']
                self.data = [self.make_instance(locs[i]) for i in range(min(num_samples, locs.shape[0]))]
            else:
                raise AssertionError('file name error')
        else:
            self.data = [self.make_instance(torch.FloatTensor(self.size, 2).uniform_(0, 1)) for _ in range(num_samples)]

        self.N = len(self.data)
        print(f'{self.N} instances initialized.')

    def make_instance(self, args):
        if isinstance(args, dict):
            coordinates = args.get('coordinates', args.get('locs'))
        else:
            coordinates = args[0] if isinstance(args, (list, tuple)) and len(args) == 1 else args
        return {'coordinates': torch.as_tensor(coordinates, dtype=torch.float32),
                'problem_type': self.problem_type.clone()}

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        return self.data[idx]
