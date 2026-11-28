import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.nn.parameter import Parameter
import numpy as np
import math

from problems.problem_vrp import VRP
from utils.context import Context


class MultiHeadPosCompat(nn.Module):
    def __init__(
            self,
            n_heads,
            input_dim,
            layer_num,
            embed_dim=None,
            val_dim=None,
            key_dim=None,
    ):
        super(MultiHeadPosCompat, self).__init__()

        if val_dim is None:
            val_dim = embed_dim // n_heads
        if key_dim is None:
            key_dim = val_dim

        self.n_heads = n_heads
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.val_dim = val_dim
        self.key_dim = key_dim
        self.layer_num = layer_num

        self.W_query = Parameter(torch.Tensor(
            layer_num * n_heads, input_dim, key_dim))
        self.W_key = Parameter(torch.Tensor(
            layer_num * n_heads, input_dim, key_dim))

        self.init_parameters()

    def init_parameters(self):

        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """return the compatibility matrix bias for each layer of encoder

        Args:
            h (torch.Tensor): the input tensor of shape (batch_size, graph_size, input_dim)

        Returns:
            torch.Tensor: the compatibility matrix bias of shape (layer_num, batch_size * n_heads, graph_size, graph_size)
        """
        batch_size, graph_size, input_dim = h.size()
        posflat = h.contiguous().view(-1, input_dim)

        # last dimension can be different for keys and values
        shp = (self.layer_num * self.n_heads, batch_size, graph_size, -1)

        # Calculate queries, (layer_num * n_heads, n_query, graph_size, key/val_size)
        Q = torch.matmul(posflat, self.W_query).view(shp)
        K = torch.matmul(posflat, self.W_key).view(shp)

        # Calculate compatibility (layer_num, batch_size * n_heads, n_query, graph_size)
        compatibility = torch.matmul(
            Q, K.transpose(2, 3)) / math.sqrt(self.key_dim)
        compatibility = compatibility.view(
            self.layer_num, self.n_heads, batch_size, graph_size, graph_size)
        compatibility = compatibility.transpose(1, 2).contiguous().view(
            self.layer_num, batch_size * self.n_heads, graph_size, graph_size)
        return compatibility


class ScaledDotProductMultiheadAttention(nn.MultiheadAttention):
    def __init__(self, *args, attention_logit_scale=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        if attention_logit_scale <= 0:
            raise ValueError("attention_logit_scale must be positive")
        self.attention_logit_scale = float(attention_logit_scale)

    def forward(
        self,
        query,
        key,
        value,
        key_padding_mask=None,
        need_weights=True,
        attn_mask=None,
        average_attn_weights=True,
        is_causal=False,
    ):
        if not self._qkv_same_embed_dim:
            raise NotImplementedError(
                "ScaledDotProductMultiheadAttention expects matching q/k/v dimensions")
        if query is not key or key is not value:
            raise NotImplementedError(
                "ScaledDotProductMultiheadAttention is implemented for self-attention")

        if not self.batch_first:
            query = query.transpose(0, 1)

        batch_size, target_len, embed_dim = query.size()
        head_dim = embed_dim // self.num_heads
        if head_dim * self.num_heads != embed_dim:
            raise ValueError("embed_dim must be divisible by num_heads")

        qkv = F.linear(query, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch_size, target_len, self.num_heads,
                   head_dim).transpose(1, 2)
        k = k.view(batch_size, target_len, self.num_heads,
                   head_dim).transpose(1, 2)
        v = v.view(batch_size, target_len, self.num_heads,
                   head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)

        if attn_mask is not None:
            if attn_mask.dim() == 2:
                attn_mask = attn_mask.view(1, 1, target_len, target_len)
            elif attn_mask.dim() == 3:
                attn_mask = attn_mask.view(
                    batch_size, self.num_heads, target_len, target_len)
            elif attn_mask.dim() != 4:
                raise ValueError(
                    f"Unsupported attn_mask rank: {attn_mask.dim()}")

            if attn_mask.dtype == torch.bool:
                logits = logits.masked_fill(attn_mask, float("-inf"))
            else:
                logits = logits + attn_mask.to(
                    device=logits.device, dtype=logits.dtype)

        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.view(
                batch_size, 1, 1, target_len)
            logits = logits.masked_fill(key_padding_mask, float("-inf"))

        if is_causal:
            causal_mask = torch.ones(
                target_len, target_len, dtype=torch.bool,
                device=logits.device).triu(1)
            logits = logits.masked_fill(causal_mask, float("-inf"))

        logits = logits * self.attention_logit_scale
        attn_weights = F.softmax(logits, dim=-1)
        attn_weights = F.dropout(
            attn_weights, p=self.dropout, training=self.training)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, target_len, embed_dim)
        attn_output = self.out_proj(attn_output)

        if not self.batch_first:
            attn_output = attn_output.transpose(0, 1)

        if not need_weights:
            return attn_output, None

        if average_attn_weights:
            attn_weights = attn_weights.mean(dim=1)
        return attn_output, attn_weights


class ScaledTransformerEncoderLayer(nn.Module):
    def __init__(
            self,
            d_model,
            nhead,
            dim_feedforward=2048,
            dropout=0.1,
            activation=F.relu,
            layer_norm_eps=1e-5,
            batch_first=False,
            norm_first=False,
            bias=True,
            attention_logit_scale=1.0,
    ):
        super().__init__()
        self.self_attn = ScaledDotProductMultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            bias=bias,
            batch_first=batch_first,
            attention_logit_scale=attention_logit_scale,
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias)
        self.norm_first = norm_first
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = activation

    def forward(
            self,
            src,
            src_mask=None,
            src_key_padding_mask=None,
            is_causal=False,
    ):
        x = src
        if self.norm_first:
            x = x + self._sa_block(
                self.norm1(x), src_mask, src_key_padding_mask, is_causal)
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(x + self._sa_block(
                x, src_mask, src_key_padding_mask, is_causal))
            x = self.norm2(x + self._ff_block(x))
        return x

    def _sa_block(self, x, attn_mask, key_padding_mask, is_causal=False):
        x = self.self_attn(
            x,
            x,
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            is_causal=is_causal,
        )[0]
        return self.dropout1(x)

    def _ff_block(self, x):
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


class MLP(torch.nn.Module):
    def __init__(self,
                 input_dim=128,
                 feed_forward_dim=64,
                 embedding_dim=64,
                 output_dim=1,
                 p_dropout=0.0
                 ):
        super(MLP, self).__init__()
        self.fc1 = torch.nn.Linear(input_dim, feed_forward_dim)
        self.fc2 = torch.nn.Linear(feed_forward_dim, embedding_dim)
        self.fc3 = torch.nn.Linear(embedding_dim, output_dim)
        self.dropout = torch.nn.Dropout(p=p_dropout)
        self.ReLU = nn.ReLU(inplace=True)

        self.init_parameters()

    def init_parameters(self):

        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, in_):
        result = self.ReLU(self.fc1(in_))
        result = self.dropout(result)
        result = self.ReLU(self.fc2(result))
        result = self.fc3(result).squeeze(-1)
        return result


class ValueDecoder(nn.Module):  # seperate critics
    def __init__(
            self,
            embed_dim,
            input_dim,
            with_regular,
            with_bonus
    ):
        super(ValueDecoder, self).__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.with_regular = with_regular
        self.with_bonus = with_bonus

        self.project_graph = nn.Linear(self.input_dim, self.embed_dim // 2)
        self.project_node = nn.Linear(self.input_dim, self.embed_dim // 2)

        self.reward_MLP = MLP(input_dim + 1, embed_dim)
        self.regulation_MLP = MLP(input_dim + 10, embed_dim)
        self.bonus_MLP = MLP(input_dim + 1, embed_dim)

    def forward(self, h_em, cost, context2):
        # get embed feature
        mean_pooling = h_em.mean(1)     # mean Pooling
        graph_feature = self.project_graph(mean_pooling)[:, None, :]
        node_feature = self.project_node(h_em)

        # pass through value_head, get estimated value
        fusion = node_feature + graph_feature.expand_as(node_feature)

        fusion_feature_reward = torch.cat((fusion.mean(1),
                                           fusion.max(1)[0],
                                           cost[:, 1:2].to(h_em.device),
                                           ), -1)
        value_reward = self.reward_MLP(fusion_feature_reward)

        fusion_feature_reg = torch.cat((fusion_feature_reward,
                                        context2), -1)
        value_regulation = self.regulation_MLP(
            fusion_feature_reg) * self.with_regular

        fusion_feature_bonus = torch.cat((fusion.mean(1),
                                          fusion.max(1)[0],
                                          cost[:, 2:].to(h_em.device),
                                          ), -1)
        value_bonus = self.bonus_MLP(fusion_feature_bonus) * self.with_bonus

        value = torch.cat((value_reward.unsqueeze(-1),
                           value_regulation.unsqueeze(-1),
                           value_bonus.unsqueeze(-1)), -1)

        return value  # bs, 3(reward, regulation, bonus)


class Decoder(nn.Module):
    def __init__(
            self,
            n_heads,
            input_dim,
            embed_dim,
            val_dim=None,
            key_dim=None,
            v_range=6,
            k=5,
            with_RNN=True,
            with_feature1=True,
            with_feature3=True,
            decoder_context=False,
            mask_tw=False,
            mask_b=False,
            mask_l=False,
            mask_c=False,
            mask_hard_infeasible=False,
            mask_nearby_routes=False,
            nearby_route_customer_fraction=0.25,
            insertion_cost_bias=False,
            insertion_cost_bias_scale=1.0,
            greedy_sampling=False,
    ):
        super(Decoder, self).__init__()
        self.n_heads = n_heads
        self.embed_dim = embed_dim
        self.input_dim = input_dim
        self.key_dim = input_dim
        self.range = v_range
        self.with_feature1 = with_feature1
        self.with_feature3 = with_feature3
        self.decoder_context = decoder_context
        self.mask_tw = mask_tw
        self.mask_b = mask_b
        self.mask_l = mask_l
        self.mask_c = mask_c
        self.mask_hard_infeasible = mask_hard_infeasible
        self.mask_nearby_routes = mask_nearby_routes
        self.nearby_route_customer_fraction = nearby_route_customer_fraction
        self.insertion_cost_bias = insertion_cost_bias
        self.insertion_cost_bias_scale = insertion_cost_bias_scale
        self.greedy_sampling = greedy_sampling

        additional_dim = (5 + 6 * self.with_feature1) * self.decoder_context
        self.linear_K1 = nn.Linear(
            self.embed_dim + additional_dim, self.embed_dim, bias=False)
        self.linear_K2 = nn.Linear(
            self.embed_dim + additional_dim, self.embed_dim, bias=False)
        self.linear_K3 = nn.Linear(
            self.embed_dim + additional_dim, self.embed_dim, bias=False)
        self.linear_K4 = nn.Linear(
            self.embed_dim + additional_dim, self.embed_dim, bias=False)

        self.linear_Q1 = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.linear_Q2 = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.linear_Q3 = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.linear_Q4 = nn.Linear(self.embed_dim, self.embed_dim, bias=False)

        if self.with_feature3:
            self.meta_linear = nn.Sequential(
                nn.Linear(9, 36),
                nn.GELU(),
                nn.Linear(36, self.embed_dim * 2))
        else:
            self.linear_V1 = Parameter(torch.Tensor(self.embed_dim))
            self.linear_V2 = Parameter(torch.Tensor(self.embed_dim))

        self.init_query = nn.Linear(self.embed_dim, self.embed_dim)

        self.init_parameters()

    def init_parameters(self):
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, problem: VRP, h, rec, context2, visited_time,
                context: Context,
                batch: dict[str, torch.Tensor],
                last_action,
                fixed_action=None,
                require_entropy=False,
                dynamic_feature=None,
                removal_feature=None,
                ):
        bs, gs, _, ll, action, entropys, device = *h.size(), 0.0, None, [], h.device
        h_mean = h.mean(1)
        init_query = self.init_query(h_mean)
        input_q1 = init_query.clone()

        if self.with_feature3:
            decoder_condition = context2
            linear_V = self.meta_linear(decoder_condition)
            linear_V1 = linear_V[:, :self.embed_dim]
            linear_V2 = linear_V[:, self.embed_dim:]
        else:
            linear_V1 = self.linear_V1.view(1, -1).expand(bs, -1)
            linear_V2 = self.linear_V2.view(1, -1).expand(bs, -1)

        if self.decoder_context:
            if self.with_feature1:
                h_removal = torch.cat(
                    (h, dynamic_feature, removal_feature), dim=-1)
            else:
                h_removal = torch.cat((h, dynamic_feature), dim=-1)
        else:
            h_removal = h

        q1 = input_q1

        # Dual-Stream Attention
        removal_result = (linear_V1.unsqueeze(1) * torch.tanh(self.linear_K1(h_removal) +
                                                              self.linear_Q1(q1).unsqueeze(1) +
                                                              self.linear_K3(
                                                                  h_removal) * self.linear_Q3(q1).unsqueeze(1)
                                                              )).sum(-1)

        # Calc probs
        removal_logits = torch.tanh(removal_result) * self.range
        if last_action is not None:
            removal_logits.scatter_(1, last_action[:, :1], -1e30)
        removal_logits[:, :problem.dummy_size] = -1e30  # mask dummy nodes
        removal_log_probs = F.log_softmax(removal_logits, dim=-1)
        removal_probs = removal_log_probs.exp()
        # Sample action for a_i
        if fixed_action is None:
            if self.greedy_sampling:
                removal_action = removal_probs.argmax(-1, keepdim=True)
            else:
                removal_action = removal_probs.multinomial(1)
        else:
            removal_action = fixed_action[:, 0:1]
        # Record log_likelihood and Entropy
        removal_loss = removal_log_probs.gather(-1, removal_action).squeeze()
        if require_entropy:
            removal_distribution = Categorical(
                removal_probs, validate_args=False)
            entropys.append(removal_distribution.entropy())

        # Prepare next RNN input
        q2 = h.gather(1, removal_action.view(
            bs, 1, 1).expand(bs, 1, self.embed_dim))

        if self.decoder_context:
            insert_dynamic_feature, insert_feature = problem.update_dynamic_feature(
                dynamic_feature, removal_feature, removal_action, context, batch, rec)
            h_insert = torch.cat((h, insert_dynamic_feature, insert_feature), dim=-
                                 1) if self.with_feature1 else torch.cat((h, insert_dynamic_feature), dim=-1)
        else:
            h_insert = h

        insertion_result = (linear_V2.unsqueeze(1) * torch.tanh(self.linear_K2(h_insert) +
                                                                self.linear_Q2(q2) +
                                                                self.linear_K4(
                                                                    h_insert) * self.linear_Q4(q2)
                                                                )).sum(-1)

        removal_predecessor = rec.argsort(-1).gather(1, removal_action)
        base_insertion_blocked = torch.zeros_like(
            insertion_result, dtype=torch.bool)
        base_insertion_blocked.scatter_(1, removal_action, True)
        base_insertion_blocked.scatter_(1, removal_predecessor, True)

        nearby_route_blocked = None
        nearby_route_selected_customers = None
        nearby_route_selected_count = None
        nearby_route_no_op_fallback = None
        if self.mask_nearby_routes:
            if hasattr(problem, 'get_nearby_route_insertion_mask') and problem.dummy_size > 0:
                (
                    nearby_route_blocked,
                    nearby_route_selected_customers,
                    nearby_route_selected_count,
                ) = problem.get_nearby_route_insertion_mask(
                    rec,
                    removal_action,
                    context,
                    batch,
                    max_customer_fraction=self.nearby_route_customer_fraction,
                )
            else:
                nearby_route_blocked = torch.zeros_like(base_insertion_blocked)
                nearby_route_selected_customers = torch.zeros(
                    bs, device=device, dtype=insertion_result.dtype)
                nearby_route_selected_count = torch.zeros(
                    bs, device=device, dtype=insertion_result.dtype)
            base_insertion_blocked |= nearby_route_blocked

            if not self.mask_hard_infeasible:
                nearby_route_no_op_fallback = base_insertion_blocked.all(
                    -1, keepdim=True)
                no_op_fallback = torch.zeros_like(base_insertion_blocked).scatter(
                    1, removal_predecessor, nearby_route_no_op_fallback)
                base_insertion_blocked &= ~no_op_fallback

        if self.insertion_cost_bias:
            if self.decoder_context:
                additional_cost = insert_feature[:, :, 1]
            else:
                additional_cost = problem.get_insertion_additional_cost(
                    rec, removal_action, batch)
            cost_bias = problem.get_normalized_insertion_cost_bias(
                additional_cost, base_insertion_blocked)
            insertion_result = insertion_result + \
                self.insertion_cost_bias_scale * cost_bias

        # Calc probs
        insertion_logits = torch.tanh(insertion_result) * self.range
        if self.mask_hard_infeasible:
            insertion_blocked = base_insertion_blocked.clone()
            insertion_violation_weight = problem.get_insertion_violation_weight(
                rec, removal_action, batch)
            violating_hard_infeasible = (
                (insertion_violation_weight > 0)
                & (insertion_violation_weight >= problem.zeta * problem.real_size)
            )
            insertion_blocked |= violating_hard_infeasible
        else:
            insertion_logits = insertion_logits.masked_fill(
                base_insertion_blocked, -1e30)

        if self.decoder_context:
            violating_b_capacity = insert_feature[:, :, 3] < 0
            violating_b_sequence = insert_feature[:, :, 2] > 0
            violating_b = violating_b_capacity | violating_b_sequence
            violating_c = insert_feature[:, :, 0] > 0
            violating_l = insert_feature[:, :, 4] > 0
            violating_tw = insert_feature[:, :, 5] < 0
            if self.mask_tw:
                if self.mask_hard_infeasible:
                    insertion_blocked |= violating_tw
                else:
                    insertion_logits = insertion_logits.masked_fill(
                        violating_tw, -1e10)
            if self.mask_b:
                if self.mask_hard_infeasible:
                    insertion_blocked |= violating_b
                else:
                    insertion_logits = insertion_logits.masked_fill(
                        violating_b, -1e10)
            if self.mask_l:
                if self.mask_hard_infeasible:
                    insertion_blocked |= violating_l
                else:
                    insertion_logits = insertion_logits.masked_fill(
                        violating_l, -1e10)
            if self.mask_c:
                if self.mask_hard_infeasible:
                    insertion_blocked |= violating_c
                else:
                    insertion_logits = insertion_logits.masked_fill(
                        violating_c, -1e10)

        if self.mask_hard_infeasible:
            # Reinsert after the original predecessor to cancel the removal
            # when every actual move is masked.
            use_no_op_fallback = insertion_blocked.all(-1, keepdim=True)
            no_op_fallback = torch.zeros_like(insertion_blocked).scatter(
                1, removal_predecessor, use_no_op_fallback)
            insertion_blocked &= ~no_op_fallback
            insertion_logits = insertion_logits.masked_fill(
                insertion_blocked, float("-inf"))

        insertion_log_probs = F.log_softmax(insertion_logits, dim=-1)
        insertion_probs = insertion_log_probs.exp()
        # Sample action for a_i
        if fixed_action is None:
            if self.greedy_sampling:
                insertion_action = insertion_probs.argmax(-1, keepdim=True)
            else:
                insertion_action = insertion_probs.multinomial(1)
        else:
            insertion_action = fixed_action[:, 1:2]
        # Record log_likelihood and Entropy
        insertion_loss = insertion_log_probs.gather(
            -1, insertion_action).squeeze()
        if require_entropy:
            insertion_distribution = Categorical(
                insertion_probs, validate_args=False)
            entropys.append(insertion_distribution.entropy())

        final_action = torch.cat((removal_action, insertion_action), dim=1)
        final_loss = torch.stack((removal_loss, insertion_loss))
        final_entropy = torch.stack(entropys) if require_entropy else None

        if self.decoder_context or self.mask_hard_infeasible or self.mask_nearby_routes:
            mask_stats = {}
            if self.decoder_context:
                mask_stats.update({
                    'violating_b': violating_b.sum(-1),
                    'violating_c': violating_c.sum(-1),
                    'violating_l': violating_l.sum(-1),
                    'violating_tw': violating_tw.sum(-1),
                })
            if self.mask_hard_infeasible:
                mask_stats['violating_hard_infeasible'] = violating_hard_infeasible.sum(
                    -1)
                mask_stats['used_no_op_fallback'] = use_no_op_fallback.squeeze(
                    -1)
            if self.mask_nearby_routes:
                mask_stats['nearby_route_masked'] = nearby_route_blocked.sum(-1)
                mask_stats['nearby_route_selected_customers'] = nearby_route_selected_customers
                mask_stats['nearby_route_selected_count'] = nearby_route_selected_count
                if nearby_route_no_op_fallback is not None:
                    mask_stats['nearby_route_no_op_fallback'] = nearby_route_no_op_fallback.squeeze(
                        -1)
        else:
            mask_stats = None

        return final_action, final_loss, final_entropy, mask_stats


class EmbeddingNet(nn.Module):

    def __init__(
        self,
        node_dim,
        embedding_dim,
        seq_length,
    ):
        super(EmbeddingNet, self).__init__()
        self.node_dim = node_dim
        self.embedding_dim = embedding_dim
        self.embedder = nn.Linear(node_dim, embedding_dim)
        pattern = self.cyclic_position_encoding_pattern(
            seq_length, embedding_dim)
        self.register_buffer('pattern', pattern)
        self.init_parameters()

    def init_parameters(self):

        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def basesin(self, x, T, fai=0):
        return np.sin(2 * np.pi / T * np.abs(np.mod(x, 2 * T) - T) + fai)

    def basecos(self, x, T, fai=0):
        return np.cos(2 * np.pi / T * np.abs(np.mod(x, 2 * T) - T) + fai)

    def cyclic_position_encoding_pattern(self, n_position, emb_dim, mean_pooling=True):

        Td_set = np.linspace(np.power(
            n_position, 1 / (emb_dim // 2)), n_position, emb_dim // 2, dtype='int')
        x = np.zeros((n_position, emb_dim))

        for i in range(emb_dim):
            Td = Td_set[i // 3 * 3 +
                        1] if (i // 3 * 3 + 1) < (emb_dim // 2) else Td_set[-1]
            fai = 0 if i <= (emb_dim // 2) else 2 * np.pi * \
                ((-i + (emb_dim // 2)) / (emb_dim // 2))
            longer_pattern = np.arange(
                0, np.ceil((n_position) / Td) * Td, 0.01)
            if i % 2 == 1:
                x[:, i] = self.basecos(longer_pattern, Td, fai)[np.linspace(
                    0, len(longer_pattern), n_position, dtype='int', endpoint=False)]
            else:
                x[:, i] = self.basesin(longer_pattern, Td, fai)[np.linspace(
                    0, len(longer_pattern), n_position, dtype='int', endpoint=False)]

        pattern = torch.from_numpy(x).float()
        pattern_sum = torch.zeros_like(pattern)

        # averaging the adjacient embeddings if needed (optional, almost the same performance)
        arange = torch.arange(n_position)
        pooling = [0] if not mean_pooling else [-2, -1, 0, 1, 2]
        time = 0
        for i in pooling:
            time += 1
            index = (arange + i + n_position) % n_position
            pattern_sum += pattern.gather(0,
                                          index.view(-1, 1).expand_as(pattern))
        pattern = 1. / time * pattern_sum - pattern.mean(0)
        # ----

        return pattern

    def position_encoding(self, base, embedding_dim, order_vector):
        batch_size, seq_length = order_vector.size()

        # expand for every batch
        position_enc = base.expand(batch_size, -1, -1)

        # get index according to the solutions
        index = order_vector.unsqueeze(-1).expand(batch_size,
                                                  seq_length, embedding_dim)

        # return
        return torch.gather(position_enc, 1, index)

    def forward(self, x, visited_time):
        x_embedding = self.embedder(x)
        pos_enc = self.position_encoding(
            self.pattern, self.embedding_dim, visited_time)

        return x_embedding, pos_enc
