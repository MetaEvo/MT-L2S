import torch
from torch import nn
import torch.nn.functional as F
from nets.graph_layers import (
    Decoder,
    EmbeddingNet,
    MultiHeadPosCompat,
    ScaledTransformerEncoderLayer,
)
from nets.kopt_decoder import Kopt_Decoder
from problems.problem_vrp import VRP


class Actor(nn.Module):

    def __init__(self,
                 problem,
                 embedding_dim,
                 hidden_dim,
                 n_heads_actor,
                 n_layers,
                 normalization,
                 v_range,
                 seq_length,
                 k,
                 with_RNN,
                 with_feature1,
                 with_feature3,
                 pos_embedder='DACT',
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
                 attention_logit_scale=1.0,
                 ):
        super(Actor, self).__init__()

        problem_name = problem.name
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.n_heads_actor = n_heads_actor
        self.n_layers = n_layers
        self.normalization = normalization
        self.range = v_range
        self.seq_length = seq_length
        self.k = k
        self.with_RNN = with_RNN
        self.with_feature1 = with_feature1
        self.with_feature3 = with_feature3
        if pos_embedder != 'DACT':
            raise ValueError(f"Expected pos_embedder='DACT', got {pos_embedder!r}")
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
        self.attention_logit_scale = float(attention_logit_scale)

        if 'vrp' in problem_name or problem_name == 'mvmoe' or 'tsp' in problem_name:
            self.static_dim = 8
            self.dynamic_dim = 5
            self.removal_dim = 6 if self.with_feature1 else 0
            self.node_dim = self.static_dim + self.dynamic_dim + self.removal_dim
        else:
            raise NotImplementedError()

        self.embedder = EmbeddingNet(
            self.node_dim,
            self.embedding_dim,
            self.seq_length)

        if abs(self.attention_logit_scale - 1.0) > 1e-12:
            self.encoder = nn.ModuleList([ScaledTransformerEncoderLayer(
                d_model=self.embedding_dim,
                nhead=self.n_heads_actor,
                dropout=0.0,
                dim_feedforward=self.hidden_dim,
                activation=lambda x: F.gelu(x),
                batch_first=True,
                attention_logit_scale=self.attention_logit_scale,
            ) for _ in range(self.n_layers)])
        else:
            self.encoder = nn.ModuleList([nn.TransformerEncoderLayer(
                d_model=self.embedding_dim,
                nhead=self.n_heads_actor,
                dropout=0.0,
                dim_feedforward=self.hidden_dim,
                activation=lambda x: F.gelu(x),
                batch_first=True,
            ) for _ in range(self.n_layers)])

        self.pos_encoder = MultiHeadPosCompat(
            n_heads=self.n_heads_actor,
            layer_num=self.n_layers,
            input_dim=self.embedding_dim,
            embed_dim=self.embedding_dim,
        )

        if problem.method == 'remove_reinsert':
            self.decoder = Decoder(self.n_heads_actor,
                                   input_dim=self.embedding_dim,
                                   embed_dim=self.embedding_dim,
                                   v_range=self.range,
                                   k=self.k,
                                   with_RNN=self.with_RNN,
                                   with_feature1=self.with_feature1,
                                   with_feature3=self.with_feature3,
                                   decoder_context=self.decoder_context,
                                   mask_tw=self.mask_tw,
                                   mask_b=self.mask_b,
                                   mask_l=self.mask_l,
                                   mask_c=self.mask_c,
                                   mask_hard_infeasible=self.mask_hard_infeasible,
                                   mask_nearby_routes=self.mask_nearby_routes,
                                   nearby_route_customer_fraction=self.nearby_route_customer_fraction,
                                   insertion_cost_bias=self.insertion_cost_bias,
                                   insertion_cost_bias_scale=self.insertion_cost_bias_scale,
                                   greedy_sampling=self.greedy_sampling,
                                   )
        elif problem.method == "k_opt":
            self.decoder = Kopt_Decoder(
                n_heads=self.n_heads_actor,
                input_dim=self.embedding_dim,
                embed_dim=self.embedding_dim,
                v_range=self.range,
                k=self.k,
                with_RNN=self.with_RNN,
                with_feature3=self.with_feature3,
                greedy_sampling=self.greedy_sampling,
            )
        print('# params in Actor', self.get_parameter_number())

    def get_parameter_number(self):
        total_num = sum(p.numel() for p in self.parameters())
        trainable_num = sum(p.numel()
                            for p in self.parameters() if p.requires_grad)
        return {'Total': total_num, 'Trainable': trainable_num}

    def forward(self, problem: VRP, batch, x_in, solution, context, context2, last_action, fixed_action=None, require_entropy=False, to_critic=False, only_critic=False):
        if 'vrp' in problem.name or problem.name == 'mvmoe' or 'tsp' in problem.name:
            visited_time, dynamic_feature, removal_feature = problem.get_dynamic_feature(
                solution, batch, context)
            if self.with_feature1:
                x_in = torch.cat((x_in, dynamic_feature, removal_feature), -1)
            else:
                x_in = torch.cat((x_in, dynamic_feature), -1)
        else:
            raise NotImplementedError()

        h, h_pos = self.embedder(x_in, visited_time)
        aux_scores = self.pos_encoder(h_pos)

        for i, layer in enumerate(self.encoder):
            h = layer(h, src_mask=aux_scores[i])
        if only_critic:
            return h.clone()  # Clone tensor to prevent CUDA Graphs overwriting

        if problem.method == 'remove_reinsert':
            action, log_ll, entropy, mask_stats = self.decoder(problem,
                                                               h,
                                                               solution,
                                                               context2,
                                                               visited_time,
                                                               context,
                                                               batch,
                                                               last_action,
                                                               fixed_action=fixed_action,
                                                               require_entropy=require_entropy,
                                                               dynamic_feature=dynamic_feature,
                                                               removal_feature=removal_feature)
        elif problem.method == "k_opt":
            action, log_ll, entropy = self.decoder(problem,
                                                   h,
                                                   solution,
                                                   context2,
                                                   visited_time,
                                                   last_action,
                                                   fixed_action=fixed_action,
                                                   require_entropy=require_entropy)
            mask_stats = None

        if require_entropy:
            return action, log_ll, (h) if to_critic else None, entropy, mask_stats
        else:
            return action, log_ll, (h) if to_critic else None, mask_stats
