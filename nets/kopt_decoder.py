import torch 
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical
import math

class Kopt_Decoder(nn.Module):
    def __init__(
            self,
            n_heads,
            input_dim,
            embed_dim=None,
            val_dim=None,
            key_dim=None,
            v_range = 6,
            k = 5,
            with_RNN = True,
            with_feature3 = True,
            greedy_sampling = False,
    ):
        super(Kopt_Decoder, self).__init__()
        self.n_heads = n_heads
        self.embed_dim = embed_dim
        self.input_dim = input_dim
        self.key_dim = input_dim
        self.range = v_range
        self.with_RNN = with_RNN
        self.with_feature3 = with_feature3
        self.greedy_sampling = greedy_sampling
        
        self.linear_K1 = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.linear_K2 = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.linear_K3 = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.linear_K4 = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        
        self.linear_Q1 = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.linear_Q2 = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.linear_Q3 = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.linear_Q4 = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        
        if self.with_feature3:
            self.meta_linear = nn.Sequential(
                            nn.Linear(9, 8),
                            nn.ReLU(inplace=True),
                            nn.Linear(8, self.embed_dim * 2))                
        else:
            self.linear_V1 = nn.Parameter(torch.Tensor(self.embed_dim))
            self.linear_V2 = nn.Parameter(torch.Tensor(self.embed_dim))
        
        if self.with_RNN:
            self.init_hidden_W = nn.Linear(self.embed_dim, self.embed_dim)
            self.init_query_learnable = nn.Parameter(torch.Tensor(self.embed_dim))
            self.rnn1 = nn.GRUCell(self.embed_dim, self.embed_dim)
            self.rnn2 = nn.GRUCell(self.embed_dim, self.embed_dim)
        else:
            self.init_query_learnable = nn.Parameter(torch.Tensor(self.embed_dim))
        
        self.init_parameters()

    def init_parameters(self):

        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)
            
    def forward(self, problem, h, rec, context2, visited_time, last_action, fixed_action = None, require_entropy = False):    
        
        bs, gs, _, ll, action, entropys = *h.size(), None, None, []
        action_index = torch.zeros(bs, problem.k_max, dtype=torch.long).to(rec.device)
        k_action_left = torch.zeros(bs, problem.k_max + 1, dtype=torch.long).to(rec.device)
        k_action_right = torch.zeros(bs, problem.k_max, dtype=torch.long).to(rec.device)
        next_of_last_action = torch.zeros_like(rec[:,:1], dtype=torch.long).to(rec.device) - 1
        mask = torch.zeros_like(rec, dtype=torch.bool).to(rec.device)
        stopped = torch.ones(bs, dtype=torch.bool).to(rec.device)
        h_mean = h.mean(1)
        init_query = self.init_query_learnable.repeat(bs,1)
        input_q1 = input_q2 = init_query.clone()
        
        if self.with_RNN:
            init_hidden = self.init_hidden_W(h_mean)
            q1 = q2 = init_hidden.clone()
            
        if self.with_feature3:
            decoder_condition = context2
            linear_V = self.meta_linear(decoder_condition)
            linear_V1 = linear_V[:,:self.embed_dim]
            linear_V2 = linear_V[:,self.embed_dim:]
        else:
            linear_V1 = self.linear_V1.view(1, -1).expand(bs, -1)
            linear_V2 = self.linear_V2.view(1, -1).expand(bs, -1)
        
        for i in range(problem.k_max):
                    
            # GRUs
            if self.with_RNN:
                q1 = self.rnn1(input_q1, q1)
                q2 = self.rnn2(input_q2, q2)
            else:
                q1 = input_q1
                q2 = input_q2

            # Dual-Stream Attention
            result = (linear_V1.unsqueeze(1) * torch.tanh(self.linear_K1(h) + 
                                                self.linear_Q1(q1).unsqueeze(1) +
                                                self.linear_K3(h) * self.linear_Q3(q1).unsqueeze(1)
                                                )).sum(-1)      # \mu stream       
            result+= (linear_V2.unsqueeze(1) * torch.tanh(self.linear_K2(h) + 
                                                self.linear_Q2(q2).unsqueeze(1) + 
                                                self.linear_K4(h) * self.linear_Q4(q2).unsqueeze(1)
                                                )).sum(-1)      # \lambda stream 
            
            # Calc probs
            logits = torch.tanh(result) * self.range
            # assert (~mask).any(-1).all(), (i, (~mask).any(-1))
            logits[mask.clone()] = -1e30
            if i == 0 and isinstance(last_action, torch.Tensor):
                logits.scatter_(1, last_action[:,:1], -1e30)
            probs = F.softmax(logits, dim = -1)
            
            # Sample action for a_i
            if fixed_action is None:
                if self.greedy_sampling:
                    action = probs.argmax(-1, keepdim=True)
                else:
                    action = probs.multinomial(1)
                value_max, action_max = probs.max(-1,True) ### fix bug of pytorch
                action = torch.where(1-value_max.view(-1,1)<1e-5, action_max.view(-1,1), action) ### fix bug of pytorch
            else:
                action = fixed_action[:,i:i+1]
                
            if i > 0:
                action = torch.where(stopped.unsqueeze(-1), action_index[:,:1], action)
                
            # Record log_likelihood and Entropy

            loss_now = F.log_softmax(logits, dim = -1).gather(-1, action).squeeze(-1)
            if i > 0:
                # After an E-move, the remaining actions are deterministic
                # padding. Their policy probability is one, even when the
                # forced first node is masked in this unused distribution.
                loss_now = torch.where(stopped, torch.zeros_like(loss_now), loss_now)
                ll = torch.cat((ll, loss_now.unsqueeze(0)), dim = 0)
            else:
                ll = loss_now.unsqueeze(0)
            if require_entropy:
                dist = Categorical(probs, validate_args=False)
                entropys.append(dist.entropy())                  
            
            # Store and Process actions
            next_of_new_action = rec.gather(1, action)
            action_index[:,i] = action.squeeze().clone()
            k_action_left[stopped,i] = action[stopped].squeeze().clone()
            k_action_right[~stopped, i-1] = action[~stopped].squeeze().clone()
            k_action_left[:,i+1] = next_of_new_action.squeeze().clone()
            
            # Prepare next RNN input
            input_q1 = h.gather(1, action.view(bs,1,1).expand(bs,1,self.embed_dim)).squeeze(1)
            input_q2 = torch.where(stopped.view(bs,1).expand(bs,self.embed_dim), input_q1.clone(),
                        h.gather(1, (next_of_last_action % gs).view(bs,1,1).expand(bs,1,self.embed_dim)).squeeze(1))
            
            # Process if k-opt close
            # assert (input_q1[stopped] == input_q2[stopped]).all()
            if i > 0:
                stopped = stopped | (action == next_of_last_action).squeeze(-1)
            else:
                stopped = (action == next_of_last_action).squeeze(-1)
            # assert (input_q1[stopped] == input_q2[stopped]).all()          
            
            k_action_left[stopped, i] = k_action_left[stopped, i-1]
            k_action_right[stopped, i] = k_action_right[stopped, i-1]
            
            # Calc next basic masks
            if i == 0: 
                visited_time_tag = (visited_time - visited_time.gather(1, action)) % gs
            mask &= False
            mask[(visited_time_tag <= visited_time_tag.gather(1, action))] = True
            if i == 0:
                mask[visited_time_tag > (gs - 2) ] = True
            mask[stopped, action[stopped].squeeze()] = False # allow next k-opt starts immediately
            # if True:#i == problem.k_max - 2: # allow special case: close k-opt at the first selected node
            index_allow_first_node = (~stopped) & (next_of_new_action.squeeze() == action_index[:,0])
            mask[index_allow_first_node, action_index[index_allow_first_node,0]] = False
            
            # Move to next 
            next_of_last_action = next_of_new_action
            next_of_last_action[stopped] = -1
            
        # Form final action
        k_action_right[~stopped,-1] = k_action_left[~stopped,-1].clone()
        k_action_left = k_action_left[:, :problem.k_max]
        action_all = torch.cat((action_index, k_action_left, k_action_right), -1)
        
        return action_all, ll, torch.stack(entropys).mean(0) if require_entropy else None
