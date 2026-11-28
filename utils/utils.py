import torch
import math
import numpy as np
import random
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils.clip_grad import clip_grad_norm

def get_rotate_mat(theta_f: float) -> torch.Tensor:
    theta = torch.tensor(theta_f)
    return torch.tensor(
        [[torch.cos(theta), -torch.sin(theta)], [torch.sin(theta), torch.cos(theta)]]
    )

def rotate_tensor(x: torch.Tensor, d: float) -> torch.Tensor:
    rot_mat = get_rotate_mat(d / 360 * 2 * np.pi).to(x.device)
    return torch.matmul(x - 0.5, rot_mat) + 0.5

def augmentation(coordinates, val_m):
    assert coordinates.size(1) == val_m
    augments = ['Rotate', 'Flip_x-y', 'Flip_x_cor', 'Flip_y_cor']
    for i in range(val_m):
        random.shuffle(augments)
        id_ = torch.rand(4)
        for aug in augments:
            if aug == 'Rotate':
                coordinates[:,i] = rotate_tensor(coordinates[:,i], int(id_[0] * 4 + 1) * 90)
            elif aug == 'Flip_x-y':
                if int(id_[1] * 2 + 1) == 1:
                     data = coordinates[:,i].clone()
                     coordinates[:,i,:,0] = data[:,:,1]
                     coordinates[:,i,:,1] = data[:,:,0]
            elif aug == 'Flip_x_cor':
                if int(id_[2] * 2 + 1) == 1:
                     coordinates[:,i,:,0] = 1 - coordinates[:,i,:,0]
            elif aug == 'Flip_y_cor':
                if int(id_[3] * 2 + 1) == 1:
                     coordinates[:,i,:,1] = 1 - coordinates[:,i,:,1]
    return coordinates
    
def torch_load_cpu(load_path):
    return torch.load(load_path, map_location=lambda storage, loc: storage)  # Load on CPU

def get_inner_model(model):
    # 处理DDP包装的模型
    if isinstance(model, DDP):
        return get_inner_model(model.module)  # 递归获取内层模型
    # 处理torch.compile编译的模型
    if hasattr(model, '_orig_mod'):  # CompiledNN对象有_orig_mod属性
        return get_inner_model(model._orig_mod)  # 递归获取内层模型
    # 原始模型
    return model

def move_to(var, device):
    if isinstance(var, dict):
        return {k: move_to(v, device) for k, v in var.items()}
    return var.to(device)

def clip_grad_norms(param_groups, max_norm=math.inf):
    """
    Clips the norms for all param groups to max_norm and returns gradient norms before clipping
    :param optimizer:
    :param max_norm:
    :param gradient_norms_log:
    :return: grad_norms, clipped_grad_norms: list with (clipped) gradient norms per group
    """
    grad_norms = [
        clip_grad_norm(
            group['params'],
            max_norm if max_norm > 0 else math.inf,  # Inf so no clipping but still call to calc
            norm_type=2
        )
        for idx, group in enumerate(param_groups)
    ]
    grad_norms_clipped = [min(g_norm, max_norm) for g_norm in grad_norms] if max_norm > 0 else grad_norms
    return grad_norms, grad_norms_clipped


