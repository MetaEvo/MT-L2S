import os
import time
import argparse
import torch


def get_options(args=None):
    parser = argparse.ArgumentParser(description="MT-L2S")

    # overall settings
    parser.add_argument('--problem', default='vrp',
                        help="The problem to solve, default 'vrp'")
    parser.add_argument('--graph_size', '--graph', type=int,
                        default=50, help="The size of the problem graph")
    # 0.7, 0.5 for VRP50, 100, respectively
    parser.add_argument('--dummy_rate', type=float, default=0.5)
    parser.add_argument('--eval_only', action='store_true',
                        help='used only if to evaluate a model')
    parser.add_argument('--init_val_met', choices=['greedy', 'random', 'external'], default='random',
                        help='method to generate initial solutions while validation')
    parser.add_argument('--init_sol_file', type=str, default=None,
                        help='Optional external solution file (.npz) for initialization when init_val_met=external')
    parser.add_argument('--init_sol_key', type=str, default='actions',
                        help='Key in external solution npz that stores route actions, default: actions')
    parser.add_argument('--no_cuda', action='store_true', help='Disable CUDA')
    parser.add_argument('--no_tb', action='store_true',
                        help='Disable Tensorboard')
    parser.add_argument('--wandb', action='store_true',
                        help='Enable Weights & Biases logging in addition to TensorBoard')
    parser.add_argument('--wandb_project', type=str, default='MT-L2S',
                        help='W&B project name')
    parser.add_argument('--wandb_entity', type=str, default=None,
                        help='W&B entity or team name')
    parser.add_argument('--wandb_group', type=str, default=None,
                        help='W&B group name')
    parser.add_argument('--wandb_name', type=str, default=None,
                        help='Override the W&B run name')
    parser.add_argument('--wandb_mode', type=str, default='online', choices=['online', 'offline', 'disabled'],
                        help='W&B run mode')
    parser.add_argument('--wandb_tags', type=str, nargs='*', default=None,
                        help='Optional W&B tags')
    parser.add_argument('--no_saving', action='store_true',
                        help='Disable saving checkpoints')
    parser.add_argument('--no_DDP', action='store_true')
    parser.add_argument('--use_assert', action='store_true',
                        help='Enable Assertion')
    parser.add_argument('--seed', type=int, default=6666,
                        help='Random seed to use')

    # NeuOpt configs
    # number of augmentation, D2A=1 or D2A=5 in Table 1
    parser.add_argument('--val_m', type=int, default=1)
    # T_D2A in the paper, 0 means disable
    parser.add_argument('--stall_limit', '--stall', type=int, default=10)
    parser.add_argument('--best_reset_limit', type=int, default=0,
                        help='During inference, reset the current solution to the best solution after this many consecutive non-improving steps; 0 disables')
    # the maximum basis move number K
    parser.add_argument('--k', type=int, default=2)
    parser.add_argument('--pos_embedder', default='DACT', choices=['DACT'],
                        help='Use DACT cyclic position encoding (default)')
    parser.add_argument('--regular_weight', type=float, default=0.05,
                        help='Weight for the regular reward shaping term')
    parser.add_argument('--bonus_weight', type=float, default=0.05,
                        help='Weight for the bonus reward shaping term')
    parser.add_argument('--wo_RNN', action='store_true')  # to remove RNN
    # to remove VI featrues
    parser.add_argument('--wo_feature1', action='store_true')
    # to remove ES featrues
    parser.add_argument('--wo_feature3', action='store_true')

    # resume and load models
    parser.add_argument('--load_path', default=None,
                        help='Path to load model parameters and optimizer state from')
    parser.add_argument('--resume', default=None,
                        help='Resume from previous checkpoint file')
    parser.add_argument('--allow_partial_actor_load', action='store_true',
                        default=False,
                        help='Load shape-compatible actor/critic weights from load_path/resume without restoring optimizer state')
    parser.add_argument('--epoch_start', type=int, default=0,
                        help='Start at epoch # (relevant for learning rate decay)')

    # training AND validation
    parser.add_argument('--K_epochs', type=int, default=3)
    parser.add_argument('--eps_clip', type=float, default=0.1)
    parser.add_argument('--T_train', type=int, default=250)
    parser.add_argument('--n_step', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=512,
                        help='Number of instances per batch during training')
    parser.add_argument('--epoch_end', type=int,
                        default=250, help='End at epoch #')
    parser.add_argument('--epoch_size', type=int, default=10240,
                        help='Number of instances per epoch during training')
    parser.add_argument('--val_size', type=int, default=2048,
                        help='Number of instances used for reporting validation performance')
    parser.add_argument('--val_batch_size', type=int, default=2048,
                        help='Number of instances per batch used for reporting validation performance')
    parser.add_argument('--val_dataset', type=str, nargs='+', default=None,
                        help='Dataset file(s) to use for validation. Can be multiple files separated by spaces or a single comma-separated string.')
    parser.add_argument('--lr_model', type=float, default=8e-5,
                        help="Set the learning rate for the actor network")
    parser.add_argument('--lr_critic', type=float, default=2e-5,
                        help="Set the learning rate for the critic network")
    parser.add_argument('--optimizer', type=str, default='adamw', choices=['adam', 'adamw'],
                        help='Optimizer to use, default adamw')
    parser.add_argument('--lr_decay', type=float, default=0.985,
                        help='Learning rate decay per epoch')
    parser.add_argument('--warm_up', type=float,
                        default=2)  # the rho in the paper
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                        help='Maximum L2 norm for gradient clipping, default 1.0 (0 to disable clipping)')

    # network
    parser.add_argument('--v_range', type=float, default=6.)
    parser.add_argument('--critic_head_num', type=int, default=4)
    parser.add_argument('--actor_head_num', type=int, default=4)
    parser.add_argument('--embedding_dim', type=int,
                        default=128, help='Dimension of input embedding')
    parser.add_argument('--hidden_dim', type=int, default=512,
                        help='Dimension of hidden layers in Enc/Dec')
    parser.add_argument('--n_encode_layers', type=int, default=3,
                        help='Number of layers in the encoder/critic network')
    parser.add_argument('--normalization', default='layer',
                        help="Normalization type, 'batch' (default) or 'instance'")
    parser.add_argument('--gamma', type=float, default=0.999,
                        help='decrease future reward')
    parser.add_argument('--T_max', type=int, default=1000,
                        help='number of steps to swap')

    # logs to tensorboard and screen
    parser.add_argument('--no_progress_bar',
                        action='store_true', help='Disable progress bar')
    parser.add_argument('--log_dir', default='logs',
                        help='Directory to write TensorBoard information to')
    parser.add_argument('--log_step', type=int, default=5,
                        help='Log info every log_step steps')
    parser.add_argument('--no_detailed_log', action='store_true',
                        help='Disable detailed logging to save memory')

    # torch.compile settings
    parser.add_argument('--compile_model', action='store_true',
                        help='Enable torch.compile for model acceleration')
    parser.add_argument('--compile_mode', type=str, default='default', choices=[
                        'default', 'reduce-overhead', 'max-autotune', 'max-autotune-no-cudagraphs'], help='Compilation mode for torch.compile')

    # outputs
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--output_dir', default='outputs',
                        help='Directory to write output models to')
    parser.add_argument('--run_name', default='run_name',
                        help='Name to identify the run')
    parser.add_argument('--checkpoint_epochs', type=int, default=1,
                        help='Save checkpoint every n epochs (default 1), 0 to save no checkpoints')

    # VRP with other constraints
    parser.add_argument('--method', type=str, default='remove_reinsert', choices=[
                        'k_opt', 'remove_reinsert'], help='Method to solve VRP with other constraints')
    parser.add_argument('--decoder_context',
                        action='store_true', default=False)
    parser.add_argument('--mask_tw', action='store_true',
                        default=False, help='Mask time window constraints')
    parser.add_argument('--mask_b', action='store_true',
                        default=False, help='Mask backhaul constraints')
    parser.add_argument('--mask_l', action='store_true',
                        default=False, help='Mask distance limit constraints')
    parser.add_argument('--mask_c', action='store_true',
                        default=False, help='Mask capacity constraints')
    parser.add_argument('--mask_hard_infeasible', action='store_true',
                        default=False,
                        help='Restrict insertion candidates to the union of feasible and zeta-soft-infeasible regions')
    parser.add_argument('--mask_nearby_routes', action='store_true',
                        default=False,
                        help='Restrict insertion candidates to routes nearest to the removed node')
    parser.add_argument('--nearby_route_customer_fraction', type=float, default=0.25,
                        help='Maximum fraction of customers covered by nearby-route insertion candidates')
    parser.add_argument('--insertion_cost_bias', action='store_true',
                        default=False,
                        help='Add a per-instance normalized insertion distance bias before insertion logits')
    parser.add_argument('--insertion_cost_bias_scale', type=float, default=1.0,
                        help='Scale for the normalized insertion distance bias')
    parser.add_argument('--greedy_sampling', action='store_true',
                        default=False,
                        help='Use argmax actions instead of multinomial sampling in the decoder')
    parser.add_argument('--attention_logit_scale', type=float, default=1.0,
                        help='Scale encoder self-attention logits before softmax')
    parser.add_argument('--zeta', type=float, default=0.01,
                        help='Zeta parameter for soft feasibility check')
    parser.add_argument('--soft_infeasible_threshold_union', action='store_true',
                        default=False,
                        help='Classify soft-infeasible solutions by the union of positive per-constraint violations below their EPSILON thresholds')
    parser.add_argument('--epsilon_weight', type=float, default=1.0,
                        help='Scale EPSILON/EPSILON_L/EPSILON_TW and interpolate EPSILON_B between 1 and its configured value (range: 0 to 1)')
    parser.add_argument('--c_epsilon_weight', type=float, default=1.0,
                        help='Weight for capacity epsilon')
    parser.add_argument('--b_epsilon_weight', type=float, default=1.0,
                        help='Weight for backhaul epsilon')
    parser.add_argument('--l_epsilon_weight', type=float, default=1.0,
                        help='Weight for distance limit epsilon')
    parser.add_argument('--tw_epsilon_weight', type=float, default=1.0,
                        help='Weight for time window epsilon')

    opts = parser.parse_args(args)
    if opts.problem == 'tsp':
        opts.regular_weight = 0.0
        opts.bonus_weight = 0.0

    # figure out whether to use distributed training
    opts.world_size = torch.cuda.device_count()
    opts.distributed = (torch.cuda.device_count() > 1) and (not opts.no_DDP)
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '4869'
    opts.use_cuda = torch.cuda.is_available() and not opts.no_cuda
    opts.run_name = "{}_{}".format(opts.run_name, time.strftime("%Y%m%dT%H%M%S")) \
        if not opts.resume else opts.resume.split('/')[-2]
    opts.save_dir = os.path.join(
        opts.output_dir,
        "{}_{}".format(opts.problem, opts.graph_size),
        opts.run_name
    ) if not opts.no_saving else None
    return opts
