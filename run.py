import os
import json
import torch
import pprint
import numpy as np
import random
import warnings
from options import get_options

from problems.problem_vrp import VRP
from problems.problem_tsp import TSP
from agent.ppo import PPO
from torch.backends import cudnn
from utils.experiment_logger import create_experiment_logger


def run(opts):

    # Pretty print the run args
    pprint.pprint(vars(opts))

    # Set the random seed
    torch.manual_seed(opts.seed)
    np.random.seed(opts.seed)
    random.seed(opts.seed)

    # Optionally configure tensorboard
    tb_logger = None
    log_dir = os.path.join(opts.log_dir, "{}_{}".format(
        opts.problem, opts.graph_size), opts.run_name)
    if not opts.distributed:
        tb_logger = create_experiment_logger(opts, log_dir)
        if tb_logger is not None:
            opts_dict = vars(opts).copy()
            if isinstance(opts_dict.get('val_dataset'), list):
                opts_dict['val_dataset'] = ','.join(opts_dict['val_dataset'])
            tb_logger.add_hparams(opts_dict, {})
    if not opts.no_saving and not os.path.exists(opts.save_dir):
        os.makedirs(opts.save_dir)

    # Save arguments so exact configuration can always be found
    if not opts.no_saving:
        with open(os.path.join(opts.save_dir, "args.json"), 'w') as f:
            json.dump(vars(opts), f, indent=True)

    # Set the device
    opts.device = torch.device("cuda" if opts.use_cuda else "cpu")

    # Figure out what's the problem
    problem_cls = TSP if opts.problem == 'tsp' else VRP
    problem = problem_cls(p_size=opts.graph_size,
                          init_val_met=opts.init_val_met,
                          with_assert=opts.use_assert,
                          DUMMY_RATE=opts.dummy_rate,
                          k=opts.k,
                          with_bonus=opts.bonus_weight,
                          with_regular=opts.regular_weight,
                          problem=opts.problem,
                          method=opts.method,
                          zeta=opts.zeta,
                          c_epsilon_weight=opts.c_epsilon_weight,
                          b_epsilon_weight=opts.b_epsilon_weight,
                          l_epsilon_weight=opts.l_epsilon_weight,
                          tw_epsilon_weight=opts.tw_epsilon_weight,
                          soft_infeasible_threshold_union=opts.soft_infeasible_threshold_union,
                          epsilon_weight=opts.epsilon_weight)

    # Figure out the RL algorithm
    agent = PPO(problem, opts)

    # Load data from load_path
    assert opts.load_path is None or opts.resume is None, "Only one of load path and resume can be given"
    load_path = opts.load_path if opts.load_path is not None else opts.resume
    if load_path is not None:
        agent.load(load_path)

    # Do validation only
    try:
        if opts.eval_only:
            if opts.val_dataset is not None:
                for val_dataset in opts.val_dataset:
                    print(f"\n=== Evaluating on dataset: {val_dataset} ===")
                    agent.start_inference(problem, val_dataset.strip(), tb_logger)
            else:
                agent.start_inference(problem, opts.val_dataset, tb_logger)

        else:
            if opts.resume:
                epoch_resume = os.path.splitext(
                    os.path.split(opts.resume)[-1])[0].split("-")[1]
                epoch_resume = -1 if epoch_resume == "init" else int(epoch_resume)
                print("Resuming after {}".format(epoch_resume))
                agent.opts.epoch_start = epoch_resume + 1

            agent.start_training(problem, opts.val_dataset, tb_logger)
    finally:
        if tb_logger is not None:
            tb_logger.close()


if __name__ == "__main__":
    torch.multiprocessing.set_start_method('spawn')

    warnings.filterwarnings("ignore")
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
    cudnn.deterministic = True
    cudnn.benchmark = True  # type:ignore

    run(get_options())
