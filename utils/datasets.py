"""Separate fresh VRP training data from reproducible held-out validation data."""


def make_training_dataset(problem, opts):
    kwargs = dict(size=opts.graph_size, num_samples=opts.epoch_size,
                  DUMMY_RATE=opts.dummy_rate, problem=opts.problem)
    if opts.problem != 'tsp':
        # Consume the seeded training RNG; do not restart it at dataset seed 1234.
        kwargs['use_fixed_seed'] = False
    return problem.make_dataset(**kwargs)


def make_validation_dataset(problem, opts, filename):
    kwargs = dict(size=opts.graph_size, num_samples=opts.val_size,
                  filename=filename, DUMMY_RATE=opts.dummy_rate,
                  problem=opts.problem,
                  external_sol_file=getattr(opts, 'init_sol_file', None),
                  external_sol_key=getattr(opts, 'init_sol_key', 'actions'))
    if opts.problem != 'tsp' and filename is None:
        # A separate fixed stream keeps validation reproducible and independent
        # of both the training examples and the policy sampling RNG.
        kwargs.update(use_fixed_seed=True, seed=int(opts.seed) + 1_000_000)
    return problem.make_dataset(**kwargs)
