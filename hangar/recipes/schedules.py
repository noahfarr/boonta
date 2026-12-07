import optax


def learning_rate(cfg, batch_size: int, passes: int = 1, rate: float | None = None):
    """The learning rate of `cfg.optimizer` over a run of `cfg.num_steps` steps.

    A batch of `batch_size` steps takes `passes` gradient steps, such as PPO's
    `update_epochs * num_minibatches`. `rate` replaces `cfg.optimizer.lr`.
    """
    optimizer = cfg.optimizer
    rate = optimizer.lr if rate is None else rate
    updates = int(cfg.num_steps) // batch_size * passes
    if optimizer.warmup_updates:
        return optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=rate,
            warmup_steps=optimizer.warmup_updates,
            decay_steps=updates,
            end_value=optimizer.final_lr,
        )
    if not optimizer.anneal:
        return rate
    if optimizer.anneal == "linear":
        return optax.linear_schedule(rate, 0.0, updates)
    return optax.cosine_decay_schedule(rate, updates, alpha=optimizer.alpha)
