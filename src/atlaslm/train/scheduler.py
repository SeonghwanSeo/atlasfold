import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def get_scheduler(
    optimizer: Optimizer,
    total_steps: int = 1_500_000,
    warmup_steps: int = 5_000,
    decay_steps: int = 0,
    min_lr_ratio: float = 0.1,
    decay_type: str = "linear",
) -> LambdaLR:
    """Build a warmup-stable-decay learning rate scheduler.

    Parameters
    ----------
    optimizer : Optimizer
        Optimizer whose learning rate will be scheduled.
    total_steps : int, optional
        Total number of optimizer steps.
    warmup_steps : int, optional
        Number of linear warmup steps. Set to 0 to disable warmup.
    decay_steps : int, optional
        Number of decay steps at the end of training. Set to 0 to stay constant.
    min_lr_ratio : float, optional
        Final learning rate as a fraction of the peak learning rate.
    decay_type : str, optional
        Decay schedule shape: cosine, linear, or 1-sqrt.

    Returns
    -------
    LambdaLR
        Configured learning rate scheduler.
    """
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be between 0 and 1.")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative.")
    if decay_steps < 0:
        raise ValueError("decay_steps must be non-negative.")
    if decay_steps > total_steps - warmup_steps:
        raise ValueError("decay_steps must be at most total_steps - warmup_steps.")
    if decay_type not in ("cosine", "linear", "1-sqrt"):
        raise ValueError("decay_type must be 'cosine', 'linear', or '1-sqrt'.")

    def lr_lambda(current_step: int) -> float:
        # 1. Warmup phase
        if current_step < warmup_steps:
            return current_step / warmup_steps

        # 2. Stable phase
        if decay_steps == 0 or current_step < total_steps - decay_steps:
            return 1.0

        # 3. Decay phase
        progress = (current_step - (total_steps - decay_steps)) / decay_steps
        progress = min(max(progress, 0.0), 1.0)
        if decay_type == "linear":
            decay = 1.0 - progress
        elif decay_type == "cosine":
            decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            decay = 1.0 - math.sqrt(progress)
        lr_ratio = min_lr_ratio + (1.0 - min_lr_ratio) * decay
        return max(lr_ratio, min_lr_ratio)

    return LambdaLR(optimizer, lr_lambda)
