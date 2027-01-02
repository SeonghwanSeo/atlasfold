import torch.nn as nn


def _init_weights(module: nn.Module) -> None:
    """Apply standard Transformer initialization to a module."""
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)

    elif isinstance(module, nn.Embedding):
        nn.init.trunc_normal_(module.weight, mean=0.0, std=0.02)
        if module.padding_idx is not None:
            module.weight.data[module.padding_idx].zero_()

    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def init_model_weights(model: nn.Module) -> None:
    """Initialize model parameters with standard Transformer initialization.

    Parameters
    ----------
    model : nn.Module
        Model whose parameters will be initialized in place.
    """
    model.apply(_init_weights)
