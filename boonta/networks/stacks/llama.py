import copy
import math
from itertools import chain

import flax.linen as nn
import jax.numpy as jnp

from boonta.utils.typing import Dtype

from ..blocks import GLU, Block, Delay, Residual, Select, Stack, Stateless


def llama(
    block: Block,
    num_layers: int,
    features: int,
    expansion_factor: float = 8 / 3,
    hidden_dim: int | None = None,
    dtype: Dtype | None = None,
    param_dtype: Dtype = jnp.float32,
) -> Stack:
    hidden_dim = hidden_dim or math.ceil(features * expansion_factor / 32) * 32

    def layer(block: Block, index: int) -> tuple[Residual, Residual]:
        pre = (Stateless(nn.RMSNorm(dtype=dtype, param_dtype=param_dtype)),)
        if index > 0:
            pre = (*pre, Delay(features))
        return (
            Residual(Stack((*pre, block))),
            Residual(
                Stack(
                    (
                        Stateless(nn.RMSNorm(dtype=dtype, param_dtype=param_dtype)),
                        GLU(
                            features,
                            hidden_dim=hidden_dim,
                            dtype=dtype,
                            param_dtype=param_dtype,
                        ),
                    )
                )
            ),
        )

    layers = chain.from_iterable(
        layer(copy.deepcopy(block), index) for index in range(num_layers)
    )
    return Stack(
        (
            *layers,
            Stateless(nn.RMSNorm(dtype=dtype, param_dtype=param_dtype)),
            Select(),
        )
    )
