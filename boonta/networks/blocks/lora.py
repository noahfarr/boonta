import flax.linen as nn
import jax

from boonta.utils.typing import Array, Carry, Key, PyTree

from ..layers import LoRA as LoRAParams
from ..pretrained import init_fn
from ..quantization import QuantizedArray
from .block import Block


class LoRA(Block):
    block: Block
    params: PyTree
    rank: int = 4
    alpha: float = 1.0

    @nn.compact
    def __call__(
        self, carry: Carry, x: Array, done: Array, **kwargs
    ) -> tuple[Carry, Array]:
        def init_base():
            boxes = jax.eval_shape(
                self.block.init, jax.random.key(0), carry, x, done, **kwargs
            )

            def label(box, leaf):
                if not isinstance(box, nn.Partitioned):
                    return leaf
                if isinstance(leaf, QuantizedArray):
                    names = tuple(
                        None if size == 1 else name
                        for name, size in zip(box.names, leaf.scale.shape)
                    )
                    return leaf.replace(
                        values=box.replace_boxed(leaf.values),
                        scale=nn.Partitioned(leaf.scale, names),
                    )
                return box.replace_boxed(leaf)

            return jax.tree.map(
                label,
                boxes["params"],
                init_fn(self.params)(),
                is_leaf=lambda node: isinstance(node, nn.Partitioned),
            )

        base = self.variable("frozen_params", "base", init_base).value
        params = LoRAParams(rank=self.rank, alpha=self.alpha)(base)
        return self.block.apply({"params": params}, carry, x, done, **kwargs)

    @nn.nowrap
    def initialize_carry(self, key: Key, input_shape: tuple[int, ...]) -> Carry:
        return self.block.initialize_carry(key, input_shape)
