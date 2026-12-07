from flax import linen as nn

from .block import Block
from .rnn import RNN, RNNCellBase
from .ssm import SSM, SSMCellBase


def torso(cell: nn.Module) -> Block:
    """The block that runs `cell` over a sequence.

    An RNN cell, boonta's or Flax's, runs in an `RNN`, a sequential scan. An SSM
    cell runs in an `SSM`, a parallel scan. A cell that is already a `Block`,
    such as `SelfAttention`, runs as it is.
    """
    if isinstance(cell, (RNNCellBase, nn.RNNCellBase)):
        return RNN(cell=cell)
    if isinstance(cell, SSMCellBase):
        return SSM(cell=cell)
    if isinstance(cell, Block):
        return cell
    raise TypeError(f"{type(cell).__name__} is not an RNN cell, an SSM cell or a Block")
