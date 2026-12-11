import functools
import torch
from torch.utils.checkpoint import checkpoint


def checkpoint_blocks(blocks):
    for block in blocks:
        original = block.forward
        @functools.wraps(original)
        def forward(*args, _original=original, _block=block, **kwargs):
            if _block.training and torch.is_grad_enabled():
                return checkpoint(_original, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)
            return _original(*args, **kwargs)
        block.forward = forward
