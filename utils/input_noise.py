import numpy as np
import torch


def add_input_noise(inputs, factor, seed, first_index):
    if factor == 0:
        return inputs
    perturbations = np.stack([
        np.random.default_rng(np.random.SeedSequence([int(seed), first_index+i])).normal(
            0.0, factor, size=tuple(inputs.shape[1:]))
        for i in range(len(inputs))])
    return inputs + torch.as_tensor(perturbations, device=inputs.device, dtype=inputs.dtype)
