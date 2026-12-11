from contextlib import contextmanager

import torch


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {name: p.detach().clone() for name, p in model.named_parameters()
                       if p.requires_grad} if decay else {}

    @torch.no_grad()
    def update(self, model):
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(parameter.detach(), 1 - self.decay)

    @contextmanager
    def applied(self, model):
        backup = {}
        try:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if name in self.shadow:
                        backup[name] = parameter.detach().clone()
                        parameter.copy_(self.shadow[name])
            yield
        finally:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if name in backup:
                        parameter.copy_(backup[name])


def forecast_loss(predictions, targets, origins, dataset, config):
    if config["task_loss"] == "mse":
        return torch.nn.functional.mse_loss(predictions, targets)

    indices = origins.cpu().tolist()
    scales = predictions.new_tensor([dataset.scales[i] for i in indices]).view(-1, 1, 1)
    means = predictions.new_tensor([dataset.means[i] for i in indices]).view(-1, 1, 1)
    pred, true = predictions * scales + means, targets * scales + means
    return (200 * (pred - true).abs() / (pred.abs() + true.abs()).clamp_min(1e-8)).mean()
