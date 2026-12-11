import torch
from torch import nn

from models.model_dual import RevIN


def ccmsi_parameter_budget(config, basis="total", positions=1024, vocabulary=50257):

    if basis not in {"trainable", "total"}:
        raise ValueError("Budget basis must be trainable or total")
    d, layers = config["hidden_size"], config["gpt_layers"]
    p, r, modes = config["patch_len"], config["p2t_low_rank"], config["mode_clusters"]
    patches = (config["seq_len"] - p) // config["stride"] + 1
    h = max(64, min(256, d // 4))
    channels = 1 if config["channel_shared_revin"] else config["enc_in"]
    trainable = (positions*d + layers*4*d + 2*d + 2*channels + p*d+d + modes*p
                 + 2*d*h+h+d + 2*modes*d*r+3*d + 4*d*d+6*d+1
                 + 2*patches*d*config["pred_len"]+config["pred_len"] + 2)
    frozen = vocabulary*d + layers*(12*d*d+9*d)
    return trainable if basis == "trainable" else trainable + frozen


class NumericalControl(nn.Module):
    def __init__(self, config, target_parameters):
        super().__init__()
        self.config = config
        length, horizon = config["seq_len"], config["pred_len"]
        channels = 1 if config["channel_shared_revin"] else config["enc_in"]
        width = config["hidden_size"]
        depth = config["gpt_layers"]
        self.patch_len = config["patch_len"]
        self.stride = config["stride"]
        patches = (length - self.patch_len) // self.stride + 1
        heads = next(candidate for candidate in (12, 8, 4, 2, 1) if width % candidate == 0)
        constant = (2 * channels + self.patch_len * width + width + patches * width
                    + 2 * width + patches * width * horizon + horizon
                    + depth * (4 * width * width + 9 * width))
        feedforward = max(1, round((target_parameters - constant) / (depth * (2 * width + 1))))
        self.normalize = RevIN(channels)
        self.patch_embedding = nn.Linear(self.patch_len, width)
        self.positions = nn.Parameter(torch.zeros(1, patches, width))
        nn.init.normal_(self.positions, std=0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, feedforward, dropout=config["dropout"],
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(depth)])
        self.final_norm = nn.LayerNorm(width)
        self.head = nn.Linear(patches * width, horizon)
        actual = sum(parameter.numel() for parameter in self.parameters())
        self.budget_metadata = dict(basis=config["numerical_budget_basis"], target=target_parameters,
                                    actual=actual, relative_error=abs(actual-target_parameters)/target_parameters,
                                    architecture="random_causal_transformer", layers=depth,
                                    hidden_width=width, heads=heads, feedforward_width=feedforward,
                                    llm=False, matching_tolerance=0.01)
        if self.budget_metadata["relative_error"] > 0.01:
            raise ValueError(f"Numerical parameter match exceeds 1%: {self.budget_metadata}")
        self.gumbel_tau = 0.0

    def set_training_progress(self, progress):
        pass

    def set_gumbel_tau_progress(self, progress):
        pass

    def forward(self, inputs, mode="train", **kwargs):
        inputs = self.normalize(inputs, "norm")
        batch_size, _, channels = inputs.shape
        patches = inputs.transpose(1, 2).unfold(-1, self.patch_len, self.stride)
        hidden = self.patch_embedding(patches.flatten(0, 1)) + self.positions
        mask = torch.triu(torch.ones(hidden.size(1), hidden.size(1), dtype=torch.bool,
                                    device=hidden.device), diagonal=1)
        for block in self.blocks:
            hidden = block(hidden, src_mask=mask)
        prediction = self.head(self.final_norm(hidden).flatten(1)).reshape(batch_size, channels, -1).transpose(1, 2)
        prediction = self.normalize(prediction, "denorm")
        return (prediction, prediction.new_zeros(())) if mode == "train" else prediction
