from types import SimpleNamespace

import torch
from torch import nn
from transformers import AutoConfig, AutoModel


class ZeroPositions(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("zero", torch.zeros(width), persistent=False)

    def forward(self, position_ids):
        return self.zero.expand(*position_ids.shape, self.zero.numel())


class RotaryBlock(nn.Module):
    def __init__(self, layer, rotary):
        super().__init__()
        self.layer = layer
        self.rotary = rotary

    def forward(self, hidden_states):
        length = hidden_states.size(1)
        positions = torch.arange(length, device=hidden_states.device).unsqueeze(0)
        mask = torch.full((length, length), torch.finfo(hidden_states.dtype).min,
                          device=hidden_states.device, dtype=hidden_states.dtype)
        mask = torch.triu(mask, diagonal=1)[None, None]
        return self.layer(hidden_states, attention_mask=mask, position_ids=positions,
                          position_embeddings=self.rotary(hidden_states, positions),
                          use_cache=False)


class BertInput(nn.Module):
    def __init__(self, embeddings):
        super().__init__()
        self.norm = embeddings.LayerNorm
        self.register_buffer("token_type_zero",
                             embeddings.token_type_embeddings.weight[0].detach().clone())

    def forward(self, hidden_states):
        return self.norm(hidden_states + self.token_type_zero)


def load_backbone(config):
    kind = config.backbone_kind
    metadata = AutoConfig.from_pretrained(config.backbone_path, local_files_only=True)
    if metadata.model_type != kind:
        raise ValueError(f"Requested {kind}, but local checkpoint is {metadata.model_type}")
    layers = int(config.num_hidden_layers)
    if not 1 <= layers <= metadata.num_hidden_layers:
        raise ValueError(f"Requested {layers} blocks; checkpoint has {metadata.num_hidden_layers}")
    if int(config.hidden_size) != metadata.hidden_size:
        raise ValueError(f"hidden_size must be {metadata.hidden_size} for this checkpoint")
    metadata.num_hidden_layers = layers
    metadata._attn_implementation = "eager"
    if kind == "gpt2":
        metadata.attn_pdrop = metadata.resid_pdrop = metadata.embd_pdrop = config.dropout
    backbone = AutoModel.from_pretrained(
        config.backbone_path, config=metadata, local_files_only=True,
        attn_implementation="eager", torch_dtype=torch.float32, low_cpu_mem_usage=True)
    if kind == "gpt2":
        if getattr(config, "backbone_initialization", "pretrained") == "random":
            for block in backbone.h:
                block.apply(backbone._init_weights)
        return SimpleNamespace(wte=backbone.wte, wpe=backbone.wpe, blocks=backbone.h,
                               norm=backbone.ln_f, input_transform=nn.Identity())
    if kind == "bert":
        return SimpleNamespace(wte=backbone.embeddings.word_embeddings,
                               wpe=backbone.embeddings.position_embeddings,
                               blocks=backbone.encoder.layer, norm=nn.Identity(),
                               input_transform=BertInput(backbone.embeddings))
    if kind in {"qwen2", "llama"}:
        return SimpleNamespace(wte=backbone.embed_tokens,
                               wpe=ZeroPositions(metadata.hidden_size),
                               blocks=[RotaryBlock(block, backbone.rotary_emb)
                                       for block in backbone.layers],
                               norm=backbone.norm, input_transform=nn.Identity())
    raise ValueError(f"Unsupported backbone: {kind}")
