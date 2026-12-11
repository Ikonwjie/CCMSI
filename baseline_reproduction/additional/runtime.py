import importlib
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from utils.reproduction import resolve_path
from baseline_reproduction.additional.configuration import KEYS


class Baseline(nn.Module):
    def __init__(self, config, metadata, weights):
        super().__init__()
        self.c=config;self.o=SimpleNamespace(**config["baseline_options"])
        key=KEYS[config["model_name"]]
        cls={"timemixer":("TimeMixer","Model"),"timexer":("TimeXer","Model"),
             "s2ip":("S2IPLLM","Model"),"fsca":("FSCA","FSCA"),
             "freqllm":("FreqLLM","Model"),"timecma":("TimeCMA","Dual")}[key]
        factory=getattr(importlib.import_module(f"baseline_reproduction.baselines.vendor.{key}.models.{cls[0]}"),cls[1])
        dates=pd.DatetimeIndex(pd.to_datetime(pd.read_csv(resolve_path(config["root_path"])/config["data_path"],usecols=["date"])["date"]))
        from baseline_reproduction.baselines.vendor.timexer.utils.timefeatures import time_features
        self.marks=torch.from_numpy(time_features(dates,freq=self.o.freq).T.astype(np.float32))
        if key=="timecma":
            import inspect
            options={k:getattr(self.o,k) for k in inspect.signature(factory).parameters if hasattr(self.o,k)}
            self.core=factory(**options)
            from baseline_reproduction.additional.timecma_cache import PromptCache
            self.prompt_cache=PromptCache(config,metadata,dates,weights)
        elif key=="fsca":self.core=factory(self.o,device=config["device"])
        else:self.core=factory(self.o)
        self.core.to(config["device"])
        if config["baseline_options"].get("checkpoint_blocks"):
            from baseline_reproduction.additional.activation_checkpoint import checkpoint_blocks
            if key=="freqllm":checkpoint_blocks(self.core.llm_model.h)
            elif key in {"s2ip","fsca"}:checkpoint_blocks(self.core.gpt2.h)

    def forward(self, x, origins):
        model=self.c["model_name"];zero=x.new_zeros(())
        positions=origins.cpu()[:,None]-self.c["seq_len"]+torch.arange(self.c["seq_len"])[None,:]
        marks=self.marks[positions].to(x.device)
        if model=="TimeCMA":
            return self.core(x, marks, self.prompt_cache.get(x,origins)),zero
        if model=="FSCA":return self.core(x,0),zero

        output=self.core(x,marks,None,None)
        if model=="S2IP-LLM":return output[0],self.o.sim_coef*output[1]["simlarity_loss"]
        if model=="FreqLLM":return output[0],-self.o.loss_bios*output[1]
        return output,zero
