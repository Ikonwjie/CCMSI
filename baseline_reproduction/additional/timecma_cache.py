import fcntl
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from transformers import GPT2Model, GPT2Tokenizer


class PromptCache:
    def __init__(self, config, metadata, dates, weights):
        self.c=config;self.o=config["baseline_options"];self.dates=dates
        identity={k:metadata[k] for k in ("file_sha256","columns","scaler_fit_interval","scaler_mean","scaler_scale")}
        identity.update(L=config["seq_len"],backbone=weights,prompt="timecma-official-int-values-trend-v1",
                        precision="float32",dropout=False,max_tokens=1024,truncation="left")
        digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
        root=Path(self.o["prompt_cache_dir"])/digest;root.mkdir(parents=True,exist_ok=True)
        self.lock=(root/"cache.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX)
        try:
            if not (root/"valid.npy").exists():
                shape=(metadata["row_count"],768,config["enc_in"])
                a=np.lib.format.open_memmap(root/"embeddings.npy",mode="w+",dtype="float32",shape=shape);a.flush();del a
                valid=np.lib.format.open_memmap(root/"valid.npy",mode="w+",dtype="uint8",shape=(shape[0],));valid[:]=0;valid.flush();del valid
                (root/"identity.json").write_text(json.dumps(identity,indent=2))
        finally:fcntl.flock(self.lock,fcntl.LOCK_UN)
        self.array=np.load(root/"embeddings.npy",mmap_mode="r+")
        self.valid=np.load(root/"valid.npy",mmap_mode="r+")
        self.model=None;self.tokenizer=None;self.truncated_prompts=0

    def initialize(self):
        if self.model is None:

            with torch.random.fork_rng(devices=[]):
                self.model=GPT2Model.from_pretrained(self.o["backbone_path"],local_files_only=True).to(self.c["device"]).eval()
            self.model.requires_grad_(False)
            self.tokenizer=GPT2Tokenizer.from_pretrained(self.o["backbone_path"],local_files_only=True)
            self.tokenizer.pad_token=self.tokenizer.eos_token
            self.tokenizer.truncation_side="left"

    @torch.no_grad()
    def get(self, x, origins):
        ids=origins.cpu().numpy().astype(int)
        missing=[(i,o) for i,o in enumerate(ids) if not self.valid[o]]
        if missing:
            self.initialize()
            prompts=[];L=self.c["seq_len"];N=self.c["enc_in"]
            every={"ETTh1":"hour","ETTm2":"15 minutes","Weather":"10 minutes","Electricity":"hour"}[self.c["data"]]
            for i,o in missing:
                start=self.dates[o-L].strftime("%d/%m/%Y %H:%M");end=self.dates[o-1].strftime("%d/%m/%Y %H:%M")
                for channel in range(N):
                    values=x[i,:,channel].cpu()
                    series=", ".join(str(int(v)) for v in values.tolist())
                    trend=torch.diff(values).sum().item()
                    prompts.append(f"From {start} to {end}, the values were {series} every {every}. The total trend value was {trend:0f}")
            embeds=[];batch=self.o["prompt_batch_size"]
            for begin in range(0,len(prompts),batch):
                tokens=self.tokenizer(prompts[begin:begin+batch],padding=True,truncation=True,max_length=1024,return_tensors="pt").to(self.c["device"])
                out=self.model(**tokens,use_cache=False).last_hidden_state
                last=tokens.attention_mask.sum(1)-1
                embeds.append(out[torch.arange(len(out),device=out.device),last].float().cpu().numpy())
            embeds=np.concatenate(embeds).reshape(len(missing),N,768).transpose(0,2,1)
            fcntl.flock(self.lock,fcntl.LOCK_EX)
            try:
                for (_,o),emb in zip(missing,embeds):self.array[o]=emb
                self.array.flush()
                for _,o in missing:self.valid[o]=1
                self.valid.flush()
            finally:fcntl.flock(self.lock,fcntl.LOCK_UN)
        return torch.from_numpy(np.array(self.array[ids],copy=True)).to(self.c["device"])
