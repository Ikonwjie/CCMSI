import torch


def pack(model, compact=False):
    state=model.state_dict()
    if not compact:
        return state, []
    frozen={n for n,p in model.named_parameters(remove_duplicate=False) if not p.requires_grad}
    return {n:v for n,v in state.items() if n not in frozen}, sorted(frozen)


def restore(model, checkpoint):
    omitted=set(checkpoint.get("frozen_omitted",[]))
    if not omitted:
        model.load_state_dict(checkpoint["model"],strict=True)
    else:
        frozen={n for n,p in model.named_parameters(remove_duplicate=False) if not p.requires_grad}
        if omitted != frozen:
            raise ValueError("Compact checkpoint frozen parameter set differs from the reconstructed model")
        missing,unexpected=model.load_state_dict(checkpoint["model"],strict=False)
        if unexpected or set(missing)!=omitted:
            raise ValueError(f"Incomplete checkpoint: missing={set(missing)-omitted}, unexpected={unexpected}")
    if hasattr(model,"refresh_vocab_cache"):
        model.refresh_vocab_cache()
