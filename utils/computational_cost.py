import platform
import statistics
import time

import torch
from .arithmetic_flops import ArithmeticFlopCounter


def parameter_counts(model):
    return {"total_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def profile_model(model, inputs, forward, loss, optimizer_factory, device,
                  warmup=5, repeats=20, count_flops=True, training_inputs=None):

    if warmup < 1 or repeats < 2:
        raise ValueError("Require warmup >= 1 and repeats >= 2")
    device = torch.device(device)
    if training_inputs is None:
        training_inputs = inputs
    state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    flags = [(module, module.training) for module in model.modules()]
    gradients = [(p,p.grad) for p in model.parameters()]
    cpu_rng = torch.random.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    optimizer = optimizer_factory([p for p in model.parameters() if p.requires_grad])
    result = {**parameter_counts(model), "device":str(device), "torch":torch.__version__,
              "hardware":torch.cuda.get_device_name(device) if device.type=="cuda" else platform.processor(),
              "warmup":warmup,"repeats":repeats,"precision":"float32", "checkpoint_restored":True}
    def sync():
        if device.type=="cuda":torch.cuda.synchronize(device)
    def measure(call):
        for _ in range(warmup):call()
        sync()
        if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
        elapsed=[]
        for _ in range(repeats):
            sync();start=time.perf_counter();call();sync();elapsed.append(1000*(time.perf_counter()-start))
        return dict(mean_ms=statistics.mean(elapsed),median_ms=statistics.median(elapsed),
                    std_ms=statistics.stdev(elapsed),samples_ms=elapsed,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None)
    try:
        model.eval()
        with torch.inference_mode():
            result["inference"]=measure(lambda:forward(model,inputs,False))
        result["inference_scope"]="resident batch forward; excludes data loading and host/device transfer"
        if count_flops:
            counter = ArithmeticFlopCounter()
            with torch.inference_mode(), counter:
                forward(model,inputs,False);sync()
            result["arithmetic_flops"] = counter.report()
            activities=[torch.profiler.ProfilerActivity.CPU]
            if device.type=="cuda":activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.inference_mode(), torch.profiler.profile(activities=activities,with_flops=True,record_shapes=True) as prof:
                forward(model,inputs,False);sync()
            events=prof.key_averages()
            result["flops"]={"status":"partial_operator_count", "counted_forward_flops_per_batch":sum(e.flops for e in events),
                             "counted_operators":{e.key:e.flops for e in events if e.flops},
                             "uncounted_operators":[e.key for e in events if e.key.startswith('aten::') and not e.flops],
                             "note":"PyTorch does not count all operations; this is not total model FLOPs."}
        model.train()
        def iteration():
            optimizer.zero_grad(set_to_none=True)
            objective=loss(forward(model,training_inputs,True),training_inputs)
            if not torch.isfinite(objective):raise ValueError("Nonfinite profiling objective")
            objective.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
            optimizer.step()
        result["training_iteration"]=measure(iteration)
        result["training_scope"]="zero_grad + forward + task/auxiliary loss + backward + clip_grad_norm(1) + optimizer.step"
        result["memory_scope"]="PyTorch max_memory_allocated, including resident model/batch and warmed optimizer state; excludes other processes"
    finally:
        del optimizer
        model.load_state_dict(state)
        for module,flag in flags:module.training=flag
        for p,g in gradients:p.grad=g
        torch.random.set_rng_state(cpu_rng)
        if gpu_rng is not None:torch.cuda.set_rng_state_all(gpu_rng)
    return result
