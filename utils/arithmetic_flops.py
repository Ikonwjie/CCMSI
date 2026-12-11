from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode


def _tensor(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            found = _tensor(item)
            if found is not None:
                return found
    return None


def _numel(value: Any) -> int:
    item = _tensor(value)
    return item.numel() if item is not None else 0


def _product(values) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return result


def _einsum_flops(equation: str, operands: list[torch.Tensor], output: torch.Tensor) -> int:
    if "..." in equation or "->" not in equation or len(operands) != 2:
        raise ValueError(f"Unsupported einsum equation: {equation}")
    inputs, output_labels = equation.replace(" ", "").split("->")
    labels = inputs.split(",")
    if len(labels) != 2 or any(not re.fullmatch(r"[A-Za-z]+", part) for part in labels):
        raise ValueError(f"Unsupported einsum labels: {equation}")
    dimensions = {}
    for subscripts, operand in zip(labels, operands):
        if len(subscripts) != operand.ndim:
            raise ValueError(f"Einsum rank mismatch: {equation}")
        for label, size in zip(subscripts, operand.shape):
            if label in dimensions and dimensions[label] not in (size, 1) and size != 1:
                raise ValueError(f"Einsum dimension mismatch: {equation}")
            dimensions[label] = max(dimensions.get(label, 1), int(size))
    contraction = _product(dimensions[label] for label in dimensions if label not in output_labels)


    return 2 * output.numel() * contraction


def _sdp_flops(args, output) -> int:
    query, key, value = args[:3]
    if query.ndim < 3 or key.ndim < 3 or value.ndim < 3:
        raise ValueError("Unexpected SDPA dimensions")
    batch_heads = _product(query.shape[:-2])
    target, source, hidden, value_hidden = (query.shape[-2], key.shape[-2],
                                              query.shape[-1], value.shape[-1])
    products = 2 * batch_heads * target * source * (hidden + value_hidden)
    probabilities = batch_heads * target * source


    return products + 4 * probabilities


ZERO_FLOP_ATEN = {
    "_conj", "_reshape_alias", "_to_copy", "_unsafe_view", "arange", "as_strided",
    "cat", "clone", "contiguous", "copy_", "detach", "detach_", "dropout",
    "embedding", "empty", "empty_like", "empty_strided", "expand", "expand_as",
    "fill_", "flatten", "full", "gather", "index", "index_select", "lift_fresh",
    "masked_fill", "masked_fill_", "narrow", "one_hot", "ones_like", "pad",
    "permute", "repeat", "replication_pad1d", "reshape", "resize_", "resolve_conj",
    "resolve_neg", "scatter_", "select", "set_", "slice", "split",
    "split_with_sizes", "squeeze", "stack", "t", "to", "transpose", "unflatten",
    "unfold", "unsqueeze", "view", "zero_", "zeros", "zeros_like",
}
COMPARE_ATEN = {"argmax", "argmin", "amax", "amin", "eq", "ge", "gt", "is_nonzero",
                "le", "lt", "max", "maximum", "median", "min", "minimum", "ne",
                "relu", "topk", "where", "clamp", "clamp_min", "clamp_min_",
                "clamp_max", "clamp_max_"}
POINTWISE_ATEN = {"abs": 1, "add": 1, "add_": 1, "sub": 1, "sub_": 1,
                   "rsub": 1, "mul": 1, "mul_": 1, "div": 1, "div_": 1,
                   "true_divide": 1, "pow": 1, "sqrt": 1, "rsqrt": 1,
                   "reciprocal": 1, "exp": 1, "log": 1, "log1p": 1,
                   "tanh": 1, "erf": 1, "neg": 1, "neg_": 1,
                   "sigmoid": 3, "softplus": 3, "silu": 4,
                   "gelu": 8, "gelu_": 8, "addcmul": 2, "addcdiv": 2,
                   "fmod": 1, "remainder": 1, "cos": 1, "sin": 1,
                   "diff": 1, "cumsum": 1, "cumprod": 1}


class ArithmeticFlopCounter(TorchDispatchMode):


    def __init__(self):
        super().__init__()
        self.categories: Counter[str] = Counter()
        self.operator_flops: Counter[str] = Counter()
        self.operator_calls: Counter[str] = Counter()
        self.unaccounted: Counter[str] = Counter()
        self.comparison_elements: Counter[str] = Counter()
        self.selection_complexity: list[dict[str, Any]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = func._schema.name
        self.operator_calls[name] += 1
        if not name.startswith("aten::"):
            self.unaccounted[name] += 1
            return result
        op = name.split("::", 1)[1]
        if op in ZERO_FLOP_ATEN:
            return result
        if op in COMPARE_ATEN:
            self.comparison_elements[op] += _numel(args[0])
            if op in ("topk", "argmax", "argmin"):
                source = args[0]
                if op == "topk":
                    dimension = int(args[2]) if len(args) > 2 else -1
                else:
                    dimension = int(args[1]) if len(args) > 1 and args[1] is not None else None
                length = source.shape[dimension] if dimension is not None else source.numel()
                groups = source.numel() // length
                requested = int(args[1]) if op == "topk" else 1
                self.selection_complexity.append({
                    "operation": op, "input_shape": list(source.shape),
                    "groups": groups, "items_per_group": length,
                    "selected_per_group": requested,
                    "asymptotic_comparisons": "O(groups × n log k)" if op == "topk"
                                              else "O(groups × n)",
                    "note": "Comparisons are not included in arithmetic FLOPs",
                })
            return result
        output = _tensor(result)
        n = output.numel() if output is not None else 0
        category = None
        amount = 0
        if op in POINTWISE_ATEN:
            category = "elementwise_and_activations"
            amount = POINTWISE_ATEN[op] * n
        elif op in ("mm", "bmm", "matmul"):
            category = "dense_products"
            amount = 2 * n * args[0].shape[-1]
        elif op == "addmm":
            category = "dense_products"
            amount = 2 * n * args[1].shape[-1] + n
        elif op == "baddbmm":
            category = "dense_products"
            amount = 2 * n * args[1].shape[-1] + n
        elif op == "linear":
            category = "dense_products"
            amount = 2 * n * args[0].shape[-1] + (n if len(args) > 2 and args[2] is not None else 0)
        elif op == "einsum":
            category = "dense_products"
            amount = _einsum_flops(args[0], args[1], output)
        elif op in ("conv1d", "conv2d", "conv3d", "convolution"):
            category = "convolution"
            weights = args[1]
            output_channels = output.shape[1]
            amount = 2 * n * weights.numel() // output_channels
            if len(args) > 2 and args[2] is not None:
                amount += n
        elif op in ("scaled_dot_product_attention", "_scaled_dot_product_attention_math",
                    "_scaled_dot_product_efficient_attention",
                    "_scaled_dot_product_flash_attention", "_efficient_attention_forward"):
            category = "attention_products_and_softmax"
            amount = _sdp_flops(args, output)
        elif op in ("_softmax", "softmax", "_log_softmax", "log_softmax"):
            category = "normalization_and_reductions"
            amount = 3 * n
        elif op in ("native_layer_norm", "layer_norm"):
            category = "normalization_and_reductions"
            normalized_shape = args[1]
            groups = n // _product(normalized_shape)
            weight = args[2] if len(args) > 2 else None
            bias = args[3] if len(args) > 3 else None
            amount = 5 * n + 4 * groups + (n if weight is not None else 0) + (n if bias is not None else 0)
        elif op in ("native_batch_norm", "batch_norm", "group_norm", "native_group_norm"):
            category = "normalization_and_reductions"
            amount = 4 * n + 2 * (output.shape[1] if output.ndim >= 2 else 1)
        elif op in ("mean", "sum", "prod"):
            category = "normalization_and_reductions"
            amount = max(0, _numel(args[0]) - n) + (n if op == "mean" else 0)
        elif op in ("var", "std", "var_mean", "std_mean"):
            category = "normalization_and_reductions"
            amount = 3 * _numel(args[0]) + n
        elif op in ("norm", "linalg_vector_norm"):
            category = "normalization_and_reductions"
            amount = 2 * _numel(args[0]) + n
        elif op == "cosine_similarity":
            category = "normalization_and_reductions"
            amount = 6 * _numel(args[0]) + n
        elif op in ("avg_pool1d", "avg_pool2d", "avg_pool3d", "adaptive_avg_pool1d",
                    "adaptive_avg_pool2d", "adaptive_avg_pool3d"):
            category = "pooling"
            amount = max(_numel(args[0]), n)
        elif op in ("fft_rfft", "fft_irfft", "fft_fft", "fft_ifft"):
            category = "fourier_transform_estimate"


            dimension = int(args[2]) if len(args) > 2 else -1
            signal = output if op == "fft_irfft" else args[0]
            length = int(args[1]) if len(args) > 1 and args[1] is not None else int(signal.shape[dimension])
            transforms = signal.numel() / max(1, signal.shape[dimension])
            factor = 2.5 if op in ("fft_rfft", "fft_irfft") else 5.0
            amount = math.ceil(factor * transforms * length * math.log2(max(2, length)))
        elif op == "logsumexp":
            category = "normalization_and_reductions"
            amount = 3 * _numel(args[0]) + n
        else:
            self.unaccounted[name] += 1
            return result
        self.categories[category] += int(amount)
        self.operator_flops[name] += int(amount)
        return result

    def report(self) -> dict[str, Any]:
        return {
            "estimated_forward_flops": sum(self.categories.values()),
            "estimated_forward_flops_g": sum(self.categories.values()) / 1e9,
            "flops_by_category": dict(sorted(self.categories.items())),
            "flops_by_operator": dict(sorted(self.operator_flops.items())),
            "operator_calls": dict(sorted(self.operator_calls.items())),
            "unaccounted_operators": dict(sorted(self.unaccounted.items())),
            "comparison_elements_by_operator": dict(sorted(self.comparison_elements.items())),
            "selection_complexity": self.selection_complexity,
            "convention": ("One multiply-add = two FLOPs; transcendental function = one "
                           "arithmetic-op equivalent; layer norm ≈ 5N + affine and group "
                           "overhead; softmax ≈ 3N; GELU ≈ 8N; FFT uses radix-style "
                           "analytic estimate. Comparisons and data movement are excluded."),
            "status": "covered_arithmetic_estimate" if not self.unaccounted else "unaccounted_ops",
        }
