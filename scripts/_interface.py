"""User-owned batch iteration shared by command-line entry points."""

from importlib import import_module

import torch


def batch_factory(specification):
    module_name, separator, function_name = specification.partition(":")
    if not separator or not module_name or not function_name:
        raise ValueError("Use a module:function batch factory.")
    factory = getattr(import_module(module_name), function_name)
    if not callable(factory):
        raise ValueError("The batch factory must be callable.")
    return factory


def to_device(batch, device):
    if (
        not isinstance(batch, dict)
        or not batch
        or set(batch) - {"fmri", "adjacency", "gradient_maps"}
    ):
        raise ValueError(
            "Each batch must be a dictionary containing fmri and/or adjacency, with optional gradient_maps."
        )
    if not all(torch.is_tensor(value) for value in batch.values()):
        raise ValueError("Batch values must be tensors.")
    return {key: value.to(device) for key, value in batch.items()}


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [cpu_tree(item) for item in value]
    return value
