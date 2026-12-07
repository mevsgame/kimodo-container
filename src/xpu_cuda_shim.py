"""Minimal PyTorch CUDA-to-XPU compatibility shim for running CUDA-expecting code on Intel Arc (XPU)."""

from __future__ import annotations

import contextlib
import functools
import torch

_ORIG_FACTORIES: dict = {}
_WRAPPED_FACTORIES: dict = {}


def _rewrite_device_arg(arg):
    if isinstance(arg, str):
        if arg == "cuda":
            return "xpu"
        if arg.startswith("cuda:"):
            return "xpu:" + arg.split(":", 1)[1]
    elif isinstance(arg, torch.device) and arg.type == "cuda":
        return torch.device("xpu", arg.index) if arg.index is not None else torch.device("xpu")
    return arg


def _rewrite_args_kwargs(args, kwargs):
    new_args = tuple(_rewrite_device_arg(a) for a in args)
    new_kwargs = {
        k: (_rewrite_device_arg(v) if k in ("device", "device_type", "map_location") else v)
        for k, v in kwargs.items()
    }
    return new_args, new_kwargs


def install_xpu_cuda_shim() -> bool:
    """Monkeypatch torch.cuda and CUDA device references to target torch.xpu.

    Returns True if the XPU shim was installed, False if native CUDA is active
    or XPU is unavailable.
    """
    if torch.cuda.is_available():
        return False
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        return False
    if getattr(torch, "_xpu_cuda_shim_installed", False):
        return True

    xpu_forward_attrs = [
        "is_available",
        "device_count",
        "current_device",
        "set_device",
        "synchronize",
        "manual_seed",
        "manual_seed_all",
        "empty_cache",
        "get_device_name",
        "memory_allocated",
        "max_memory_allocated",
        "memory_reserved",
        "max_memory_reserved",
        "reset_peak_memory_stats",
        "mem_get_info",
        "Event",
        "Stream",
        "stream",
        "current_stream",
    ]
    for name in xpu_forward_attrs:
        if hasattr(torch.xpu, name):
            setattr(torch.cuda, name, getattr(torch.xpu, name))

    if hasattr(torch.xpu, "get_device_properties"):
        class _DevicePropertiesProxy:
            def __init__(self, props):
                self._props = props

            def __getattr__(self, name):
                if name == "major":
                    return 8
                if name == "minor":
                    return 0
                return getattr(self._props, name)

        def _get_device_properties(device=None):
            return _DevicePropertiesProxy(torch.xpu.get_device_properties(device))

        torch.cuda.get_device_properties = _get_device_properties

    orig_tensor_to = torch.Tensor.to
    orig_module_to = torch.nn.Module.to
    orig_autocast = torch.amp.autocast
    orig_load = torch.load

    @functools.wraps(orig_tensor_to)
    def _tensor_to(self, *args, **kwargs):
        args, kwargs = _rewrite_args_kwargs(args, kwargs)
        return orig_tensor_to(self, *args, **kwargs)

    @functools.wraps(orig_module_to)
    def _module_to(self, *args, **kwargs):
        args, kwargs = _rewrite_args_kwargs(args, kwargs)
        return orig_module_to(self, *args, **kwargs)

    def _tensor_cuda(self, device=None, non_blocking=False, memory_format=torch.preserve_format):
        target = _rewrite_device_arg(device) if device is not None else "xpu"
        return orig_tensor_to(self, device=target, non_blocking=non_blocking, memory_format=memory_format)

    def _module_cuda(self, device=None):
        target = _rewrite_device_arg(device) if device is not None else "xpu"
        return orig_module_to(self, device=target)

    @functools.wraps(orig_autocast)
    def _autocast(device_type, *args, **kwargs):
        return orig_autocast(_rewrite_device_arg(device_type), *args, **kwargs)

    @functools.wraps(orig_load)
    def _load(*args, **kwargs):
        args, kwargs = _rewrite_args_kwargs(args, kwargs)
        return orig_load(*args, **kwargs)

    torch.Tensor.to = _tensor_to
    torch.nn.Module.to = _module_to
    torch.Tensor.cuda = _tensor_cuda
    torch.nn.Module.cuda = _module_cuda
    torch.amp.autocast = _autocast
    torch.load = _load

    if hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "autocast"):
        def _cuda_amp_autocast(*args, **kwargs):
            return orig_autocast("xpu", *args, **kwargs)
        torch.cuda.amp.autocast = _cuda_amp_autocast

    if hasattr(torch.cuda, "_lazy_init"):
        torch.cuda._lazy_init = lambda: None

    torch._xpu_cuda_shim_installed = True
    return True


def patch_tensor_factories() -> None:
    """Wrap torch tensor factory functions to rewrite device='cuda*' -> 'xpu*'.

    Call this *after* importing modules that use @torch.jit.script at import time,
    because TorchScript inspects builtin C functions like torch.zeros.
    """
    if not getattr(torch, "_xpu_cuda_shim_installed", False):
        return
    if getattr(torch, "_xpu_factories_patched", False):
        return
    for fn_name in ("zeros", "ones", "empty", "randn", "rand", "full", "tensor", "arange", "linspace"):
        orig_fn = getattr(torch, fn_name)
        _ORIG_FACTORIES[fn_name] = orig_fn

        @functools.wraps(orig_fn)
        def _wrapped_factory(*args, _orig=orig_fn, **kwargs):
            args, kwargs = _rewrite_args_kwargs(args, kwargs)
            return _orig(*args, **kwargs)

        _WRAPPED_FACTORIES[fn_name] = _wrapped_factory
        setattr(torch, fn_name, _wrapped_factory)
    torch._xpu_factories_patched = True


@contextlib.contextmanager
def suspend_tensor_factory_patches():
    """Temporarily restore original torch tensor factories (e.g. during HF meta-device init)."""
    if not _ORIG_FACTORIES:
        yield
        return
    for fn_name, orig_fn in _ORIG_FACTORIES.items():
        setattr(torch, fn_name, orig_fn)
    try:
        yield
    finally:
        for fn_name, wrapped_fn in _WRAPPED_FACTORIES.items():
            setattr(torch, fn_name, wrapped_fn)
