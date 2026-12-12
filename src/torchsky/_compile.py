"""Opt-in ``torch.compile`` of elementwise kernels, with an eager fallback.

With ``TORCHSKY_COMPILE=1`` in the environment, a kernel wrapped by
:func:`compiled` is compiled on its first call and fuses its elementwise passes
into a few loops. Sizes that change between calls become symbolic at the
second size, so a kernel compiles about twice; integer arguments that never
change (a spline degree) stay constants. Without the variable, when a gradient
is needed, under a ``torch.func`` transform or an enclosing compilation, or
where compilation fails (inductor finds no C++ compiler, an
operation is unsupported), the kernel runs eagerly; a failure is reported once
and the kernel stays eager in that process. The eager function is the
reference: both return the same values to rounding.
"""

from __future__ import annotations

import functools
import os
import warnings
from collections.abc import Callable
from typing import TypeVar

import torch
from torch import Tensor

__all__ = ["compile_enabled", "compiled"]

F = TypeVar("F", bound=Callable)


def compile_enabled() -> bool:
    """Whether ``TORCHSKY_COMPILE=1`` asks for compiled kernels."""
    return os.environ.get("TORCHSKY_COMPILE", "0") == "1"


def _needs_grad(values) -> bool:
    if not torch.is_grad_enabled():
        return False
    for v in values:
        if isinstance(v, Tensor) and v.requires_grad:
            return True
        if isinstance(v, list | tuple) and _needs_grad(v):
            return True
    return False


def compiled(fn: F) -> F:
    """``fn``, compiled on first use when :func:`compile_enabled` (see module)."""
    state: dict = {"compiled": None, "failed": False}

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if (
            state["failed"]
            or not compile_enabled()
            or torch.compiler.is_compiling()
            or torch._C._are_functorch_transforms_active()
            or _needs_grad(args)
            or _needs_grad(kwargs.values())
        ):
            return fn(*args, **kwargs)
        if state["compiled"] is None:
            state["compiled"] = torch.compile(fn)
        try:
            return state["compiled"](*args, **kwargs)
        except Exception as exc:  # dynamo and inductor raise many unrelated types
            state["failed"] = True
            warnings.warn(
                f"torch.compile failed for {fn.__name__} ({type(exc).__name__}: "
                f"{exc}); running it eagerly",
                RuntimeWarning,
                stacklevel=2,
            )
            return fn(*args, **kwargs)

    wrapper.eager = fn  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]
