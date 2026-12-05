"""Interpolation methods; each function mirrors the matching ``yac.InterpolationStack.add_*``.

Arguments are passed through to YAC unchanged. Several steps can be chained in
``build_stack``; YAC tries them in order and later steps act as fallbacks for
targets earlier steps could not fill.
"""
from dataclasses import dataclass, field

import yac


@dataclass(frozen=True)
class Step:
    method: str
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)

    def apply(self, stack):
        getattr(stack, f"add_{self.method}")(*self.args, **self.kwargs)


def average(*args, **kwargs):
    """Average over the source cell's corners (arithmetic, distance or barycentric)."""
    return Step("average", args, kwargs)


def conservative(*args, **kwargs):
    """First/second order conservative remapping."""
    return Step("conservative", args, kwargs)


def nnn(*args, **kwargs):
    """n-nearest-neighbour."""
    return Step("nnn", args, kwargs)


def dnn(*args, **kwargs):
    """Distance-limited nearest-neighbour."""
    return Step("dnn", args, kwargs)


def ncc(*args, **kwargs):
    """Nearest corner of the containing source cell."""
    return Step("ncc", args, kwargs)


def rbf(*args, **kwargs):
    """Radial basis function interpolation."""
    return Step("rbf", args, kwargs)


def hcsbb(*args, **kwargs):
    """Hybrid cubic Bernstein-Bezier patch recovery."""
    return Step("hcsbb", args, kwargs)


def spmap(*args, **kwargs):
    """Source-point mapping; ``spread_distance`` is in radians here (degrees in YAC YAML files)."""

    return Step("spmap", args, kwargs)


def creep(*args, **kwargs):
    """Fill unmapped targets from their neighbours."""
    return Step("creep", args, kwargs)


def fixed(*args, **kwargs):
    """Fill unmapped targets with a constant."""
    return Step("fixed", args, kwargs)


def check(*args, **kwargs):
    """Check step (constructor/do-search keys)."""
    return Step("check", args, kwargs)


def user_file(*args, **kwargs):
    """Read weights from a user-provided file."""
    return Step("user_file", args, kwargs)


def build_stack(method):
    """Turn a ``Step``, a sequence of ``Step`` or a ``yac.InterpolationStack`` into a stack."""
    if isinstance(method, yac.InterpolationStack):
        return method
    steps = [method] if isinstance(method, Step) else list(method)
    stack = yac.InterpolationStack()
    for step in steps:
        step.apply(stack)
    return stack
