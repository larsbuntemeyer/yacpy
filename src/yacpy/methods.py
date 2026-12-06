"""Interpolation steps corresponding to methods in ``yac.core.InterpolationStack``.

Arguments use the yacpy/YAC Core names and are translated to Core's interpolation
configuration. Several steps can be chained in ``build_stack``; YAC tries them
in order and later steps act as fallbacks for targets earlier steps could not fill.
"""

from dataclasses import dataclass, field

@dataclass(frozen=True)
class Step:
    method: str
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)

    def apply(self, stack):
        from ._core import _core_step

        _core_step(stack, self)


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
    """Turn a ``Step`` or sequence of steps into a YAC Core interpolation stack.

    An existing ``yac.core.InterpolationStack`` can also be passed through unchanged.
    """

    from ._core import build_core_stack

    return build_core_stack(method)
