"""Dataset loaders independent of the AnchorD solver and RGB model."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .sprayd import SprayD

__all__ = ["SprayD"]


def __getattr__(name: str):
    if name == "SprayD":
        from .sprayd import SprayD

        globals()[name] = SprayD
        return SprayD
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
