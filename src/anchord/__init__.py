"""AnchorD depth completion. Solver dependencies load on first API access."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .anchord import AnchorD, AnchorDDiagnostics

__version__ = "0.1.0"
__all__ = ["AnchorD", "AnchorDDiagnostics"]


def __getattr__(name: str):
    if name in __all__:
        from importlib import import_module

        value = getattr(import_module(".anchord", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
