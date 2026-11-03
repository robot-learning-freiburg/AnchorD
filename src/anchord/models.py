"""Optional RGB model loading, without research or dataset dependencies."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from depth_anything_3.api import DepthAnything3


def get_da3(
    model: Literal["mono", "metric"] = "mono", device: str = "cuda"
) -> DepthAnything3:
    """Load pretrained DA3 weights on demand; the caller owns model caching."""
    names = {
        "mono": "depth-anything/DA3MONO-LARGE",
        "metric": "depth-anything/DA3METRIC-LARGE",
    }
    if model not in names:
        raise ValueError(f"Unknown model type: {model}")
    try:
        from depth_anything_3.utils.logger import LOG_LEVELS, logger

        logger.level = LOG_LEVELS["ERROR"]
        from depth_anything_3.api import DepthAnything3
    except ModuleNotFoundError as exc:
        if exc.name in {
            "depth_anything_3",
            "depth_anything_3.api",
            "torch",
            "torchvision",
            "xformers",
        }:
            raise ImportError(
                "RGB inference requires DA3 and its dependencies. "
                "From the repository, run: pip install '.[rgb]' "
                "(or install the same wheel/Git source with the [rgb] extra)."
            ) from exc
        raise
    return DepthAnything3.from_pretrained(names[model]).to(device=device)
