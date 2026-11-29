"""CSRNet's output stride and the input sizes that follow from it.

Separate from app.csrnet_model so that preparing data does not load PyTorch, which costs about 750 MB of
system commit per process on Windows (see ml.memory_report).
"""

from __future__ import annotations

OUTPUT_STRIDE = 8


def stride_aligned_size(width: int, height: int, max_width: int | None) -> tuple[int, int]:
    """Input size (w, h): downscaled to `max_width` if wider, both sides multiples of 8."""
    scale = min(1.0, max_width / width) if max_width else 1.0

    def align(v: int) -> int:
        return max(OUTPUT_STRIDE, round(v * scale / OUTPUT_STRIDE) * OUTPUT_STRIDE)

    return align(width), align(height)
