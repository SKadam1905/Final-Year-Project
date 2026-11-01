"""CSRNet on one image without running out of memory: the whole image, or overlapping tiles if that fails.

Tiles are the fallback only: a tile loses the context beyond its edge, so the whole image gives the better
count. The result covers the whole image either way (on the CPU, where a failing GPU cannot affect it), and
the caller reports how many images needed tiles, because that number decides whether scores stay comparable.
"""

from __future__ import annotations

import torch

from app.csrnet_model import OUTPUT_STRIDE
from app.tiled_inference import tiles
from ml.memory_report import is_out_of_memory, release_memory, retry_on_memory

TILE = 512  # px; with this overlap the tiles start on multiples of 8, so their density maps line up
OVERLAP = 0.25


def tiled_density(model, images: torch.Tensor, device: torch.device, amp: bool, tile: int = TILE,
                  overlap: float = OVERLAP) -> torch.Tensor:
    """Density map (1, 1, H/8, W/8) of one image (1, 3, H, W): tiles run one at a time, averaged where they overlap."""
    _, _, height, width = images.shape
    s = OUTPUT_STRIDE
    total = torch.zeros((1, 1, height // s, width // s))
    weight = torch.zeros_like(total)
    for x, y, tile_w, tile_h in tiles(width, height, tile, overlap):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(images[:, :, y:y + tile_h, x:x + tile_w].to(device))
        cells = (slice(None), slice(None), slice(y // s, (y + tile_h) // s), slice(x // s, (x + tile_w) // s))
        total[cells] += out.float().cpu()
        weight[cells] += 1
        del out
    return total / weight


def forward_density(model, images: torch.Tensor, device: torch.device, amp: bool) -> tuple[torch.Tensor, bool]:
    """(density map on the CPU, whether tiles were needed) for one image. Other errors are not hidden."""
    try:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            return model(images.to(device)).float().cpu(), False
    except Exception as exc:  # noqa: BLE001
        if not is_out_of_memory(exc):
            raise
    # Outside the except block: its traceback would keep the failed attempt's activations in VRAM.
    release_memory()
    return retry_on_memory(lambda: tiled_density(model, images, device, amp)), True
