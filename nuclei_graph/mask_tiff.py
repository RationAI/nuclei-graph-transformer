"""Tiled BigTIFF masks with a max pyramid, for per-nucleus value masks shown in xOpat.

As ``rationai.masks.write_big_tiff`` (BigTIFF, DEFLATE, tiled, the level's mpp, power-of-2 pyramid),
except how the pyramid levels are shrunk: libvips' default takes the mean of each 2x2 block, which
averages a nucleus's value with the background around it, so isolated nuclei fade and then vanish
when zoomed out (at 16x a typical isolated p = 0.8 nucleus is drawn as p = 0.2) while dense groups
stay. With ``region_shrink=max`` a zoomed-out pixel shows the highest value under it, and a nucleus
looks the same at every zoom.
"""

from pathlib import Path

import numpy as np
import pyvips


def write_mask_tiff(
    mask: np.ndarray | pyvips.Image,
    path: Path | str,
    mpp_x: float,
    mpp_y: float,
    tile_width: int = 512,
    tile_height: int = 512,
) -> None:
    """Saves a single-channel mask as a pyramidal BigTIFF whose levels keep the maximum.

    Args:
        mask: The mask at its own level (uint8, 0 = background).
        path: Where the TIFF is written.
        mpp_x: Horizontal resolution of the mask in µm/pixel.
        mpp_y: Vertical resolution of the mask in µm/pixel.
        tile_width: Tile width in pixels; must match the other masks used in xOpat.
        tile_height: Tile height in pixels; must match the other masks used in xOpat.
    """
    image = (
        mask if isinstance(mask, pyvips.Image) else pyvips.Image.new_from_array(mask)
    )
    image.tiffsave(
        str(path),
        bigtiff=True,
        compression=pyvips.enums.ForeignTiffCompression.DEFLATE,
        tile=True,
        tile_width=tile_width,
        tile_height=tile_height,
        xres=1000 / mpp_x,
        yres=1000 / mpp_y,
        pyramid=True,
        region_shrink=pyvips.enums.RegionShrink.MAX,
    )
