"""The sky in tiles: a flat target for every pixel of a HEALPix grid.

A record lives on one flat :class:`~torchsky.map.Target`, so a survey needs many. This module
tests one way to choose them. The pixels of a HEALPix grid are the tiles, and each tile has a
target that shows it with a margin around it. The sky of a tile depends only on the exposures
that see it, so tiles can be made in any order and on any number of machines. Every position
belongs to exactly one tile, so their maps and lists of sources join without gaps or doubles::

    tiles = Tiles(order=11, pixel_scale_arcsec=0.1)
    for tile in tiles.seen_by(exposures):
        target = tiles.target(tile)
        sky = infer(gather(exposures, target), Learned())
        found = gather(exposures, target, sky=sky).detect(band, 5)
        mine = tiles.at(found["ra_deg"], found["dec_deg"]) == tile

The guide shows the same for files that do not fit into memory.

**Promotion needs**: the map of a survey, with the same light and errors across the borders
of its tiles as inside them.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
from torch import Tensor
from torch.nn.functional import normalize

from ..map._image_plane_tiling import _convex_hull
from ..map.image_plane_common import (
    _observation_header_for_footprint,
    _true_image_shape,
)
from ..map.observation import Observation, ObservationLike, Target
from ..map.operators.subdivision import bounded_subdivide_boundary
from ..map.planning import (
    _pixel_to_frame,
    _spherical_union_center,
    _world_to_tangent_plane,
)
from ..sphere.healpix import (
    ang2pix_nested,
    boundaries,
    lonlat_to_xyz,
    max_pixel_radius,
    nside2npix,
    order2nside,
    pix2ang_nested,
    query_disc,
    xyz_to_lonlat,
)
from ..wcs.core import _sky_wcs

__all__ = ["Tiles"]

_STEPS = 32  # points along a side of a tile, which is slightly curved
_ROWS = 256  # of a target whose cells are looked up at a time


class _Frames(NamedTuple):
    """The targets of ``N`` tiles, as rectangles on planes that touch the sky at their middles."""

    middle: Tensor  # (N, 3) unit vectors
    axes: Tensor  # (N, 2, 3) unit vectors along the rows and the columns
    low: Tensor  # (N, 2) first cell along each axis, counted from the middle
    high: Tensor  # (N, 2) last cell


@dataclass(frozen=True)
class Tiles:
    """The pixels of a HEALPix grid as tiles of the sky, each with a flat target.

    The grid is nested and in ICRS. Its pixels are those of the HiPS maps that sky browsers
    show, and four tiles make one of the next lower order.

    Args:
        order: order of the grid, which has ``12 * 4**order`` tiles. Those of order 9 are 6.9
            arcmin wide, of order 10 3.4 arcmin, of order 11 1.7 arcmin.
        pixel_scale_arcsec: side of a cell of the targets, in arcsec.
        margin: how many cells a target reaches beyond its tile, on every side. A sky is less
            certain at the border of its target, since the light beyond is not known. Its
            difference from the sky of a wider target is 0.3 of its error at 10 cells from the
            border, and 0.2 at 100 cells, in four filters of NIRCam.
    """

    order: int
    pixel_scale_arcsec: float
    margin: int = 100

    def __post_init__(self) -> None:
        order2nside(self.order)
        if not (math.isfinite(self.pixel_scale_arcsec) and self.pixel_scale_arcsec > 0):
            raise ValueError("pixel_scale_arcsec must be positive and finite")
        if self.margin < 0:
            raise ValueError("margin must be zero or more")

    def at(self, ra_deg: Tensor, dec_deg: Tensor) -> Tensor:
        """The tile that each position belongs to.

        Neighbouring targets overlap, and a source in their margins is found on each. To count
        it once, keep those that belong to the tile: ``tiles.at(ra_deg, dec_deg) == tile``.
        """
        return ang2pix_nested(self._nside, ra_deg, dec_deg)

    def target(self, tile: int) -> Target:
        """The grid on which the sky of a tile is made.

        Its plane touches the sky at the middle of the tile. Its rows are parallel to a side
        of the tile, since most tiles stand on a corner: a grid with north up would have twice
        as many cells as the tile, and this one has a sixth more, both without the margin.
        """
        if not 0 <= tile < nside2npix(self._nside):
            raise ValueError(f"order {self.order} has no tile {tile}")
        frames = self._frames(torch.tensor([tile]))
        (x, y), low, high = frames.axes[0], frames.low[0], frames.high[0]
        middle = frames.middle[0]
        ra, dec = (float(v) for v in xyz_to_lonlat(middle[0], middle[1], middle[2]))
        east, north = _east_north(middle)
        scale = self.pixel_scale_arcsec / 3600
        header = {
            "NAXIS": 2,
            "NAXIS1": int(high[0] - low[0]) + 1,
            "NAXIS2": int(high[1] - low[1]) + 1,
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CUNIT1": "deg",
            "CUNIT2": "deg",
            "CRVAL1": ra,
            "CRVAL2": dec,
            "CRPIX1": 1.0 - float(low[0]),
            "CRPIX2": 1.0 - float(low[1]),
            "CD1_1": scale * float(x @ east),
            "CD1_2": scale * float(y @ east),
            "CD2_1": scale * float(x @ north),
            "CD2_2": scale * float(y @ north),
            "RADESYS": "ICRS",
        }
        return Target(header)

    def owned(self, tile: int) -> Tensor:
        """The cells of a tile's target that belong to the tile, a Boolean map.

        Every other cell is in the margin, and a neighbour has a better sky for it.
        """
        target = self.target(tile)
        height, width = target.shape
        wcs, columns = target.wcs, torch.arange(width, dtype=torch.float64)
        parts = []
        for rows in torch.arange(height, dtype=torch.float64).split(_ROWS):
            y, x = torch.meshgrid(rows, columns, indexing="ij")
            parts.append(self.at(*wcs.pixel_to_world(x, y)) == tile)
        return torch.cat(parts)

    def seen_by(
        self, observations: Iterable[Observation | ObservationLike]
    ) -> list[int]:
        """The tiles whose targets show a part of any of some images, in ascending order.

        Only the WCS and the shape of each image are read, so the exposures of
        :func:`~torchsky.experimental.telescopes.open_exposures` on the device ``"meta"``,
        which hold no values, serve as well. Tiles with nearby numbers are near each other on
        the sky.
        """
        seen: set[int] = set()
        for observation in observations:
            seen.update(self._under(observation))
        return sorted(seen)

    @property
    def _nside(self) -> int:
        return order2nside(self.order)

    @property
    def _cell(self) -> float:
        """Side of a cell in radians."""
        return math.radians(self.pixel_scale_arcsec / 3600)

    def _frames(self, tiles: Tensor) -> _Frames:
        middle = torch.stack(lonlat_to_xyz(*pix2ang_nested(self._nside, tiles)), -1)
        border = boundaries(self._nside, tiles, step=_STEPS, nest=True).mT
        flat = border / (border @ middle[..., None])  # on the plane, (N, points, 3)
        north, west, south = flat[:, : 3 * _STEPS : _STEPS].unbind(1)
        # Two rectangles, along the side from north to west and the one from south to west.
        x = normalize(torch.stack([west - north, west - south], 1), dim=-1)
        y = torch.linalg.cross(x, middle[:, None].expand_as(x))
        axes = torch.stack([x, y], 2)  # (N, 2 rectangles, 2 axes, 3)
        where = torch.einsum("npk,nrak->nrpa", flat, axes) / self._cell
        low, high = where.amin(2), where.amax(2)
        # The smaller one counts. Both are the same for a tile that is its own mirror image,
        # and there the first must win on every machine, whatever the last digits are.
        area = (high - low).prod(-1)
        best = (area[:, 1] < 0.99 * area[:, 0]).long()
        some = torch.arange(len(tiles)), best
        return _Frames(
            middle,
            axes[some],
            low[some].floor() - self.margin,
            high[some].ceil() + self.margin,
        )

    def _under(self, observation: Any) -> list[int]:
        """The tiles whose targets show a part of one image.

        Its outline and a target are both cut out of the sky by great circles. A target is left
        out only where one of these circles has the two on different sides."""
        outline = _outline(observation, math.degrees(self._cell) / 4)
        middle = normalize(outline.mean(0), dim=0)
        reach = float(
            (outline @ middle / outline.norm(dim=1)).clamp(-1, 1).acos().max()
        )
        # From the middle of a target to its farthest corner, for any tile of this order.
        spare = math.tan(max_pixel_radius(self._nside)) + (self.margin + 2) * self._cell
        near = query_disc(
            self._nside,
            middle,
            min(reach + math.sqrt(2) * spare, math.pi),
            nest=True,
        )
        if not len(near):
            return []
        frames = self._frames(near)
        low, high = (
            (bound + half)[..., None] * self._cell
            for bound, half in ((frames.low, -0.5), (frames.high, 0.5))
        )
        # Circles along the sides of the targets, and along those of the outline: positions
        # inside are on their positive side.
        m = frames.middle[:, None]
        sides = torch.cat([frames.axes - low * m, high * m - frames.axes], 1)
        beside = ((sides @ outline.mT) < 0).all(-1).any(-1)
        x, y = frames.axes.unbind(1)
        corners = torch.stack(
            [
                frames.middle + a[:, 0] * x + b[:, 1] * y
                for a in (low, high)
                for b in (low, high)
            ],
            1,
        )
        around = torch.linalg.cross(outline, outline.roll(-1, 0))
        beside |= ((corners @ around.mT) < 0).all(1).any(-1)
        return near[~beside].tolist()


def _outline(observation: Any, tolerance_deg: float) -> Tensor:
    """The corners ``(M, 3)`` of the smallest convex outline around an image, anticlockwise.

    They are unit-free vectors in ICRS. Between them, the border of the image is straight to
    the tolerance."""
    header = _observation_header_for_footprint(observation)
    wcs, (height, width) = _sky_wcs(header), _true_image_shape(header)
    if height <= 0 or width <= 0:
        raise ValueError("an observation has no shape")
    x0, x1, y0, y1 = -0.5, width - 0.5, -0.5, height - 0.5
    corners = torch.tensor(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=torch.float64
    )
    ra, dec = _spherical_union_center(_pixel_to_frame(wcs, corners, "ICRS", None))

    def flat(pixels: Tensor) -> Tensor:
        world = _pixel_to_frame(wcs, pixels, "ICRS", None)
        plane = _world_to_tangent_plane(world, center_ra_deg=ra, center_dec_deg=dec)
        return torch.stack(plane, -1)

    border = bounded_subdivide_boundary(
        tuple(corners), map_points=flat, tolerance=tolerance_deg, max_depth=20
    )
    hull = torch.tensor(
        _convex_hull([(x, y) for x, y in border.tolist()]), dtype=torch.float64
    )
    middle = torch.stack(lonlat_to_xyz(*hull.new_tensor([ra, dec])))
    return middle + hull.deg2rad() @ torch.stack(_east_north(middle))


def _east_north(at: Tensor) -> tuple[Tensor, Tensor]:
    """Unit vectors to the east and to the north at a position, itself a unit vector."""
    east = normalize(torch.stack([-at[1], at[0], torch.zeros_like(at[0])]), dim=0)
    return east, torch.linalg.cross(at, east)
