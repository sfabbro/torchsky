"""Sums along every straight line of an image, in ``N^2 log N`` additions.

This is the fast discrete Radon transform of Brady (1998), which Nir et al. (2018) use for
satellite trails. Two lines through neighbouring strips join to one through both, so the
sums over strips of 2, 4, 8, ... rows come one from the other. The strips are read as
shifted views of one buffer, without a copy and without an index, which is what makes it
fast on a processor and on a GPU alike.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn.functional as F
from torch import Tensor


def radon_levels(image: Tensor, first: int = 0) -> Iterator[tuple[int, Tensor]]:
    """Sums along all lines that move to the right by at most one column per row.

    Flip or transpose the image for the other three quarters of the directions.

    Args:
        image: ``(B, H, W)`` with ``H`` a power of two.
        first: the first level to return: strips of ``2**first`` rows.

    Yields:
        ``(h, sums)`` for ``h = 2**first, ..., H``, with ``sums`` of shape
        ``(B, H / h, h, W + h)``. The entry ``[b, s, d, c]`` sums strip ``s`` along the line
        that starts in its first row at column ``c - h`` and ends in its last row ``d``
        columns further. Beyond the image there are zeros.

    Raises:
        ValueError: if ``H`` is not a power of two.
    """
    batch, rows, columns = image.shape
    if rows < 1 or rows & (rows - 1):
        raise ValueError("the number of rows must be a power of two")
    sums = F.pad(image, (1, 0)).reshape(batch * rows, 1, columns + 1)
    if first == 0:
        yield 1, sums.view(batch, rows, 1, columns + 1)
    for level in range(1, rows.bit_length()):
        sums = _join(sums)
        height = 1 << level
        if level >= first:
            yield height, sums.view(batch, rows // height, height, columns + height)


def _join(sums: Tensor) -> Tensor:
    """Strips of ``h`` rows, ``(n, h, w)``, in pairs: ``(n / 2, 2 h, w + h)``.

    The line that moves ``2 a + b`` columns over both strips moves ``a`` in the first one and
    starts the second ``a + b`` columns further on."""
    strips, height, width = sums.shape
    wide = width + height
    if sums.requires_grad:
        padded = F.pad(sums, (height, 0))
        buffer = torch.cat((padded.reshape(-1), padded.new_zeros(wide)))
    else:
        buffer = sums.new_zeros(strips * height * wide + wide)
        padded = buffer[: strips * height * wide].view(strips, height, wide)
        padded[..., height:] = sums
    above = padded[0::2]
    # Row a of the second strip, read from column a + b on. What runs over the end of a row
    # reads the zeros at the start of the next one.
    size = (strips // 2, height, wide)
    step = (2 * height * wide, wide + 1, 1)
    start = height * wide
    below = [buffer.as_strided(size, step, start + b) for b in (0, 1)]
    if sums.requires_grad:
        pair = torch.stack((above + below[0], above + below[1]), 2)
        return pair.reshape(strips // 2, 2 * height, wide)
    joined = sums.new_empty(strips // 2, 2 * height, wide)
    torch.add(above, below[0], out=joined[:, 0::2])
    torch.add(above, below[1], out=joined[:, 1::2])
    return joined
