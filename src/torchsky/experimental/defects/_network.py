"""The network that tells cosmic rays and bad pixels from the light of the sky."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ...device import _to

#: Log odds are kept in one byte per pixel, in steps of one over this number.
STEPS = 16

_WEIGHTS = Path(__file__).resolve().parents[2] / "_data" / "defect_network.npz"
# The network needs a multiple of so many rows and columns, because of the three halvings.
_MULTIPLE = 8
# It sees so many more on each side, made up from those next to the border.
_BEYOND = 8


def pack(log_odds: Tensor) -> Tensor:
    """Log odds in one byte: steps of 1/16, up to eight either way."""
    return log_odds.mul(STEPS).round().clamp(-128, 127).to(torch.int8)


def stabilised(residual: Tensor, electrons: Tensor | float) -> Tensor:
    """The residual with noise of about one at any brightness: the transform of Anscombe.

    Args:
        residual: data minus sky, in units of the noise of the sky.
        electrons: that unit in electrons: the gain times the noise.
    """
    root = (1 + residual / electrons).clamp_min(0).sqrt()
    return 2 * electrons * (root - 1)


def _views(residual: Tensor, electrons: Tensor | float) -> Tensor:
    """What the network sees of a residual ``(H, W)``: three maps ``(3, H, W)``. The first one
    keeps the order of the brightest pixels, the second one spreads out those near the noise,
    and the third one has what stands out from the light round it, however bright that is.
    """
    even = stabilised(residual, electrons)
    # The mean of 5 by 5 pixels, in a form that takes half the time once it is compiled.
    near = F.pad(even[None], (2, 2, 2, 2), mode="replicate")[0]
    near = near[4:] + near[3:-1] + near[2:-2] + near[1:-3] + near[:-4]
    near = near[:, 4:] + near[:, 3:-1] + near[:, 2:-2] + near[:, 1:-3] + near[:, :-4]
    return torch.stack(
        (torch.asinh(even), (even / 4).clamp(-2, 2), torch.asinh(even - near / 25))
    )


def _layer(inputs: int, outputs: int, stride: int = 1, dilation: int = 1):
    layer = nn.Conv2d(inputs, outputs, 3, stride, dilation, dilation)
    return nn.Sequential(layer, nn.ReLU())


class DefectNetwork(nn.Module):
    """A small U-Net at half resolution: residual in, log odds of a sharp defect out.

    The weights that come with the package are the mean of two networks. The first one learned
    from cosmic rays of thin and of thick detectors, laid on simulated and real skies of every
    sharpness: those of 115 dark frames of MegaCam and 15 of GMOS, and of 210 images from
    the telescopes of Las Cumbres. The second one went on from there with real exposures of
    six cameras, on which the hits that are beyond doubt were dimmed or given more noise. The
    network says how likely a pixel is a cosmic ray or a bad pixel. Stars of a sharper camera
    than any in the training can fool it, which is why :func:`find_defects` checks its hits
    against the width of the stars.

    Args:
        slope: factor that calibrates the log odds.
        offset: what is added to them after that.
        usual_rate: share of the pixels above the sky that are hit in the images on which the
            log odds were calibrated.
    """

    def __init__(
        self, slope: float = 1.0, offset: float = 0.0, usual_rate: float = 1e-3
    ) -> None:
        super().__init__()
        self.slope, self.offset, self.usual_rate = slope, offset, usual_rate
        fine, middle, coarse = 32, 48, 64
        self.read = _layer(3 * 4, fine)
        self.fine = _layer(fine, fine)
        self.halve = _layer(fine, middle, stride=2)
        self.middle = _layer(middle, middle)
        self.quarter = _layer(middle, coarse, stride=2)
        self.width = nn.Linear(2, coarse)
        self.coarse = nn.ModuleList(
            _layer(coarse, coarse, dilation=d) for d in (1, 2, 4)
        )
        self.to_middle = nn.Conv2d(coarse, middle, 1)
        self.join_middle = _layer(middle, middle)
        self.to_fine = nn.Conv2d(middle, fine, 1)
        self.join_fine = _layer(fine, fine)
        self.write = nn.Conv2d(fine, 4, 1)

    @classmethod
    def load(
        cls,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> DefectNetwork:
        """The network with the weights that come with the package.

        Args:
            device: where to put it; the CPU if not given.
            dtype: precision; half precision where the device is quick at it if not given.

        Returns:
            The network, without gradients for its weights.
        """
        from ..learned import short

        place = torch.device(device or "cpu")
        with np.load(_WEIGHTS) as file:
            calibration = [float(v) for v in file["calibration"]]
            weights = {
                name: torch.from_numpy(file[name]).float()
                for name in file.files
                if name != "calibration"
            }
        network = cls(*calibration)
        network.load_state_dict(weights)
        network.requires_grad_(False)
        network = _to(network, place, short(place) if dtype is None else dtype)
        return network.to(memory_format=torch.channels_last)

    def forward(
        self, residual: Tensor, electrons: Tensor | float, fwhm: float | None
    ) -> Tensor:
        """Log odds that each pixel is a cosmic ray or a bad pixel.

        Args:
            residual: ``(H, W)`` data minus sky, in units of the noise of the sky.
            electrons: that unit in electrons, one number or a map of the same shape.
            fwhm: width of the stars in pixels, ``None`` if it is not known.

        Returns:
            ``(H, W)`` log odds in single precision, with a gradient in all inputs.
        """
        return self._log_odds(residual, electrons, self.describe(fwhm))

    def describe(self, fwhm: float | None) -> Tensor:
        """The width of the stars as the two numbers that the network reads."""
        known = [0.0, 0.0] if fwhm is None else [math.log2(fwhm / 4), 1.0]
        return self.write.weight.new_tensor([known])

    def _log_odds(
        self, residual: Tensor, electrons: Tensor | float, width: Tensor
    ) -> Tensor:
        rows, columns = residual.shape
        # A mirror beyond the borders: zeros would give a star that they cut a sharp edge.
        room = (_BEYOND, _BEYOND + -columns % _MULTIPLE)
        room += (_BEYOND, _BEYOND + -rows % _MULTIPLE)
        residual = F.pad(residual[None], room, mode="reflect")[0]
        if isinstance(electrons, Tensor) and electrons.ndim == 2:
            electrons = F.pad(electrons[None], room, mode="reflect")[0]
        maps = _views(residual, electrons)[None]
        maps = maps.to(self.write.weight.dtype)
        maps = maps.contiguous(memory_format=torch.channels_last)
        fine = self.read(F.pixel_unshuffle(maps, 2))
        fine = fine + self.fine(fine)
        middle = self.halve(fine)
        middle = middle + self.middle(middle)
        coarse = self.quarter(middle) + self.width(width)[:, :, None, None]
        for layer in self.coarse:
            coarse = coarse + layer(coarse)
        middle = middle + F.interpolate(self.to_middle(coarse), scale_factor=2)
        middle = middle + self.join_middle(middle)
        fine = fine + F.interpolate(self.to_fine(middle), scale_factor=2)
        fine = fine + self.join_fine(fine)
        out = F.pixel_shuffle(self.write(fine), 2)[0, 0, _BEYOND:, _BEYOND:]
        return out[:rows, :columns].float() * self.slope + self.offset

    def compiled(self, shape: tuple[int, int], path: str | Path) -> CompiledNetwork:
        """The same network, compiled ahead of time for detectors of one shape.

        This needs a C++ compiler. The result is a file that other processes, and machines
        of the same kind, load at once.

        Args:
            shape: rows and columns of the detector.
            path: file to write, ending in ``.pt2``. If it exists, it is read.

        Returns:
            A network to give to :func:`find_defects`.
        """
        return CompiledNetwork(self, shape, path)


class _Graph(nn.Module):
    """What is compiled: tensors in, one byte per pixel out."""

    def __init__(self, network: DefectNetwork) -> None:
        super().__init__()
        self.network = network

    def forward(self, residual: Tensor, electrons: Tensor, width: Tensor) -> Tensor:
        return pack(self.network._log_odds(residual, electrons, width))


def _digest(network: DefectNetwork) -> str:
    """A short name for the numbers that a network is made of."""
    total = hashlib.sha256(repr((network.slope, network.offset)).encode())
    for value in network.state_dict().values():
        total.update(value.float().cpu().numpy().tobytes())
    return total.hexdigest()[:16]


class CompiledNetwork:
    """A :class:`DefectNetwork` compiled for one shape. Other shapes run as they are.

    Args:
        network: the network.
        shape: rows and columns of the detector.
        path: file with the compiled graph, written if it does not exist.

    Raises:
        ValueError: if the file is of another network, shape or kind of device.
    """

    def __init__(
        self, network: DefectNetwork, shape: tuple[int, int], path: str | Path
    ) -> None:
        self.network, self.shape = network, tuple(shape)
        path, weight = Path(path), network.write.weight
        kind = f"{weight.dtype} on {weight.device.type}"
        made_of = f"{self.shape} {kind} {_digest(network)}"
        if not path.exists():
            example = (
                torch.zeros(self.shape, device=weight.device),
                torch.tensor(20.0, device=weight.device),
                network.describe(None),
            )
            program = torch.export.export(_Graph(network), example)
            torch._inductor.aoti_compile_and_package(
                program,
                package_path=str(path),
                inductor_configs={"aot_inductor.metadata": {"made_of": made_of}},
            )
        model = torch._inductor.aoti_load_package(str(path))
        if model.get_metadata().get("made_of") != made_of:
            raise ValueError(
                f"{path} was compiled from another network, or for another shape or "
                "kind of device. Give another path, or remove it to compile this network."
            )
        self._run: Callable[..., Tensor] = model

    @property
    def usual_rate(self) -> float:
        """Share of the pixels above the sky that are hit at the rate the log odds are for."""
        return self.network.usual_rate

    def packed(self, residual: Tensor, electrons: float, fwhm: float | None) -> Tensor:
        """Log odds in one byte per pixel, as :func:`pack` makes them."""
        if tuple(residual.shape) != self.shape:
            return packed(self.network, residual, electrons, fwhm)
        return self._run(
            residual, residual.new_tensor(electrons), self.network.describe(fwhm)
        )


def packed(
    network: DefectNetwork | CompiledNetwork,
    residual: Tensor,
    electrons: float,
    fwhm: float | None,
) -> Tensor:
    """Log odds of either kind of network in one byte per pixel."""
    if isinstance(network, CompiledNetwork):
        return network.packed(residual, electrons, fwhm)
    return pack(network(residual, electrons, fwhm))
