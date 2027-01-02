"""The last step of a model that judges every nucleus locally first: what was called around it."""

import torch
from torch import Tensor, nn


def sums_around(
    values: Tensor, pos: Tensor, radii_um: tuple[float, ...], cell_um: float
) -> tuple[Tensor, Tensor]:
    """Per radius the sum of `values` over the OTHER nuclei within it and their number, (r, n).

    For the nuclei of one sample, on a grid by FFT, so a whole slide takes no neighbor lists:
    the distance is that between the cells of two nuclei and is off by up to a cell either way.
    """
    at = ((pos - pos.amin(0)) / cell_um).floor().long()
    h, w = (int(x) + 1 for x in at.amax(0))
    cell = at[:, 0] * w + at[:, 1]
    own = torch.stack([values, torch.ones_like(values)]).double()
    grid = own.new_zeros(2, h * w).index_add_(1, cell, own).view(2, h, w)
    m = int(max(radii_um) // cell_um)
    size = (h + m, w + m)  # room for the disk to wrap around into padding only
    spectrum = torch.fft.rfft2(grid, s=size)
    step = torch.arange(-m, m + 1, device=pos.device)
    dy, dx = torch.meshgrid(step, step, indexing="ij")
    found = []
    for radius in radii_um:
        inside = torch.hypot(dy.double(), dx.double()) * cell_um <= radius
        disk = grid.new_zeros(size)
        # a small sample can be smaller than the disk: cells that no pair reaches are left out
        reach = inside & (dy.abs() < h) & (dx.abs() < w)
        disk[dy[reach] % size[0], dx[reach] % size[1]] = 1
        summed = torch.fft.irfft2(spectrum * torch.fft.rfft2(disk), s=size)
        found.append(summed[:, :h, :w].reshape(2, -1)[:, cell] - own)
    total, n = torch.stack(found, dim=1)
    return total.clamp(min=0), n.round().clamp(min=0)


class CalledSurroundings(nn.Module):
    """Adds to the local logit of a nucleus what was called around it, with a fixed say.

    The surroundings enter as one number per radius, the log odds of the mean called
    probability of the other nuclei within it, and as nothing else: no feature of another
    nucleus reaches the score. Their mean is added with the factor `strength`; with 1 the
    surroundings have as much say as the nucleus itself. Neither the factor nor the radii are
    learned: the labels reward trust in the farthest tissue without a limit (see the config
    `radboud_rpv_local_first`). Only the scale and the offset of the sum are learned, which
    change no order. No gradient flows to the calls of the other nuclei, so a nucleus is judged
    for itself and never to help its neighbors.

    Args:
        radii_um: The radii.
        strength: The say of the surroundings; 0 leaves the order of the local logits.
        learned_scale: Learn the scale and the offset. Without it the layer holds no weights
            and can be put on a model that was trained without it.
        cell_um: Cells of the grid (`sums_around`).
        prior, prior_nuclei: Called probability and number of the nuclei added around each
            nucleus, for those with hardly any other nucleus within a radius.
        clip: The mean called probability is kept this far from 0 and 1.
    """

    def __init__(
        self,
        radii_um: list[float],
        strength: float = 1.0,
        learned_scale: bool = True,
        cell_um: float = 10.0,
        prior: float = 0.3,
        prior_nuclei: float = 0.5,
        clip: float = 1e-4,
    ) -> None:
        super().__init__()
        self.radii_um = tuple(float(r) for r in radii_um)
        assert self.radii_um, "no radius is named"
        self.cell_um, self.strength, self.clip = cell_um, strength, clip
        self.prior, self.prior_nuclei = prior, prior_nuclei
        self.learned_scale = learned_scale
        if learned_scale:
            self.log_scale = nn.Parameter(torch.zeros(1))
            self.offset = nn.Parameter(torch.zeros(1))

    def called(self, logits: Tensor, pos: Tensor) -> Tensor:
        """(n, radii): the log odds of the mean called probability around each nucleus."""
        total, n = sums_around(
            logits.detach().double().sigmoid(),
            pos.double(),
            self.radii_um,
            self.cell_um,
        )
        mean = (total + self.prior * self.prior_nuclei) / (n + self.prior_nuclei)
        return mean.clamp(self.clip, 1 - self.clip).logit().T.float()

    def forward(self, logits: Tensor, pos: Tensor, seq_lens: list[int]) -> Tensor:
        """`logits`: (n, 1), the local logits of the packed samples; `pos`: (n, 2), um."""
        called = [
            self.called(z.squeeze(-1), p).mean(dim=1, keepdim=True)
            for z, p in zip(logits.split(seq_lens), pos.split(seq_lens), strict=True)
        ]
        summed = logits.float() + self.strength * torch.cat(called)
        if self.learned_scale:
            summed = self.log_scale.exp() * summed + self.offset
        return summed
