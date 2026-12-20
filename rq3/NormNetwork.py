# NormNetwork.py
"""A batch of small neural networks that are trained together: each one learns the expected MLU and its SD at an age."""
from __future__ import annotations

import math

import torch


class NormNetwork(torch.nn.Module):
    """Many small networks of the same shape, kept side by side so that they can be trained in one go.

    Each network gets an age and gives two numbers: the expected MLU at that age (the mean) and the log of the SD
    (the log keeps the SD above 0). Both are in z units (MLU and age scaled by NormModel), not in morphemes.
    Shape of one network: age -> `layers` hidden layers of `units` units (tanh) -> mean and log SD.

    The networks share nothing: each has its own weights, its own random start and its own loss.
    """

    def __init__(self, models: int, layers: int, units: int, generator: torch.Generator):
        """Make the networks with random starting weights.

        The starting weights are drawn as PyTorch draws them for a Linear layer: uniform between -1/sqrt(inputs)
        and +1/sqrt(inputs).

        Args:
            models: How many networks.
            layers: Hidden layers per network.
            units: Units per hidden layer.
            generator: The random number generator (seeded by NormModel, so a run can be repeated).
        """
        super().__init__()
        sizes = [1] + [units] * layers + [2]
        self.weights = torch.nn.ParameterList()
        self.biases = torch.nn.ParameterList()
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            bound = 1 / math.sqrt(n_in)
            self.weights.append(torch.nn.Parameter((torch.rand(models, n_in, n_out, generator=generator) * 2 - 1)
                                                   * bound))
            self.biases.append(torch.nn.Parameter((torch.rand(models, 1, n_out, generator=generator) * 2 - 1)
                                                  * bound))

    def forward(self, age: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Give every network's mean and log SD for every age.

        Args:
            age: The ages in z units, shape (samples,).

        Returns:
            The means and the log SDs in z units, each of shape (networks, samples).
        """
        h = age.reshape(1, -1, 1).expand(len(self.weights[0]), -1, -1)     # (networks, samples, 1)
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = torch.baddbmm(b, h, w)                                       # b + h @ w, for each network
            if i < last:
                h = torch.tanh(h)
        return h[..., 0], h[..., 1]
