"""Capacity-matched policy networks and framework-agnostic export (Stage 2).

`CurrentMLP` (Group A/B): 8 -> 256 -> 256 -> 2  = 68,610 params
`HistoryMLP` (Group C/D): 40 -> 242 -> 242 -> 2 = 69,214 params

Both use tanh hidden activations and a tanh-squashed action mean so that the
NumPy `FrozenMLPPolicy.act()` (used by Stages 4 and 5) reproduces the trained
deterministic policy exactly, with no JAX/PyTorch dependency on the robot host.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from env.interface_spec import (
    ACTION_DIM,
    HISTORY_OBS_DIM,
    OBS_DIM,
    count_mlp_params,
    save_policy_npz,
)


def build_mlp(in_dim: int, hidden_dims: Sequence[int], out_dim: int) -> Tuple[nn.ModuleList, nn.Linear]:
    """Build hidden layers with tanh activations and a linear output layer."""
    layers = nn.ModuleList()
    prev = in_dim
    for width in hidden_dims:
        layers.append(nn.Linear(prev, width))
        layers.append(nn.Tanh())
        prev = width
    head = nn.Linear(prev, out_dim)
    return layers, head


class ActorNetwork(nn.Module):
    """Squashed-Gaussian stochastic actor; deterministic export matches FrozenMLPPolicy."""

    def __init__(self, in_dim: int, hidden_dims: Sequence[int], action_dim: int = ACTION_DIM, init_log_std: float = -1.2) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.action_dim = int(action_dim)
        self.hidden_layers, self.mean_head = build_mlp(self.in_dim, self.hidden_dims, self.action_dim)
        self.output_tanh = nn.Tanh()
        self.log_std = nn.Parameter(torch.full((self.action_dim,), float(init_log_std)))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action mean in [-1, 1]^2 (matches exported NumPy policy)."""
        x = obs
        for layer in self.hidden_layers:
            x = layer(x)
        return self.output_tanh(self.mean_head(x))

    def sample(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a squashed-Gaussian action; return (action, log_prob, mean, raw_action)."""
        mean = self.forward(obs)
        std = torch.exp(self.log_std).clamp_min(1e-5)
        raw = mean + std * torch.randn_like(mean)
        action = torch.tanh(raw)
        # log p(a) = log N(z) - log |det(d tanh(z)/dz)|, with the standard 1e-6 guard.
        log_prob = -0.5 * ((raw - mean) / std).pow(2) - self.log_std - 0.5 * np.log(2.0 * np.pi)
        log_prob = log_prob - torch.log(1.0 - action.pow(2) + 1e-6)
        return action, log_prob.sum(dim=-1), mean, raw

    def evaluate_actions(self, obs: torch.Tensor, raw_actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Recompute log-prob and entropy of given (pre-tanh) gaussian samples."""
        mean = self.forward(obs)
        std = torch.exp(self.log_std).clamp_min(1e-5)
        log_prob = -0.5 * ((raw_actions - mean) / std).pow(2) - self.log_std - 0.5 * np.log(2.0 * np.pi)
        squashed = torch.tanh(raw_actions)
        log_prob = log_prob - torch.log(1.0 - squashed.pow(2) + 1e-6)
        entropy = (0.5 + 0.5 * np.log(2.0 * np.pi) + self.log_std).sum()
        return log_prob.sum(dim=-1), entropy

    def export_arrays(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Return float32 NumPy weights/biases of the deterministic actor MLP."""
        linear_layers = [m for m in self.hidden_layers if isinstance(m, nn.Linear)] + [self.mean_head]
        # PyTorch stores Linear.weight as (out, in); FrozenMLPPolicy expects (in, out).
        weights = [layer.weight.detach().cpu().numpy().T.astype(np.float32) for layer in linear_layers]
        biases = [layer.bias.detach().cpu().numpy().astype(np.float32) for layer in linear_layers]
        return weights, biases

    def save_npz(self, filepath: Path | str, *, group: str, seed: int, use_history: bool, history_len: int = 5) -> Path:
        weights, biases = self.export_arrays()
        return save_policy_npz(
            filepath,
            weights,
            biases,
            group=group,
            seed=seed,
            use_history=use_history,
            history_len=history_len,
            activation="tanh",
        )

    def param_count(self) -> int:
        weights, biases = self.export_arrays()
        return int(sum(w.size for w in weights) + sum(b.size for b in biases))


class CriticNetwork(nn.Module):
    """State-value network (not exported; actor capacity is the matched quantity)."""

    def __init__(self, in_dim: int, hidden_dims: Sequence[int] = (256, 256)) -> None:
        super().__init__()
        self.hidden_layers, self.value_head = build_mlp(int(in_dim), hidden_dims, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs
        for layer in self.hidden_layers:
            x = layer(x)
        return self.value_head(x).squeeze(-1)


class CurrentMLP(ActorNetwork):
    """Group A/B actor: 8-dim current observation."""

    def __init__(self, hidden_dims: Sequence[int] = (256, 256), init_log_std: float = -1.2) -> None:
        super().__init__(OBS_DIM, hidden_dims, init_log_std=init_log_std)


class HistoryMLP(ActorNetwork):
    """Group C/D actor: 40-dim stacked observation (K=5)."""

    def __init__(self, hidden_dims: Sequence[int] = (242, 242), init_log_std: float = -1.2) -> None:
        super().__init__(HISTORY_OBS_DIM, hidden_dims, init_log_std=init_log_std)


def build_actor(use_history: bool, hidden_dims: Sequence[int], init_log_std: float = -1.2) -> ActorNetwork:
    cls = HistoryMLP if use_history else CurrentMLP
    return cls(hidden_dims, init_log_std=init_log_std)


def expected_param_counts() -> Dict[str, int]:
    return {
        "CurrentMLP": count_mlp_params(OBS_DIM, (256, 256), ACTION_DIM),
        "HistoryMLP": count_mlp_params(HISTORY_OBS_DIM, (242, 242), ACTION_DIM),
    }
