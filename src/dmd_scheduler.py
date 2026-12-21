"""Zero-D2H-sync DMDStudentScheduler for LingBot-Video-MoE-DMD-30B-A3B.

Exact mathematical parity with `Robbyant/lingbot-video/lingbot_video/scheduling_dmd_student.py`:
  - 8 steps, flow_shift=3.0 -> warped sigmas
    [0.99999899, 0.95459503, 0.90011996, 0.83355546, 0.75037479,
     0.64346898, 0.50099897, 0.30167764, 0.0]
  - Steps with sigma >= high_noise_threshold (0.5): DDIM eta-ancestral (eta=1.0)
  - Steps with sigma < high_noise_threshold: deterministic Euler ODE
  - Eliminates the per-step `float(sigma)` D2H sync in upstream line 162 by
    precomputing CPU scalar floats in `set_timesteps()`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
import torch


def _ddim_ancestral_std_scalar(sigma: float, sigma_next: float, eta: float) -> float:
    s_t, n_t = 1.0 - sigma, sigma
    s_s, n_s = 1.0 - sigma_next, sigma_next
    denom_t = 1.0 / math.sqrt(s_t * s_t + n_t * n_t)
    denom_s = 1.0 / math.sqrt(s_s * s_s + n_s * n_s)
    ratio_sq = ((s_t * denom_t) / (s_s * denom_s + 1e-8)) ** 2
    inner = max(0.0, 1.0 - ratio_sq)
    std = eta * ((n_s * denom_s) / (n_t * denom_t + 1e-8)) * math.sqrt(inner) / (denom_s + 1e-8)
    return min(std, n_s)


@dataclass
class _SchedulerConfig:
    num_train_timesteps: int = 1000
    flow_shift: float = 3.0
    high_noise_threshold: float = 0.5
    ddim_eta: float = 1.0
    prediction_type: str = "flow_prediction"


@dataclass
class _SchedulerOutput:
    prev_sample: torch.Tensor


class FastDMDStudentScheduler:
    """Drop-in zero-sync replacement for official DMDStudentScheduler."""

    order = 1

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        flow_shift: float = 3.0,
        high_noise_threshold: float = 0.5,
        ddim_eta: float = 1.0,
        prediction_type: str = "flow_prediction",
    ) -> None:
        if prediction_type != "flow_prediction":
            raise ValueError(f"FastDMDStudentScheduler only supports flow_prediction, got {prediction_type!r}.")
        self.config = _SchedulerConfig(
            num_train_timesteps=num_train_timesteps,
            flow_shift=flow_shift,
            high_noise_threshold=high_noise_threshold,
            ddim_eta=ddim_eta,
            prediction_type=prediction_type,
        )
        s_min = 1.0 / num_train_timesteps
        self.sigma_min = flow_shift * s_min / (1.0 + (flow_shift - 1.0) * s_min)
        self.sigma_max = 1.0 - 1e-6
        self.sigmas: Optional[torch.Tensor] = None
        self.timesteps: Optional[torch.Tensor] = None
        self.num_inference_steps: Optional[int] = None
        self._step_index: Optional[int] = None
        self._cpu_sigmas: list[float] = []
        self._step_plan: list[tuple[bool, float, float, float, float]] = []

    @property
    def step_index(self) -> Optional[int]:
        return self._step_index

    def set_timesteps(
        self,
        num_inference_steps: Optional[int] = None,
        device: Union[str, torch.device, None] = None,
        sigmas: Optional[np.ndarray] = None,
        shift: Optional[float] = None,
        mu: Optional[float] = None,
    ) -> None:
        if sigmas is not None:
            raise ValueError("FastDMDStudentScheduler defines its own sigma grid.")
        if mu is not None:
            raise ValueError("FastDMDStudentScheduler does not support dynamic shifting (mu).")
        if num_inference_steps is None:
            raise ValueError("num_inference_steps is required.")
        shift_val = self.config.flow_shift if shift is None else float(shift)

        grid = np.linspace(1.0, 1.0 / self.config.num_train_timesteps, num_inference_steps + 1)[:-1]
        grid = shift_val * grid / (1.0 + (shift_val - 1.0) * grid)
        eps = 1e-6
        if np.fabs(grid[0] - 1.0) < eps:
            grid[0] -= eps
        timesteps = (grid * self.config.num_train_timesteps).copy()
        grid_f32 = np.concatenate([grid, [0.0]]).astype(np.float32)

        self.num_inference_steps = num_inference_steps
        self.sigmas = torch.from_numpy(grid_f32)
        self.timesteps = torch.from_numpy(timesteps).to(device=device, dtype=torch.int64)
        self._step_index = None

        # Precompute per-step scalar plan on CPU (zero D2H sync during step()).
        self._cpu_sigmas = [float(x) for x in grid_f32.tolist()]
        self._step_plan = []
        eta = float(self.config.ddim_eta)
        thresh = float(self.config.high_noise_threshold)
        for i in range(num_inference_steps):
            s = self._cpu_sigmas[i]
            s_next = self._cpu_sigmas[i + 1]
            is_high = s >= thresh
            if is_high:
                std = _ddim_ancestral_std_scalar(s, s_next, eta)
                c_x1 = math.sqrt(max(0.0, s_next * s_next - std * std))
                self._step_plan.append((True, s, s_next, std, c_x1))
            else:
                self._step_plan.append((False, s, s_next, 0.0, 0.0))

    def scale_model_input(self, sample: torch.Tensor, timestep=None) -> torch.Tensor:
        return sample

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Union[int, torch.Tensor],
        sample: torch.Tensor,
        return_dict: bool = True,
        generator: Optional[torch.Generator] = None,
        noise: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[_SchedulerOutput, Tuple[torch.Tensor]]:
        if self.sigmas is None or not self._step_plan:
            raise RuntimeError("Call set_timesteps before step.")
        if self._step_index is None:
            self._step_index = 0

        is_high, s, s_next, std, c_x1 = self._step_plan[self._step_index]
        v = model_output.float()
        z = sample.float()

        if is_high:
            x0 = z - s * v
            x1 = z + (1.0 - s) * v
            prev_mean = x0 * (1.0 - s_next) + x1 * c_x1
            if noise is not None:
                step_noise = noise if (noise.device == v.device and noise.dtype == v.dtype) else noise.to(device=v.device, dtype=v.dtype)
            elif generator is not None and generator.device.type != v.device.type:
                step_noise = torch.randn(v.shape, generator=generator, device=generator.device, dtype=v.dtype).to(v.device)
            else:
                step_noise = torch.randn(v.shape, generator=generator, device=v.device, dtype=v.dtype)
            prev_sample = prev_mean + std * step_noise
        else:
            prev_sample = z + (s_next - s) * v

        self._step_index += 1
        if not return_dict:
            return (prev_sample,)
        return _SchedulerOutput(prev_sample=prev_sample)
