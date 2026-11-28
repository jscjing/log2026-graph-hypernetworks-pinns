"""Deterministic collocation sampling with explicit coordinate bounds and RNG."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .physics import PhysicsBatch


def make_cpu_generator(seed: int) -> torch.Generator:
    """Return an explicitly seeded CPU RNG for reproducible sampling."""

    if seed < 0:
        raise ValueError("seed must be non-negative")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def sample_box(
    n_points: int,
    bounds: Sequence[tuple[float, float]],
    *,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Sample a uniform coordinate box, returning shape ``[n_points,n_axes]``."""

    if n_points <= 0:
        raise ValueError("n_points must be positive")
    if not bounds or any(not low < high for low, high in bounds):
        raise ValueError("Each coordinate bound must satisfy low < high")
    unit = torch.rand((n_points, len(bounds)), generator=generator, dtype=dtype, device="cpu")
    lows = torch.tensor([low for low, _ in bounds], dtype=dtype)
    spans = torch.tensor([high - low for low, high in bounds], dtype=dtype)
    return (lows + unit * spans).to(device=device)


def sample_xt_physics_batch(
    *,
    n_interior: int,
    n_initial: int,
    n_periodic: int,
    x_bounds: tuple[float, float],
    t_bounds: tuple[float, float],
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device | str,
) -> PhysicsBatch:
    """Sample a 1-D space/time batch with ``(x,t)`` column order.

    Coordinates are nondimensional unless callers give dimensional bounds. The
    initial set uses ``t=t_bounds[0]``. Periodic pairs share sampled time and use
    the two spatial endpoints.
    """

    interior = sample_box(
        n_interior, (x_bounds, t_bounds), generator=generator, dtype=dtype, device=device
    )
    initial = None
    if n_initial > 0:
        initial = sample_box(
            n_initial, (x_bounds, t_bounds), generator=generator, dtype=dtype, device=device
        )
        initial[:, 1] = t_bounds[0]
    periodic_left = periodic_right = None
    if n_periodic > 0:
        times = sample_box(
            n_periodic,
            (t_bounds,),
            generator=generator,
            dtype=dtype,
            device=device,
        )
        periodic_left = torch.cat((torch.full_like(times, x_bounds[0]), times), dim=1)
        periodic_right = torch.cat((torch.full_like(times, x_bounds[1]), times), dim=1)
    return PhysicsBatch(interior, initial, periodic_left, periodic_right)


def sample_xt_physics_batch_global(
    *,
    n_interior: int,
    n_initial: int,
    n_periodic: int,
    x_bounds: tuple[float, float],
    t_bounds: tuple[float, float],
    dtype: torch.dtype,
    device: torch.device | str,
) -> PhysicsBatch:
    """Sample the submitted CDR draw order from the global device RNG.

    The executed CDR path draws interior ``x``, interior ``t``, initial ``x``,
    then periodic ``t`` as four separate tensors. It uses PyTorch's global RNG
    on the default execution device and does not draw unused initial-time
    coordinates. This function deliberately has no generator argument.
    """

    for name, count in (
        ("n_interior", n_interior),
        ("n_initial", n_initial),
        ("n_periodic", n_periodic),
    ):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if n_interior == 0:
        raise ValueError("n_interior must be positive")
    if not x_bounds[0] < x_bounds[1] or not t_bounds[0] < t_bounds[1]:
        raise ValueError("coordinate bounds must be strictly increasing")

    resolved_device = torch.device(device)

    def uniform_column(count: int, bounds: tuple[float, float]) -> torch.Tensor:
        unit = torch.rand((count, 1), dtype=dtype, device=resolved_device)
        return bounds[0] + (bounds[1] - bounds[0]) * unit

    interior_x = uniform_column(n_interior, x_bounds)
    interior_t = uniform_column(n_interior, t_bounds)
    interior = torch.cat((interior_x, interior_t), dim=1)

    initial = None
    if n_initial:
        initial_x = uniform_column(n_initial, x_bounds)
        initial_t = torch.full_like(initial_x, t_bounds[0])
        initial = torch.cat((initial_x, initial_t), dim=1)

    periodic_left = periodic_right = None
    if n_periodic:
        periodic_t = uniform_column(n_periodic, t_bounds)
        periodic_left = torch.cat((torch.full_like(periodic_t, x_bounds[0]), periodic_t), dim=1)
        periodic_right = torch.cat((torch.full_like(periodic_t, x_bounds[1]), periodic_t), dim=1)
    return PhysicsBatch(interior, initial, periodic_left, periodic_right)
