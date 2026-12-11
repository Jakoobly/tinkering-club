"""Simulate curved routes with time-varying speed and turn deviations."""

import numpy as np

from src.flow import HORIZON, STEP
from src.latent import LATENT_SEED, TURN_SCALES, posterior_motion
from src.zones import first_entry


def dynamic_routes(position, velocity, centres, radii, field, covariance, timescales, *, look_ahead=0.65):
    """Use a radar-conditioned starting state and mean-reverting motion errors."""
    steps = round(HORIZON / STEP)
    draw_count = 32
    random = np.random.default_rng(LATENT_SEED + 1)
    half = random.standard_normal((steps + 1, draw_count // 2, 2))
    innovations = np.concatenate((half, -half), axis=1)
    scales = np.broadcast_to(TURN_SCALES, (len(position), 2))
    mean, factor = posterior_motion(field(position), velocity, covariance, "turn", scales)
    persistence = np.exp(-STEP / np.asarray(timescales))
    variation = np.sqrt(1 - persistence**2)
    all_features, all_rates = [], []
    for start in range(0, len(position), 128):
        indexes = slice(start, start + 128)
        origins = position[indexes]
        current = np.repeat(origins, draw_count, axis=0)
        contact = first_entry(current, current, centres, radii)
        minute = np.where(contact < len(radii), 0.0, HORIZON + STEP)
        clearance = np.linalg.norm(current[:, None, :] - centres, axis=2) - radii
        effects = mean[indexes, None, :] + np.einsum("nij,kj->nki", factor[indexes], innovations[0])

        for step in range(steps):
            flat_effects = effects.reshape(-1, 2)
            speed = np.clip(1 + TURN_SCALES[0] * flat_effects[:, :1], 0.20, 2.2)
            turn = np.clip(TURN_SCALES[1] * flat_effects[:, 1:], -0.75, 0.75)
            current_field = field(current)
            tangent = speed * current_field + turn * current_field[:, ::-1] * (-1, 1)
            midpoint = current + (STEP / 2 + look_ahead) * tangent
            midpoint_field = field(midpoint)
            advance = speed * midpoint_field + turn * midpoint_field[:, ::-1] * (-1, 1)
            end = current + STEP * advance
            active = np.flatnonzero(contact == len(radii))
            contact[active] = first_entry(current[active], end[active], centres, radii)
            minute[active[contact[active] < len(radii)]] = (step + 1) * STEP
            clearance = np.minimum(clearance, np.linalg.norm(end[:, None, :] - centres, axis=2) - radii)
            current = end
            effects = persistence * effects + variation * innovations[step + 1]

        shape = (len(origins), draw_count)
        onehot = np.eye(len(radii) + 1)[contact].reshape(*shape, -1)
        times = minute.reshape(shape)
        clearances = clearance.reshape(*shape, -1)
        rates = onehot.mean(axis=1)
        early = (onehot[:, :, :-1] * (times[:, :, None] <= 20)).mean(axis=1)
        all_rates.append(rates)
        all_features.append(np.column_stack((
            rates[:, :-1], early, times.mean(axis=1), clearances.mean(axis=1),
            (clearances < 1).mean(axis=1),
        )))
    return np.concatenate(all_features), np.concatenate(all_rates)
