"""Reconstruct curved paths from the velocity field seen in the radar sweep."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from src.zones import first_entry


STEP = 0.5
HORIZON = 30


def velocity_field(position, velocity, bandwidth):
    """Interpolate kernel-averaged velocities, keeping boundary values outside the sweep."""
    axes = tuple(
        np.linspace(low, high, 1 + int(np.ceil((high - low) / 0.4)))
        for low, high in zip(position.min(axis=0), position.max(axis=0))
    )
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    distance, neighbours = cKDTree(position).query(grid, k=min(128, len(position)))
    weights = np.exp(-0.5 * (distance / bandwidth)**2)
    values = np.sum(weights[..., None] * velocity[neighbours], axis=-2)
    values /= weights.sum(axis=-1, keepdims=True)
    interpolate = RegularGridInterpolator(axes, values, bounds_error=False)
    low, high = position.min(axis=0), position.max(axis=0)

    def field(points):
        return interpolate(np.clip(points, low, high))

    return field


def simulate_flow(
    position, velocity, centres, radii, field, look_ahead, persistence=0,
    *, drift=None, speed_scale=1.0,
):
    """Track first contact and closest approaches over consecutive curved-path segments."""
    current = position.copy()
    outcome = first_entry(current, current, centres, radii)
    contact_minute = np.where(outcome < len(radii), 0.0, HORIZON + STEP)
    clearance = np.linalg.norm(current[:, None, :] - centres, axis=2) - radii
    initial_offset = persistence * (velocity - field(position))
    for step in range(round(HORIZON / STEP)):
        active = np.flatnonzero(outcome == len(radii))
        offset = initial_offset * np.exp(-step * STEP / 4)
        if drift is not None:
            offset += drift * np.exp(-step * STEP / 12)
        midpoint = current + (STEP / 2 + look_ahead) * (speed_scale * field(current) + offset)
        end = current + STEP * (speed_scale * field(midpoint) + offset)
        outcome[active] = first_entry(current[active], end[active], centres, radii)
        contact_minute[active[outcome[active] < len(radii)]] = (step + 1) * STEP
        clearance = np.minimum(clearance, np.linalg.norm(end[:, None, :] - centres, axis=2) - radii)
        current = end
    return outcome, contact_minute, clearance


def flow_features(position, velocity, centres, radii, fleet_position, fleet_velocity):
    """Summarize route sensitivity to smoothing, echo lag and initial motion."""
    settings = {
        0.65: ((0.0, 0.0), (0.65, 0.0)),
        0.95: ((0.65, 0.0), (0.65, 0.5), (1.3, 0.0)),
        1.4: ((0.65, 0.0), (1.3, 0.5)),
    }
    contacts = []
    contact_minutes = []
    clearances = []
    for bandwidth, variants in settings.items():
        field = velocity_field(fleet_position, fleet_velocity, bandwidth)
        if bandwidth == 0.95:
            local_velocity = field(position)
        for look_ahead, persistence in variants:
            outcome, minute, clearance = simulate_flow(
                position, velocity, centres, radii, field, look_ahead, persistence
            )
            contacts.append(outcome)
            contact_minutes.append(minute)
            clearances.append(clearance)

    contact_rates = np.eye(len(radii) + 1)[contacts].mean(axis=0)
    speed = np.linalg.norm(local_velocity, axis=1)
    heading = local_velocity / np.hypot(speed[:, None], 0.3)
    difference = velocity - local_velocity
    along = np.sum(heading * difference, axis=1)
    across = heading[:, 0] * difference[:, 1] - heading[:, 1] * difference[:, 0]
    mean_minute = np.mean(contact_minutes, axis=0)
    features = np.column_stack((
        contact_rates[:, :-1], mean_minute,
        np.mean(clearances, axis=0), speed, along, across, np.linalg.norm(difference, axis=1),
    ))
    return features, contact_rates, mean_minute
