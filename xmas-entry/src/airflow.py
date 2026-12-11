"""Fit a locally affine velocity field with optional echo-time correction."""

import numpy as np
from scipy.interpolate import LSQBivariateSpline, RegularGridInterpolator
from scipy.spatial import cKDTree

from src.flow import velocity_field


def affine_velocity_field(position, velocity, bandwidth, echo_shift=0.0):
    """Interpolate fitted local intercepts on a grid covering the radar sweep."""
    low, high = position.min(axis=0), position.max(axis=0)
    if echo_shift:
        smooth = velocity_field(position, velocity, bandwidth)
        position = position - echo_shift * smooth(position)
    axes = tuple(
        np.linspace(start, end, 1 + int(np.ceil((end - start) / 0.4)))
        for start, end in zip(low, high)
    )
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    flattened = grid.reshape(-1, 2)
    tree = cKDTree(position)
    estimates = []
    for start in range(0, len(flattened), 256):
        centres = flattened[start:start + 256]
        distance, neighbours = tree.query(centres, k=np.arange(1, min(128, len(position)) + 1))
        weight = np.exp(-0.5 * (distance / bandwidth)**2)
        weight /= weight.sum(axis=1, keepdims=True)
        delta = (position[neighbours] - centres[:, None, :]) / bandwidth
        terms = np.concatenate((np.ones((*delta.shape[:2], 1)), delta), axis=2)
        weighted = terms.transpose(0, 2, 1) * weight[:, None, :]
        normal = weighted @ terms + np.diag((0.0, 0.06, 0.06))
        coefficients = np.linalg.solve(normal, weighted @ velocity[neighbours])
        estimates.append(coefficients[:, 0, :])
    values = np.concatenate(estimates).reshape(grid.shape)
    interpolate = RegularGridInterpolator(axes, values)

    def field(points):
        return interpolate(np.clip(points, low, high))

    return field


def spline_velocity_field(position, velocity, spacing=2.8):
    """Fit globally smooth bicubic velocities across the radar domain."""
    low, high = position.min(axis=0), position.max(axis=0)
    x, y = position.T
    knots = tuple(
        np.linspace(start, end, 2 + int((end - start) / spacing))[1:-1]
        for start, end in zip(low, high)
    )
    splines = [LSQBivariateSpline(x, y, component, *knots) for component in velocity.T]

    def field(points):
        x_query, y_query = np.clip(points, low, high).T
        return np.column_stack([spline.ev(x_query, y_query) for spline in splines])

    return field
