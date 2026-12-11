"""First contact between a straight path segment and circular delivery zones."""

import numpy as np


def first_entry(start, end, centres, radii):
    """Return each segment's first zone index, or len(radii) for no contact.

    start and end have shape (n, 2), centres has shape (k, 2), and radii
    has shape (k,). A shared first-contact time is resolved in zone order.
    """
    start = np.asarray(start, dtype=float)
    delta = np.asarray(end, dtype=float) - start
    centres = np.asarray(centres, dtype=float)
    radii = np.asarray(radii, dtype=float)
    length = np.hypot(delta[:, 0], delta[:, 1])
    direction = np.divide(
        delta, length[:, None], out=np.zeros_like(delta), where=length[:, None] > 0
    )
    first_distance = np.full(len(start), np.inf)
    result = np.full(len(start), len(radii), dtype=int)
    for zone, (centre, radius) in enumerate(zip(centres, radii)):
        dx, dy = (centre - start).T
        inside = np.hypot(dx, dy) <= radius
        # Project the centre onto the line. The first contact is half a
        # chord before this projection, provided the segment reaches it.
        along = dx * direction[:, 0] + dy * direction[:, 1]
        across = np.abs(dx * direction[:, 1] - dy * direction[:, 0])
        half_chord = np.sqrt(np.maximum(0, (radius - across) * (radius + across)))
        entry = np.where(inside, 0, along - half_chord)
        # Allow roundoff at tangencies and segment endpoints.
        tol = 8 * np.finfo(float).eps * (np.abs(dx) + np.abs(dy) + radius + length)
        hit = inside | (
            (length > 0) & (across <= radius + tol)
            & (entry >= -tol) & (entry <= length + tol)
        )
        earlier = hit & (entry < first_distance)
        first_distance[earlier] = entry[earlier]
        result[earlier] = zone
    return result
