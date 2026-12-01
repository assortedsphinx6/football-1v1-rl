"""Event times on one linear ball/keeper segment, as fractions of a step."""

from math import sqrt


# Tolerances for roundoff only: squared-distance comparisons in m², time in step fractions.
DISTANCE_SQ_ATOL = 1e-12
TIME_ATOL = 1e-12


def contact_fraction(relative_start, relative_delta, radius):
    """Earliest entry into a closed disc, including overlap and tangency."""
    r, d = relative_start, relative_delta
    outside = float(r @ r) - radius * radius
    if outside <= DISTANCE_SQ_ATOL:
        return 0.0
    speed_sq = float(d @ d)
    approach = -float(r @ d)
    if speed_sq == 0 or approach <= 0:
        return None
    # Test the closest point on the *line*. The early root must also lie on the segment.
    closest = r + (approach / speed_sq) * d
    clearance = radius * radius - float(closest @ closest)
    if clearance < -DISTANCE_SQ_ATOL:
        return None
    # Rationalized early quadratic root avoids cancellation at near-start contacts.
    u = outside / (approach + sqrt(speed_sq * max(0.0, clearance)))
    if u <= 1 + TIME_ATOL:
        return min(u, 1.0)
    return None


def field_crossing(start, delta, cfg, target_y=None):
    """First outward plane crossing. A stationary or inward-facing edge is playable."""
    events = []
    for axis, lower, upper in (
        (0, 0.0, cfg.length),
        (1, -cfg.half_width, cfg.half_width),
    ):
        if delta[axis] == 0:
            continue
        boundary = upper if delta[axis] > 0 else lower
        u = (boundary - start[axis]) / delta[axis]
        if 0 <= u <= 1 + TIME_ATOL:
            point = start + u * delta
            point[axis] = boundary
            outcome = "miss"
            if axis == 0 and delta[0] > 0:
                # A direct shot defines its straight line by a point on this plane.
                # Reuse that exact endpoint to avoid roundoff changing strict post equality.
                if target_y is not None:
                    point[1] = target_y
                if abs(point[1]) < cfg.goal_half_width:
                    outcome = "goal"
            events.append((min(float(u), 1.0), outcome, point))
    return min(events, key=lambda event: event[0]) if events else None


def first_event(contact, crossing, shot):
    if crossing is not None:
        u, outcome, _ = crossing
        # Only a legal goal wins a contact tie. At an exit/post tie the closed reach saves.
        if (
            contact is None
            or u < contact - TIME_ATOL
            or (outcome == "goal" and u <= contact + TIME_ATOL)
        ):
            return u, outcome
    if contact is not None:
        return contact, "save" if shot else "interception"
    return 1.0, "ongoing"
