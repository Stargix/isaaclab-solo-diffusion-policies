"""Terminal-plane timing with an actual forward crossing and lateral check."""
import math


def crossing(xy, path, dt, lateral_limit=0.15):
    if len(path) < 2 or dt <= 0:
        raise ValueError("path needs two points and positive time step")
    dx = path[-1][0] - path[-2][0]
    dy = path[-1][1] - path[-2][1]
    length = math.hypot(dx, dy)
    if not length:
        raise ValueError("last path segment has zero length")
    tx, ty = dx / length, dy / length
    def position(point):
        x, y = point[0] - path[-1][0], point[1] - path[-1][1]
        return x * tx + y * ty, -x * ty + y * tx
    for i in range(len(xy) - 1):
        a, la = position(xy[i])
        b, lb = position(xy[i + 1])
        if a < 0 <= b:
            fraction = -a / (b - a)
            if abs(la + fraction * (lb - la)) <= lateral_limit:
                # Samples are post-step, so the first sample is at dt.
                return (i + 1 + fraction) * dt
    return None
