"""Nominal planar path obtained from the expert's body-frame commands."""
import numpy as np


def integrate(commands, dt):
    """Integrate piecewise-constant (vx, vy, yaw rate) from zero pose."""
    vx, vy, wz = np.asarray(commands, dtype=np.float64).T
    turn = wz * dt
    yaw = np.r_[0., np.cumsum(turn)]
    angle = yaw[:-1] + turn / 2
    scale = dt * np.sinc(turn / (2 * np.pi))
    delta = scale * (vx + 1j * vy) * np.exp(1j * angle)
    z = np.r_[0j, np.cumsum(delta)]
    return np.column_stack((z.real, z.imag, np.zeros(len(z)))), yaw
