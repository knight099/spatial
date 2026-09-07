from core.estimation.models import Covariance3D


def diagonal_uncertainty(x: float, y: float, z: float) -> Covariance3D:
    return Covariance3D(values=(x, 0, 0, 0, y, 0, 0, 0, z))
