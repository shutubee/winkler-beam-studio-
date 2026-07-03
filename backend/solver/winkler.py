from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Sequence

import numpy as np


Support = Literal["fixed", "pinned", "free"]


@dataclass
class PointLoad:
    """Concentrated vertical load.

    Parameters
    ----------
    P:
        Load magnitude in N. Downward positive.
    x:
        Position along beam in m.
    """

    P: float
    x: float


@dataclass
class UniformLoad:
    """Uniformly distributed load over [x_start, x_end].

    Parameters
    ----------
    q:
        Load intensity in N/m. Downward positive.
    x_start:
        Start position in m.
    x_end:
        End position in m.
    """

    q: float
    x_start: float
    x_end: float


@dataclass
class WinklerBeam:
    """Finite beam on Winkler foundation.

    Parameters
    ----------
    length:
        Beam length L in m.
    EI:
        Flexural rigidity in N*m^2.
    k:
        Winkler foundation modulus in N/m^2 for this 1D beam equation,
        meaning foundation reaction per unit beam length per unit deflection.
        Can be a scalar or a callable k(x).
    n:
        Number of grid nodes.
    left:
        Left boundary support: "fixed", "pinned", or "free".
    right:
        Right boundary support: "fixed", "pinned", or "free".
    """

    length: float
    EI: float
    k: float | Callable[[np.ndarray], np.ndarray]
    n: int = 201
    left: Support = "free"
    right: Support = "free"
    point_loads: list[PointLoad] = field(default_factory=list)
    uniform_loads: list[UniformLoad] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.length <= 0:
            raise ValueError("length must be positive.")
        if self.EI <= 0:
            raise ValueError("EI must be positive.")
        if self.n < 7:
            raise ValueError("n must be at least 7 for fourth-order finite differences.")
        if self.left not in {"fixed", "pinned", "free"}:
            raise ValueError("left support must be fixed, pinned, or free.")
        if self.right not in {"fixed", "pinned", "free"}:
            raise ValueError("right support must be fixed, pinned, or free.")

    @property
    def x(self) -> np.ndarray:
        return np.linspace(0.0, self.length, self.n)

    @property
    def dx(self) -> float:
        return self.length / (self.n - 1)

    def add_point_load(self, P: float, x: float) -> None:
        if not (0.0 <= x <= self.length):
            raise ValueError("point load position must lie within the beam length.")
        self.point_loads.append(PointLoad(P=P, x=x))

    def add_uniform_load(self, q: float, x_start: float = 0.0, x_end: float | None = None) -> None:
        if x_end is None:
            x_end = self.length
        if not (0.0 <= x_start <= x_end <= self.length):
            raise ValueError("uniform load interval must satisfy 0 <= x_start <= x_end <= length.")
        self.uniform_loads.append(UniformLoad(q=q, x_start=x_start, x_end=x_end))

    def foundation_array(self) -> np.ndarray:
        x = self.x
        if callable(self.k):
            k_values = np.asarray(self.k(x), dtype=float)
            if k_values.shape != x.shape:
                raise ValueError("callable k(x) must return an array with shape (n,).")
            return k_values
        return np.full(self.n, float(self.k), dtype=float)

    def load_array(self) -> np.ndarray:
        """Return nodal equivalent distributed load q(x) in N/m."""
        x = self.x
        dx = self.dx
        q = np.zeros(self.n, dtype=float)

        for ul in self.uniform_loads:
            mask = (x >= ul.x_start) & (x <= ul.x_end)
            q[mask] += ul.q

        # Approximate point load as a concentrated load spread over one grid cell.
        for pl in self.point_loads:
            idx = int(np.argmin(np.abs(x - pl.x)))
            q[idx] += pl.P / dx

        return q

    def solve(self) -> dict[str, np.ndarray | float | str]:
        """Solve for deflection, rotation, moment, shear, and reaction.

        Returns
        -------
        dict
            Contains x, w, theta, M, V, reaction, q, k, dx, EI.
        """
        n = self.n
        dx = self.dx
        EI = self.EI
        k_values = self.foundation_array()
        q = self.load_array()

        A = np.zeros((n, n), dtype=float)
        b = np.zeros(n, dtype=float)

        # Interior fourth-derivative equation:
        # EI * (w[i-2] - 4w[i-1] + 6w[i] - 4w[i+1] + w[i+2]) / dx^4 + k[i]w[i] = q[i]
        c = EI / dx**4
        for i in range(2, n - 2):
            A[i, i - 2] = c
            A[i, i - 1] = -4.0 * c
            A[i, i] = 6.0 * c + k_values[i]
            A[i, i + 1] = -4.0 * c
            A[i, i + 2] = c
            b[i] = q[i]

        self._apply_left_boundary(A, b)
        self._apply_right_boundary(A, b)

        w = np.linalg.solve(A, b)

        theta = np.gradient(w, dx, edge_order=2)
        curvature = np.gradient(theta, dx, edge_order=2)
        third_derivative = np.gradient(curvature, dx, edge_order=2)

        # With downward deflection positive, these are internal-resultant conventions.
        M = -EI * curvature
        V = -EI * third_derivative
        reaction = k_values * w

        return {
            "x": self.x,
            "w": w,
            "theta": theta,
            "M": M,
            "V": V,
            "reaction": reaction,
            "q": q,
            "k": k_values,
            "dx": dx,
            "EI": EI,
            "left": self.left,
            "right": self.right,
        }

    def _set_row(self, A: np.ndarray, b: np.ndarray, row: int, coefficients: Sequence[tuple[int, float]], rhs: float = 0.0) -> None:
        A[row, :] = 0.0
        for col, value in coefficients:
            A[row, col] = value
        b[row] = rhs

    def _apply_left_boundary(self, A: np.ndarray, b: np.ndarray) -> None:
        dx = self.dx

        if self.left == "fixed":
            # w(0) = 0
            self._set_row(A, b, 0, [(0, 1.0)])
            # theta(0) = 0, second-order forward difference:
            # (-3w0 + 4w1 - w2)/(2dx) = 0
            self._set_row(A, b, 1, [(0, -3.0 / (2 * dx)), (1, 4.0 / (2 * dx)), (2, -1.0 / (2 * dx))])

        elif self.left == "pinned":
            # w(0) = 0
            self._set_row(A, b, 0, [(0, 1.0)])
            # M(0) = 0 -> w_second_derivative(0) = 0.
            self._set_row(A, b, 1, [(0, 2.0 / dx**2), (1, -5.0 / dx**2), (2, 4.0 / dx**2), (3, -1.0 / dx**2)])

        elif self.left == "free":
            # M(0) = 0 -> w_second_derivative(0) = 0.
            self._set_row(A, b, 0, [(0, 2.0 / dx**2), (1, -5.0 / dx**2), (2, 4.0 / dx**2), (3, -1.0 / dx**2)])
            # V(0) = 0 -> w_third_derivative(0) = 0.
            self._set_row(
                A,
                b,
                1,
                [
                    (0, -5.0 / (2 * dx**3)),
                    (1, 18.0 / (2 * dx**3)),
                    (2, -24.0 / (2 * dx**3)),
                    (3, 14.0 / (2 * dx**3)),
                    (4, -3.0 / (2 * dx**3)),
                ],
            )

    def _apply_right_boundary(self, A: np.ndarray, b: np.ndarray) -> None:
        dx = self.dx
        n = self.n

        if self.right == "fixed":
            # w(L) = 0
            self._set_row(A, b, n - 1, [(n - 1, 1.0)])
            # theta(L) = 0, second-order backward difference.
            self._set_row(
                A,
                b,
                n - 2,
                [
                    (n - 1, 3.0 / (2 * dx)),
                    (n - 2, -4.0 / (2 * dx)),
                    (n - 3, 1.0 / (2 * dx)),
                ],
            )

        elif self.right == "pinned":
            # w(L) = 0
            self._set_row(A, b, n - 1, [(n - 1, 1.0)])
            # M(L) = 0 -> w_second_derivative(L) = 0.
            self._set_row(
                A,
                b,
                n - 2,
                [
                    (n - 1, 2.0 / dx**2),
                    (n - 2, -5.0 / dx**2),
                    (n - 3, 4.0 / dx**2),
                    (n - 4, -1.0 / dx**2),
                ],
            )

        elif self.right == "free":
            # M(L) = 0 -> w_second_derivative(L) = 0.
            self._set_row(
                A,
                b,
                n - 1,
                [
                    (n - 1, 2.0 / dx**2),
                    (n - 2, -5.0 / dx**2),
                    (n - 3, 4.0 / dx**2),
                    (n - 4, -1.0 / dx**2),
                ],
            )
            # V(L) = 0 -> w_third_derivative(L) = 0.
            self._set_row(
                A,
                b,
                n - 2,
                [
                    (n - 1, 5.0 / (2 * dx**3)),
                    (n - 2, -18.0 / (2 * dx**3)),
                    (n - 3, 24.0 / (2 * dx**3)),
                    (n - 4, -14.0 / (2 * dx**3)),
                    (n - 5, 3.0 / (2 * dx**3)),
                ],
            )


def solve_simple_beam(
    length: float,
    EI: float,
    k: float,
    point_loads: Sequence[tuple[float, float]] | None = None,
    uniform_load: float | None = None,
    left: Support = "pinned",
    right: Support = "pinned",
    n: int = 201,
) -> dict[str, np.ndarray | float | str]:
    """Convenience wrapper for quick examples."""
    beam = WinklerBeam(length=length, EI=EI, k=k, n=n, left=left, right=right)

    if uniform_load is not None:
        beam.add_uniform_load(uniform_load)

    if point_loads:
        for P, x in point_loads:
            beam.add_point_load(P, x)

    return beam.solve()


if __name__ == "__main__":
    # Example: simply supported beam on Winkler foundation with a midspan point load.
    result = solve_simple_beam(
        length=10.0,
        EI=30e6,
        k=5e6,
        point_loads=[(100e3, 5.0)],
        left="pinned",
        right="pinned",
        n=201,
    )

    x = result["x"]
    w = result["w"]
    M = result["M"]

    print("Winkler beam demo")
    print(f"Max deflection: {np.max(w):.6e} m at x = {x[np.argmax(w)]:.3f} m")
    print(f"Max abs moment: {np.max(np.abs(M)):.6e} N*m")
