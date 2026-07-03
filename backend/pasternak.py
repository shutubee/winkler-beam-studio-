"""
pasternak.py

Finite-difference starter solver for Euler-Bernoulli beams on a Pasternak
two-parameter elastic foundation.

Sign convention:
- Downward loads are positive.
- Downward deflection is positive.
- Governing prototype equation:
      EI * fourth_derivative(w) - Gp(x) * second_derivative(w) + k(x) * w = q(x)

Where:
- k(x) is the Winkler normal spring parameter.
- Gp(x) is the Pasternak shear-layer parameter.

Important:
This is a prototype/pre-FEM educational solver for WinklerBeam Studio.
For code-grade structural design, benchmark against closed-form solutions,
textbook cases, FEM, and project-specific soil/track/foundation assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Sequence

import numpy as np


Support = Literal["fixed", "pinned", "free"]


@dataclass
class PointLoad:
    """Concentrated vertical load."""

    P: float
    x: float


@dataclass
class UniformLoad:
    """Uniformly distributed load over [x_start, x_end]."""

    q: float
    x_start: float
    x_end: float


@dataclass
class PasternakBeam:
    """Finite beam on a Pasternak elastic foundation.

    The implementation uses simple finite-difference boundary rows. The free-end
    boundary condition is the classical beam free-end condition used in the first
    prototype. A later advanced version should add Pasternak-modified natural
    boundary conditions where needed.
    """

    length: float
    EI: float
    k: float | Callable[[np.ndarray], np.ndarray]
    Gp: float | Callable[[np.ndarray], np.ndarray]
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

    def _parameter_array(
        self,
        value: float | Callable[[np.ndarray], np.ndarray],
        name: str,
    ) -> np.ndarray:
        x = self.x
        if callable(value):
            arr = np.asarray(value(x), dtype=float)
            if arr.shape != x.shape:
                raise ValueError(f"callable {name}(x) must return an array with shape (n,).")
            return arr
        return np.full(self.n, float(value), dtype=float)

    def foundation_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return self._parameter_array(self.k, "k"), self._parameter_array(self.Gp, "Gp")

    def load_array(self) -> np.ndarray:
        """Return nodal equivalent distributed load q(x) in N/m."""
        x = self.x
        dx = self.dx
        q = np.zeros(self.n, dtype=float)

        for ul in self.uniform_loads:
            mask = (x >= ul.x_start) & (x <= ul.x_end)
            q[mask] += ul.q

        for pl in self.point_loads:
            idx = int(np.argmin(np.abs(x - pl.x)))
            q[idx] += pl.P / dx

        return q

    def solve(self) -> dict[str, np.ndarray | float | str]:
        """Solve for deflection, rotation, moment, shear, and foundation reaction."""
        n = self.n
        dx = self.dx
        EI = self.EI
        k_values, Gp_values = self.foundation_arrays()
        q = self.load_array()

        A = np.zeros((n, n), dtype=float)
        b = np.zeros(n, dtype=float)

        c4 = EI / dx**4

        # Interior equation:
        # EI * fourth_derivative(w) - Gp * second_derivative(w) + k*w = q
        for i in range(2, n - 2):
            g2 = Gp_values[i] / dx**2

            A[i, i - 2] = c4
            A[i, i - 1] = -4.0 * c4 - g2
            A[i, i] = 6.0 * c4 + 2.0 * g2 + k_values[i]
            A[i, i + 1] = -4.0 * c4 - g2
            A[i, i + 2] = c4
            b[i] = q[i]

        self._apply_left_boundary(A, b)
        self._apply_right_boundary(A, b)

        w = np.linalg.solve(A, b)

        theta = np.gradient(w, dx, edge_order=2)
        curvature = np.gradient(theta, dx, edge_order=2)
        third_derivative = np.gradient(curvature, dx, edge_order=2)

        M = -EI * curvature
        V_beam = -EI * third_derivative
        foundation_reaction = k_values * w - Gp_values * curvature

        return {
            "x": self.x,
            "w": w,
            "theta": theta,
            "curvature": curvature,
            "M": M,
            "V": V_beam,
            "reaction": foundation_reaction,
            "q": q,
            "k": k_values,
            "Gp": Gp_values,
            "dx": dx,
            "EI": EI,
            "left": self.left,
            "right": self.right,
            "model": "pasternak",
        }

    def _set_row(self, A: np.ndarray, b: np.ndarray, row: int, coefficients: Sequence[tuple[int, float]], rhs: float = 0.0) -> None:
        A[row, :] = 0.0
        for col, value in coefficients:
            A[row, col] = value
        b[row] = rhs

    def _apply_left_boundary(self, A: np.ndarray, b: np.ndarray) -> None:
        dx = self.dx

        if self.left == "fixed":
            self._set_row(A, b, 0, [(0, 1.0)])
            self._set_row(A, b, 1, [(0, -3.0 / (2 * dx)), (1, 4.0 / (2 * dx)), (2, -1.0 / (2 * dx))])

        elif self.left == "pinned":
            self._set_row(A, b, 0, [(0, 1.0)])
            self._set_row(A, b, 1, [(0, 2.0 / dx**2), (1, -5.0 / dx**2), (2, 4.0 / dx**2), (3, -1.0 / dx**2)])

        elif self.left == "free":
            self._set_row(A, b, 0, [(0, 2.0 / dx**2), (1, -5.0 / dx**2), (2, 4.0 / dx**2), (3, -1.0 / dx**2)])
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
            self._set_row(A, b, n - 1, [(n - 1, 1.0)])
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
            self._set_row(A, b, n - 1, [(n - 1, 1.0)])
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


def solve_simple_pasternak_beam(
    length: float,
    EI: float,
    k: float,
    Gp: float,
    point_loads: Sequence[tuple[float, float]] | None = None,
    uniform_load: float | None = None,
    left: Support = "pinned",
    right: Support = "pinned",
    n: int = 201,
) -> dict[str, np.ndarray | float | str]:
    """Convenience wrapper for quick Pasternak examples."""
    beam = PasternakBeam(length=length, EI=EI, k=k, Gp=Gp, n=n, left=left, right=right)

    if uniform_load is not None:
        beam.add_uniform_load(uniform_load)

    if point_loads:
        for P, x in point_loads:
            beam.add_point_load(P, x)

    return beam.solve()


if __name__ == "__main__":
    result = solve_simple_pasternak_beam(
        length=10.0,
        EI=30e6,
        k=5e6,
        Gp=1e6,
        point_loads=[(100e3, 5.0)],
        left="pinned",
        right="pinned",
        n=201,
    )

    x = result["x"]
    w = result["w"]
    M = result["M"]

    print("Pasternak beam demo")
    print(f"Max deflection: {np.max(w):.6e} m at x = {x[np.argmax(w)]:.3f} m")
    print(f"Max abs moment: {np.max(np.abs(M)):.6e} N*m")
