"""
model.py — Generic Linear Programming Problem Definition
Universal LP Framework
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import numpy as np


@dataclass
class Constraint:
    """Represents a single linear constraint: coefficients · x ≤/≥/= rhs"""
    coefficients: List[float]
    sense: str          # '<=', '>=', '='
    rhs: float
    label: str = ""

    def __post_init__(self):
        if self.sense not in ("<=", ">=", "="):
            raise ValueError(f"Constraint sense must be '<=', '>=' or '=', got '{self.sense}'")

    def to_leq(self) -> "Constraint":
        """Convert to <= form (multiply by -1 if >=)"""
        if self.sense == ">=":
            return Constraint(
                coefficients=[-c for c in self.coefficients],
                sense="<=",
                rhs=-self.rhs,
                label=self.label
            )
        return self

    def evaluate(self, x: List[float]) -> float:
        return sum(c * xi for c, xi in zip(self.coefficients, x))

    def is_active(self, x: List[float], tol: float = 1e-6) -> bool:
        lhs = self.evaluate(x)
        return abs(lhs - self.rhs) < tol

    def __str__(self):
        terms = " + ".join(
            f"{c}·x{i+1}" if c != 1 else f"x{i+1}"
            for i, c in enumerate(self.coefficients) if c != 0
        )
        label = f"[{self.label}] " if self.label else ""
        return f"{label}{terms} {self.sense} {self.rhs}"


@dataclass
class LPModel:
    """
    Universal Linear Programming Model.
    
    Supports:
      - 2 to 4 decision variables
      - Maximization or Minimization
      - Any mix of <=, >= and = constraints
      - Non-negativity constraints (x_i >= 0) assumed by default
    """
    objective_coefficients: List[float]
    objective_type: str                    # 'max' or 'min'
    constraints: List[Constraint] = field(default_factory=list)
    variable_names: Optional[List[str]] = None
    problem_name: str = "LP Problem"
    non_negativity: bool = True            # x_i >= 0

    def __post_init__(self):
        n = self.n_vars
        if not (2 <= n <= 4):
            raise ValueError(f"Framework supports 2–4 variables, got {n}")
        if self.objective_type not in ("max", "min"):
            raise ValueError(f"Objective must be 'max' or 'min', got '{self.objective_type}'")
        if self.variable_names is None:
            self.variable_names = [f"x{i+1}" for i in range(n)]
        if len(self.variable_names) != n:
            raise ValueError("variable_names length must match objective_coefficients")

    @property
    def n_vars(self) -> int:
        return len(self.objective_coefficients)

    @property
    def n_constraints(self) -> int:
        return len(self.constraints)

    def add_constraint(self, coefficients: List[float], sense: str,
                       rhs: float, label: str = ""):
        if len(coefficients) != self.n_vars:
            raise ValueError(
                f"Constraint has {len(coefficients)} coefficients, expected {self.n_vars}")
        self.constraints.append(Constraint(coefficients, sense, rhs, label))
        return self

    def evaluate_objective(self, x: List[float]) -> float:
        return sum(c * xi for c, xi in zip(self.objective_coefficients, x))

    def is_feasible(self, x: List[float], tol: float = 1e-6) -> bool:
        if self.non_negativity and any(xi < -tol for xi in x):
            return False
        for con in self.constraints:
            lhs = con.evaluate(x)
            if con.sense == "<=" and lhs > con.rhs + tol:
                return False
            if con.sense == ">=" and lhs < con.rhs - tol:
                return False
            if con.sense == "=" and abs(lhs - con.rhs) > tol:
                return False
        return True

    def active_constraints(self, x: List[float], tol: float = 1e-6) -> List[int]:
        """Return indices of active (binding) constraints at point x."""
        return [i for i, con in enumerate(self.constraints) if con.is_active(x, tol)]

    def to_standard_form(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Convert to standard max form (Ax <= b, x >= 0).
        Returns (c_max, A, b) as numpy arrays.
        """
        c = np.array(self.objective_coefficients, dtype=float)
        if self.objective_type == "min":
            c = -c

        rows_A, rows_b = [], []
        for con in self.constraints:
            leq = con.to_leq()
            rows_A.append(leq.coefficients)
            rows_b.append(leq.rhs)

        A = np.array(rows_A, dtype=float) if rows_A else np.zeros((0, self.n_vars))
        b = np.array(rows_b, dtype=float) if rows_b else np.zeros(0)
        return c, A, b

    def summary(self) -> str:
        lines = [f"{'='*50}", f"  {self.problem_name}", f"{'='*50}"]
        obj_str = " + ".join(
            f"{c}·{name}" for c, name in zip(self.objective_coefficients, self.variable_names)
        )
        lines.append(f"\n  {self.objective_type.upper()}  Z = {obj_str}\n")
        lines.append("  Subject to:")
        for con in self.constraints:
            terms = " + ".join(
                f"{c}·{name}" for c, name in zip(con.coefficients, self.variable_names) if c != 0
            )
            label = f"({con.label}) " if con.label else ""
            lines.append(f"    {label}{terms} {con.sense} {con.rhs}")
        if self.non_negativity:
            nng = ", ".join(f"{n} >= 0" for n in self.variable_names)
            lines.append(f"    {nng}")
        lines.append("=" * 50)
        return "\n".join(lines)
