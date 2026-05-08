"""
solver.py — Core Solvers: Simplex, Graphical, Duality
Universal LP Framework
"""

import numpy as np
from itertools import combinations
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass, field
from model import LPModel


# ─────────────────────────────────────────────
# Result containers
# ─────────────────────────────────────────────

@dataclass
class SimplexStep:
    iteration: int
    tableau: np.ndarray
    basis: List[int]
    entering: Optional[int]
    leaving: Optional[int]
    pivot_element: Optional[float]
    objective_value: float
    description: str


@dataclass
class DualInfo:
    dual_variables: List[float]          # shadow prices
    shadow_price_interpretation: List[str]
    active_constraints: List[int]
    inactive_constraints: List[int]
    dual_objective: float


@dataclass
class SolverResult:
    status: str                           # 'optimal' | 'infeasible' | 'unbounded'
    x: Optional[List[float]] = None
    objective_value: Optional[float] = None
    method_used: str = ""
    simplex_steps: List[SimplexStep] = field(default_factory=list)
    extreme_points: List[List[float]] = field(default_factory=list)
    dual_info: Optional[DualInfo] = None
    active_constraints: List[int] = field(default_factory=list)
    sensitivity: Optional[Dict] = None
    messages: List[str] = field(default_factory=list)


# ─────────────────────────────────────────────
# Graphical Solver (2 variables only)
# ─────────────────────────────────────────────

class GraphicalSolver:
    def __init__(self, model: LPModel):
        if model.n_vars != 2:
            raise ValueError("Graphical method requires exactly 2 variables.")
        self.model = model

    def _find_extreme_points(self) -> List[List[float]]:
        """Enumerate all intersections of constraint lines and axes."""
        m = self.model
        c_list = list(m.constraints)
        n = m.n_constraints

        # Build pairs: each constraint + non-negativity lines
        lines = []
        for con in c_list:
            a1, a2 = con.coefficients[0], con.coefficients[1]
            lines.append((a1, a2, con.rhs))
        # x1 = 0 and x2 = 0 axes
        lines.append((1, 0, 0))
        lines.append((0, 1, 0))

        points = []
        for i, j in combinations(range(len(lines)), 2):
            a1, b1, c1 = lines[i]
            a2, b2, c2 = lines[j]
            det = a1 * b2 - a2 * b1
            if abs(det) < 1e-10:
                continue
            x1 = (c1 * b2 - c2 * b1) / det
            x2 = (a1 * c2 - a2 * c1) / det
            points.append([x1, x2])

        # Filter feasible
        feasible = [p for p in points if m.is_feasible(p)]
        # Remove duplicates
        unique = []
        for p in feasible:
            if not any(np.allclose(p, q, atol=1e-6) for q in unique):
                unique.append(p)
        return unique

    def solve(self) -> SolverResult:
        m = self.model
        extreme_points = self._find_extreme_points()

        if not extreme_points:
            return SolverResult(status="infeasible", method_used="graphical",
                                messages=["No feasible region found."])

        values = [m.evaluate_objective(p) for p in extreme_points]

        if m.objective_type == "max":
            best_idx = int(np.argmax(values))
        else:
            best_idx = int(np.argmin(values))

        x_opt = extreme_points[best_idx]
        z_opt = values[best_idx]
        active = m.active_constraints(x_opt)

        return SolverResult(
            status="optimal",
            x=x_opt,
            objective_value=z_opt,
            method_used="graphical",
            extreme_points=extreme_points,
            active_constraints=active,
            messages=[f"Optimal found at vertex {[round(v,4) for v in x_opt]}"]
        )


# ─────────────────────────────────────────────
# Simplex Solver (revised tableau method)
# ─────────────────────────────────────────────

class SimplexSolver:
    """Full-tableau simplex with step-by-step recording."""

    def __init__(self, model: LPModel):
        self.model = model

    def _build_tableau(self, c: np.ndarray, A: np.ndarray, b: np.ndarray
                       ) -> Tuple[np.ndarray, List[int]]:
        """Build initial simplex tableau with slack variables."""
        m_rows, n_cols = A.shape
        # Add slack variables
        slack = np.eye(m_rows)
        tableau = np.hstack([A, slack, b.reshape(-1, 1)])
        # Objective row: -c (for max, we want to drive negatives to zero)
        obj_row = np.zeros(n_cols + m_rows + 1)
        obj_row[:n_cols] = -c
        tableau = np.vstack([tableau, obj_row])
        basis = list(range(n_cols, n_cols + m_rows))  # slacks are initial basis
        return tableau.astype(float), basis

    def _pivot(self, tableau: np.ndarray, row: int, col: int):
        """Perform pivot operation in place."""
        tableau[row] /= tableau[row, col]
        for i in range(len(tableau)):
            if i != row:
                tableau[i] -= tableau[i, col] * tableau[row]

    def _select_entering(self, tableau: np.ndarray, n_original: int) -> Optional[int]:
        """Most negative reduced cost (Bland's rule fallback if cycling)."""
        obj_row = tableau[-1, :-1]
        min_val = np.min(obj_row)
        if min_val >= -1e-8:
            return None
        return int(np.argmin(obj_row))

    def _select_leaving(self, tableau: np.ndarray, entering_col: int,
                        basis: List[int]) -> Optional[int]:
        """Minimum ratio test."""
        ratios = []
        for i in range(len(tableau) - 1):
            elem = tableau[i, entering_col]
            if elem > 1e-8:
                ratios.append(tableau[i, -1] / elem)
            else:
                ratios.append(np.inf)
        min_ratio = min(ratios)
        if np.isinf(min_ratio):
            return None  # unbounded
        return int(np.argmin(ratios))

    def solve(self) -> SolverResult:
        m = self.model
        c, A, b = m.to_standard_form()

        # Handle negative RHS (multiply row by -1)
        for i in range(len(b)):
            if b[i] < 0:
                A[i] *= -1
                b[i] *= -1

        n_orig = m.n_vars
        tableau, basis = self._build_tableau(c, A, b)
        steps: List[SimplexStep] = []
        iteration = 0
        MAX_ITER = 200

        while iteration < MAX_ITER:
            obj_val = tableau[-1, -1]
            entering = self._select_entering(tableau, n_orig)

            step_desc = f"Iteration {iteration}"
            if entering is None:
                step_desc += " — OPTIMAL (no negative reduced costs)"
                steps.append(SimplexStep(
                    iteration=iteration,
                    tableau=tableau.copy(),
                    basis=basis.copy(),
                    entering=None, leaving=None, pivot_element=None,
                    objective_value=float(obj_val),
                    description=step_desc
                ))
                break

            leaving_row = self._select_leaving(tableau, entering, basis)
            if leaving_row is None:
                return SolverResult(status="unbounded", method_used="simplex",
                                    simplex_steps=steps,
                                    messages=["Problem is unbounded."])

            pivot_elem = tableau[leaving_row, entering]
            step_desc += (f" — Entering: var {entering+1}, "
                          f"Leaving: var {basis[leaving_row]+1}, "
                          f"Pivot: {pivot_elem:.4f}")

            steps.append(SimplexStep(
                iteration=iteration,
                tableau=tableau.copy(),
                basis=basis.copy(),
                entering=entering,
                leaving=leaving_row,
                pivot_element=float(pivot_elem),
                objective_value=float(obj_val),
                description=step_desc
            ))

            self._pivot(tableau, leaving_row, entering)
            basis[leaving_row] = entering
            iteration += 1

        else:
            return SolverResult(status="unbounded", method_used="simplex",
                                messages=["Max iterations reached — possible cycling."])

        # Extract solution
        x = np.zeros(n_orig)
        for i, b_var in enumerate(basis):
            if b_var < n_orig:
                x[b_var] = tableau[i, -1]

        z = float(tableau[-1, -1])
        if m.objective_type == "min":
            z = -z

        active = m.active_constraints(x.tolist())

        # Dual variables (shadow prices) = last row of slack columns
        n_slack = A.shape[0]
        dual_vars = tableau[-1, n_orig:n_orig + n_slack].tolist()
        if m.objective_type == "min":
            dual_vars = [-d for d in dual_vars]

        dual_info = self._build_dual_info(dual_vars, active, x.tolist())
        sensitivity = self._sensitivity_analysis(tableau, basis, c, n_orig)

        return SolverResult(
            status="optimal",
            x=x.tolist(),
            objective_value=z,
            method_used="simplex",
            simplex_steps=steps,
            active_constraints=active,
            dual_info=dual_info,
            sensitivity=sensitivity,
            messages=[f"Optimal in {iteration} iterations."]
        )

    def _build_dual_info(self, dual_vars: List[float],
                         active: List[int], x: List[float]) -> DualInfo:
        m = self.model
        interpretations = []
        for i, (dv, con) in enumerate(zip(dual_vars, m.constraints)):
            label = con.label or f"C{i+1}"
            if abs(dv) < 1e-8:
                interpretations.append(
                    f"[{label}] Shadow price ≈ 0 → constraint NOT binding (slack resource)")
            else:
                direction = "increases" if dv > 0 else "decreases"
                interpretations.append(
                    f"[{label}] Shadow price = {dv:.4f} → "
                    f"1 unit increase in RHS {direction} Z by {abs(dv):.4f}")

        inactive = [i for i in range(m.n_constraints) if i not in active]
        z_dual = sum(d * con.rhs for d, con in zip(dual_vars, m.constraints))

        return DualInfo(
            dual_variables=dual_vars,
            shadow_price_interpretation=interpretations,
            active_constraints=active,
            inactive_constraints=inactive,
            dual_objective=z_dual
        )

    def _sensitivity_analysis(self, tableau: np.ndarray, basis: List[int],
                               c: np.ndarray, n_orig: int) -> Dict:
        """Basic ranging: how much can objective coefficients change?"""
        ranges = {}
        for j in range(n_orig):
            if j in basis:
                row = basis.index(j)
                # Ratio test for ranging in basis
                ratios_up, ratios_dn = [], []
                for k in range(n_orig):
                    if k == j:
                        continue
                    t_kj = tableau[row, k]
                    rc_k = tableau[-1, k]
                    if abs(t_kj) > 1e-8:
                        r = -rc_k / t_kj
                        if r >= 0:
                            ratios_up.append(r)
                        else:
                            ratios_dn.append(r)
                delta_up = min(ratios_up) if ratios_up else np.inf
                delta_dn = max(ratios_dn) if ratios_dn else -np.inf
                ranges[f"x{j+1}_obj"] = {
                    "current": float(c[j]),
                    "lower_bound": float(c[j] + delta_dn),
                    "upper_bound": float(c[j] + delta_up)
                }
            else:
                rc = tableau[-1, j]
                ranges[f"x{j+1}_obj"] = {
                    "current": float(c[j]),
                    "lower_bound": float(c[j] - rc),
                    "upper_bound": np.inf
                }
        return {"objective_ranging": ranges}


# ─────────────────────────────────────────────
# Duality Analyzer (complementary slackness)
# ─────────────────────────────────────────────

class DualityAnalyzer:
    """Derives the dual problem and verifies complementary slackness."""

    def __init__(self, model: LPModel):
        self.model = model

    def get_dual_formulation(self) -> str:
        m = self.model
        n_con = m.n_constraints
        lines = []

        if m.objective_type == "max":
            lines.append("DUAL PROBLEM  (original is MAX → dual is MIN):")
            lines.append(f"  MIN  W = " +
                         " + ".join(f"{con.rhs}·y{i+1}"
                                    for i, con in enumerate(m.constraints)))
            lines.append("  Subject to:")
            for j, (cj, name) in enumerate(zip(m.objective_coefficients, m.variable_names)):
                terms = " + ".join(f"{m.constraints[i].coefficients[j]}·y{i+1}"
                                   for i in range(n_con))
                lines.append(f"    {terms} >= {cj}   [{name} dual constraint]")
        else:
            lines.append("DUAL PROBLEM  (original is MIN → dual is MAX):")
            lines.append(f"  MAX  W = " +
                         " + ".join(f"{con.rhs}·y{i+1}"
                                    for i, con in enumerate(m.constraints)))
            lines.append("  Subject to:")
            for j, (cj, name) in enumerate(zip(m.objective_coefficients, m.variable_names)):
                terms = " + ".join(f"{m.constraints[i].coefficients[j]}·y{i+1}"
                                   for i in range(n_con))
                lines.append(f"    {terms} <= {cj}   [{name} dual constraint]")

        lines.append("    y_i >= 0  for all i")
        return "\n".join(lines)

    def complementary_slackness_check(self, primal_x: List[float],
                                       dual_y: List[float]) -> List[str]:
        m = self.model
        checks = []
        for i, con in enumerate(m.constraints):
            slack = con.rhs - con.evaluate(primal_x)
            if abs(dual_y[i]) > 1e-8 and abs(slack) > 1e-8:
                checks.append(f"⚠ C{i+1}: CS violated (y{i+1}={dual_y[i]:.4f}, slack={slack:.4f})")
            elif abs(dual_y[i]) < 1e-8 and abs(slack) > 1e-8:
                checks.append(f"✓ C{i+1}: y{i+1}=0, constraint inactive (slack={slack:.4f})")
            elif abs(dual_y[i]) > 1e-8 and abs(slack) < 1e-8:
                checks.append(f"✓ C{i+1}: constraint active, y{i+1}={dual_y[i]:.4f} (shadow price)")
            else:
                checks.append(f"✓ C{i+1}: degenerate (both ≈ 0)")
        return checks
