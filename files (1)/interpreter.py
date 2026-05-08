"""
interpreter.py — Automatic Result Interpretation
Universal LP Framework
"""

from typing import List
from model import LPModel
from solver import SolverResult


class ResultInterpreter:
    def __init__(self, model: LPModel, result: SolverResult):
        self.model = model
        self.result = result

    def full_report(self) -> str:
        r = self.result
        m = self.model
        if r.status != "optimal":
            return f"Problem is {r.status.upper()}. No optimal solution exists."

        lines = []
        lines.append(f"\n  Problem: {m.problem_name}")
        lines.append(f"  Status: OPTIMAL SOLUTION FOUND\n")

        # Decision variables
        lines.append("  ▸ Decision Variables:")
        for name, val in zip(m.variable_names, r.x):
            lines.append(f"      {name} = {val:.6f}")

        lines.append(f"\n  ▸ Objective Value:")
        lines.append(f"      Z = {r.objective_value:.6f}  "
                     f"({'maximized' if m.objective_type == 'max' else 'minimized'})")

        # Constraint analysis
        lines.append(f"\n  ▸ Constraint Analysis:")
        for i, con in enumerate(m.constraints):
            lhs = con.evaluate(r.x)
            slack = con.rhs - lhs
            status = "BINDING (active)" if abs(slack) < 1e-6 else f"slack = {slack:.4f}"
            label = con.label or f"C{i+1}"
            lines.append(f"      [{label}]  LHS={lhs:.4f}  {con.sense} {con.rhs}  →  {status}")

        # Active constraints
        if r.active_constraints:
            names = [m.constraints[i].label or f"C{i+1}" for i in r.active_constraints]
            lines.append(f"\n  ▸ Binding Constraints: {', '.join(names)}")
            lines.append(f"      These constraints are fully saturated at the optimum.")
        inactive = [i for i in range(m.n_constraints) if i not in r.active_constraints]
        if inactive:
            names = [m.constraints[i].label or f"C{i+1}" for i in inactive]
            lines.append(f"  ▸ Non-binding Constraints: {', '.join(names)}")
            lines.append(f"      These constraints have slack — resources are underused.")

        # Shadow prices
        if r.dual_info:
            lines.append(f"\n  ▸ Shadow Prices (Economic Interpretation):")
            for interp in r.dual_info.shadow_price_interpretation:
                lines.append(f"      {interp}")

        # Non-zero variables
        nonzero = [(m.variable_names[i], r.x[i])
                   for i in range(m.n_vars) if abs(r.x[i]) > 1e-6]
        zero_vars = [(m.variable_names[i], r.x[i])
                     for i in range(m.n_vars) if abs(r.x[i]) <= 1e-6]
        if zero_vars:
            names = [n for n, _ in zero_vars]
            lines.append(f"\n  ▸ Variables at Zero: {', '.join(names)}")
            lines.append(f"      These variables are not used in the optimal solution.")

        lines.append(f"\n  ▸ Method Used: {r.method_used.upper()}")
        lines.append(f"  ▸ Iterations: {len(r.simplex_steps)}")

        return "\n".join(lines)

    def scenario_impact(self, rhs_changes: dict) -> str:
        """Estimate Z change from RHS perturbations using shadow prices."""
        if not self.result.dual_info:
            return "No dual info available."
        m = self.model
        di = self.result.dual_info
        lines = ["  ▸ Scenario Analysis (shadow price approximation):"]
        total_delta = 0
        for i, con in enumerate(m.constraints):
            label = con.label or f"C{i+1}"
            if label in rhs_changes or i in rhs_changes:
                key = label if label in rhs_changes else i
                delta_b = rhs_changes[key]
                delta_z = di.dual_variables[i] * delta_b
                total_delta += delta_z
                dir_str = "increase" if delta_b > 0 else "decrease"
                lines.append(f"    [{label}] RHS {dir_str} by {abs(delta_b)} "
                              f"→ ΔZ ≈ {delta_z:+.4f}")
        lines.append(f"    Total estimated ΔZ ≈ {total_delta:+.4f}")
        lines.append(f"    New estimated Z ≈ {self.result.objective_value + total_delta:.4f}")
        return "\n".join(lines)
