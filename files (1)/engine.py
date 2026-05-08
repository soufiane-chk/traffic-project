"""
engine.py — Smart Engine: Automatic Method Selection & Orchestration
Universal LP Framework
"""

from model import LPModel
from solver import GraphicalSolver, SimplexSolver, DualityAnalyzer, SolverResult
from interpreter import ResultInterpreter


class LPEngine:
    """
    Central intelligence of the framework.
    Automatically selects the best solving method and orchestrates the pipeline.
    """

    def __init__(self, model: LPModel):
        self.model = model
        self._validate()

    def _validate(self):
        m = self.model
        if not (2 <= m.n_vars <= 4):
            raise ValueError("Framework supports 2–4 decision variables.")
        if m.n_constraints == 0:
            raise ValueError("At least one constraint is required.")

    def detect_problem_type(self) -> dict:
        """Analyse and classify the LP problem."""
        m = self.model
        info = {
            "n_vars": m.n_vars,
            "n_constraints": m.n_constraints,
            "objective_type": m.objective_type,
            "dimension": "2D" if m.n_vars == 2 else ("3D" if m.n_vars == 3 else "4D"),
            "recommended_method": None,
            "use_duality": False,
        }

        if m.n_vars == 2:
            info["recommended_method"] = "graphical + simplex"
        else:
            info["recommended_method"] = "simplex"

        # Always do dual analysis
        info["use_duality"] = True

        return info

    def run(self, verbose: bool = True) -> dict:
        """
        Full solving pipeline:
          1. Detect problem type
          2. Run appropriate solver(s)
          3. Run duality analysis
          4. Interpret results
        Returns a rich result dictionary.
        """
        m = self.model
        info = self.detect_problem_type()

        if verbose:
            print(m.summary())
            print(f"\n[Engine] Detected: {info['dimension']} problem, "
                  f"{m.objective_type.upper()}, "
                  f"{m.n_constraints} constraints")
            print(f"[Engine] Recommended method: {info['recommended_method']}\n")

        results = {"problem_info": info, "model": m}

        # ── Primary solver ──────────────────────────────────────
        if m.n_vars == 2:
            # Graphical
            if verbose:
                print("─" * 50)
                print("  GRAPHICAL METHOD")
                print("─" * 50)
            g_solver = GraphicalSolver(m)
            g_result = g_solver.solve()
            results["graphical"] = g_result
            if verbose and g_result.status == "optimal":
                print(f"  Extreme points found: {len(g_result.extreme_points)}")
                for ep in g_result.extreme_points:
                    z = m.evaluate_objective(ep)
                    print(f"    {[round(v,4) for v in ep]}  →  Z = {z:.4f}")
                print(f"\n  ★ Optimal: x = {[round(v,4) for v in g_result.x]}"
                      f"  Z = {g_result.objective_value:.4f}")

        # Simplex (always run — gives dual variables)
        if verbose:
            print("\n" + "─" * 50)
            print("  SIMPLEX METHOD")
            print("─" * 50)

        s_solver = SimplexSolver(m)
        s_result = s_solver.solve()
        results["simplex"] = s_result

        if verbose and s_result.status == "optimal":
            print(f"  Solved in {len(s_result.simplex_steps)} iterations")
            print(f"  ★ Optimal: x = {[round(v,4) for v in s_result.x]}"
                  f"  Z = {s_result.objective_value:.4f}")
            self._print_simplex_steps(s_result)

        # ── Duality ─────────────────────────────────────────────
        if verbose:
            print("\n" + "─" * 50)
            print("  DUALITY ANALYSIS")
            print("─" * 50)

        da = DualityAnalyzer(m)
        dual_formulation = da.get_dual_formulation()
        results["dual_formulation"] = dual_formulation

        if verbose:
            print(dual_formulation)

        if s_result.status == "optimal" and s_result.dual_info:
            di = s_result.dual_info
            if verbose:
                print("\n  Shadow Prices:")
                for interp in di.shadow_price_interpretation:
                    print(f"    {interp}")

                cs_checks = da.complementary_slackness_check(
                    s_result.x, di.dual_variables)
                print("\n  Complementary Slackness:")
                for chk in cs_checks:
                    print(f"    {chk}")

        # ── Interpretation ──────────────────────────────────────
        primary = results.get("graphical") if m.n_vars == 2 else s_result
        if primary and primary.status == "optimal":
            interp = ResultInterpreter(m, s_result)
            interpretation = interp.full_report()
            results["interpretation"] = interpretation
            if verbose:
                print("\n" + "─" * 50)
                print("  RESULT INTERPRETATION")
                print("─" * 50)
                print(interpretation)

        # ── Sensitivity ─────────────────────────────────────────
        if s_result.status == "optimal" and s_result.sensitivity:
            results["sensitivity"] = s_result.sensitivity
            if verbose:
                print("\n" + "─" * 50)
                print("  SENSITIVITY ANALYSIS")
                print("─" * 50)
                for key, val in s_result.sensitivity["objective_ranging"].items():
                    lb = f"{val['lower_bound']:.4f}" if val['lower_bound'] != float('-inf') else "-∞"
                    ub = f"{val['upper_bound']:.4f}" if val['upper_bound'] != float('inf') else "+∞"
                    print(f"    {key}: current={val['current']:.4f}  "
                          f"range=[{lb}, {ub}]")

        return results

    def _print_simplex_steps(self, result: SolverResult):
        """Pretty-print simplex tableau steps."""
        print(f"\n  Step-by-step tableau ({len(result.simplex_steps)} iterations):")
        for step in result.simplex_steps:
            print(f"\n  [{step.description}]")
            n_rows, n_cols = step.tableau.shape
            header = "  " + "  ".join(f"{'col'+str(j):>8}" for j in range(n_cols))
            print(header)
            for i, row in enumerate(step.tableau):
                row_label = f"B{step.basis[i]+1}" if i < len(step.basis) else " Z"
                row_str = "  ".join(f"{v:>8.4f}" for v in row)
                print(f"  {row_label:>4}  {row_str}")
