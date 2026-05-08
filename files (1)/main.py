"""
main.py — Universal LP Framework — Main Interface
Supports: interactive input, built-in demos, export
"""

import os
import sys
import json
from typing import List

from model import LPModel, Constraint
from engine import LPEngine


# ─────────────────────────────────────────────────────────────
# Built-in Demo Problems
# ─────────────────────────────────────────────────────────────

DEMOS = {
    "1": {
        "name": "Classic Production Mix (2 vars, MAX)",
        "description": "Maximize profit from 2 products under resource constraints.",
        "build": lambda: _build_demo1()
    },
    "2": {
        "name": "Diet Problem (2 vars, MIN)",
        "description": "Minimize cost while meeting nutritional requirements.",
        "build": lambda: _build_demo2()
    },
    "3": {
        "name": "3-Variable Production (3 vars, MAX)",
        "description": "Maximize output with 3 products and 4 constraints.",
        "build": lambda: _build_demo3()
    },
    "4": {
        "name": "4-Variable Resource Allocation (4 vars, MAX)",
        "description": "Full 4-variable optimization with simplex.",
        "build": lambda: _build_demo4()
    },
}


def _build_demo1() -> LPModel:
    m = LPModel(
        objective_coefficients=[5, 4],
        objective_type="max",
        variable_names=["x1", "x2"],
        problem_name="Production Mix — MAX"
    )
    m.add_constraint([6, 4], "<=", 24, "Machine hours")
    m.add_constraint([1, 2], "<=", 6, "Labor hours")
    m.add_constraint([0, 1], "<=", 4, "Storage limit")
    return m


def _build_demo2() -> LPModel:
    m = LPModel(
        objective_coefficients=[2, 3],
        objective_type="min",
        variable_names=["x1", "x2"],
        problem_name="Diet — MIN"
    )
    m.add_constraint([1, 2], ">=", 4, "Protein")
    m.add_constraint([2, 1], ">=", 4, "Calories")
    m.add_constraint([1, 1], ">=", 3, "Total food")
    return m


def _build_demo3() -> LPModel:
    m = LPModel(
        objective_coefficients=[3, 5, 2],
        objective_type="max",
        variable_names=["x1", "x2", "x3"],
        problem_name="3-Product Factory — MAX"
    )
    m.add_constraint([2, 4, 1], "<=", 20, "Material A")
    m.add_constraint([3, 1, 2], "<=", 18, "Material B")
    m.add_constraint([1, 2, 3], "<=", 15, "Labor")
    m.add_constraint([1, 1, 1], "<=", 9,  "Capacity")
    return m


def _build_demo4() -> LPModel:
    m = LPModel(
        objective_coefficients=[4, 3, 5, 2],
        objective_type="max",
        variable_names=["x1", "x2", "x3", "x4"],
        problem_name="4-Variable Allocation — MAX"
    )
    m.add_constraint([2, 1, 3, 1], "<=", 20, "Resource A")
    m.add_constraint([1, 3, 1, 2], "<=", 18, "Resource B")
    m.add_constraint([3, 2, 1, 3], "<=", 24, "Resource C")
    m.add_constraint([1, 1, 1, 1], "<=", 10, "Total budget")
    return m


# ─────────────────────────────────────────────────────────────
# Interactive Input
# ─────────────────────────────────────────────────────────────

def _input_float_list(prompt: str, n: int) -> List[float]:
    while True:
        try:
            raw = input(prompt).strip().split()
            vals = list(map(float, raw))
            if len(vals) != n:
                print(f"  ⚠ Expected {n} values, got {len(vals)}. Try again.")
                continue
            return vals
        except ValueError:
            print("  ⚠ Invalid numbers. Try again.")


def _input_sense() -> str:
    while True:
        s = input("    Sense (<=, >=, =): ").strip()
        if s in ("<=", ">=", "="):
            return s
        print("  ⚠ Must be <=, >= or =")


def interactive_input() -> LPModel:
    print("\n" + "=" * 60)
    print("   UNIVERSAL LP FRAMEWORK — Custom Problem Input")
    print("=" * 60)

    name = input("Problem name (or Enter for default): ").strip() or "Custom LP"

    while True:
        try:
            n = int(input("Number of decision variables (2–4): ").strip())
            if 2 <= n <= 4:
                break
            print("  ⚠ Must be 2, 3 or 4.")
        except ValueError:
            print("  ⚠ Integer required.")

    var_names = []
    default_names = [f"x{i+1}" for i in range(n)]
    custom = input(f"Variable names (Enter for {default_names}): ").strip()
    if custom:
        parts = custom.split()
        var_names = parts[:n] if len(parts) >= n else default_names
    else:
        var_names = default_names

    while True:
        obj_type = input("Objective type (max/min): ").strip().lower()
        if obj_type in ("max", "min"):
            break
        print("  ⚠ Must be 'max' or 'min'.")

    print(f"\nObjective coefficients ({', '.join(var_names)}):")
    obj_coefs = _input_float_list("  Enter values separated by space: ", n)

    model = LPModel(
        objective_coefficients=obj_coefs,
        objective_type=obj_type,
        variable_names=var_names,
        problem_name=name
    )

    while True:
        try:
            n_con = int(input("\nNumber of constraints: ").strip())
            if n_con >= 1:
                break
            print("  ⚠ At least 1 constraint required.")
        except ValueError:
            print("  ⚠ Integer required.")

    for i in range(n_con):
        print(f"\nConstraint {i+1}:")
        label = input(f"  Label (Enter for C{i+1}): ").strip() or f"C{i+1}"
        coefs = _input_float_list(f"  Coefficients ({', '.join(var_names)}): ", n)
        sense = _input_sense()
        while True:
            try:
                rhs = float(input("  RHS value: ").strip())
                break
            except ValueError:
                print("  ⚠ Number required.")
        model.add_constraint(coefs, sense, rhs, label)

    return model


# ─────────────────────────────────────────────────────────────
# Export
# ─────────────────────────────────────────────────────────────

def export_results(results: dict, base_path: str = "lp_output"):
    """Export solution and generate all visualizations."""
    os.makedirs(base_path, exist_ok=True)
    m: LPModel = results["model"]

    # Import here to avoid circular at top level
    from visualization import (
        GraphicalVisualizer, SimplexAnimator, Visualizer3D,
        plot_simplex_tableau, plot_sensitivity
    )

    generated = []

    # ── Graphical (2D) ────────────────────────────────────────
    g_result = results.get("graphical")
    s_result = results.get("simplex")

    if m.n_vars == 2 and g_result and g_result.status == "optimal":
        path = os.path.join(base_path, "feasible_region.png")
        GraphicalVisualizer(m, g_result).plot_feasible_region(path)
        generated.append(path)

        path2 = os.path.join(base_path, "simplex_path.png")
        sa = SimplexAnimator(m, s_result)
        if s_result:
            sa.result = s_result
            sa.result.extreme_points = g_result.extreme_points
        sa.plot_simplex_path(path2)
        generated.append(path2)

    # ── 3D (3 vars) ───────────────────────────────────────────
    if m.n_vars >= 3 and s_result and s_result.status == "optimal":
        path = os.path.join(base_path, "plot_3d.png")
        Visualizer3D(m, s_result).plot_3d(path)
        generated.append(path)

    # ── Simplex tableau ───────────────────────────────────────
    if s_result and s_result.simplex_steps:
        path = os.path.join(base_path, "simplex_tableau.png")
        plot_simplex_tableau(s_result, path)
        generated.append(path)

    # ── Sensitivity ───────────────────────────────────────────
    if s_result and s_result.status == "optimal":
        path = os.path.join(base_path, "sensitivity.png")
        plot_sensitivity(s_result, m, path)
        generated.append(path)

    # ── JSON summary ──────────────────────────────────────────
    if s_result and s_result.status == "optimal":
        summary = {
            "problem": m.problem_name,
            "objective_type": m.objective_type,
            "variables": {name: round(val, 6)
                          for name, val in zip(m.variable_names, s_result.x)},
            "objective_value": round(s_result.objective_value, 6),
            "active_constraints": s_result.active_constraints,
            "method": s_result.method_used,
            "iterations": len(s_result.simplex_steps),
            "shadow_prices": {
                (m.constraints[i].label or f"C{i+1}"): round(v, 6)
                for i, v in enumerate(s_result.dual_info.dual_variables)
            } if s_result.dual_info else {}
        }
        json_path = os.path.join(base_path, "solution.json")
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  [Export] JSON: {json_path}")
        generated.append(json_path)

    return generated


# ─────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────

def main():
    print("\n" + "█" * 60)
    print("  UNIVERSAL LP SOLVER — Python Framework")
    print("  Simplex · Graphical · Duality · Visualization")
    print("█" * 60)
    print()

    print("Choose mode:")
    print("  [1] Demo problems")
    print("  [2] Enter my own problem")
    print("  [3] Run all demos (batch)")
    print()

    choice = input("Your choice: ").strip()

    if choice == "1":
        print("\nAvailable demos:")
        for k, v in DEMOS.items():
            print(f"  [{k}] {v['name']}")
            print(f"       {v['description']}")
        demo_key = input("\nSelect demo: ").strip()
        if demo_key not in DEMOS:
            print("Invalid choice.")
            return
        model = DEMOS[demo_key]["build"]()

    elif choice == "2":
        model = interactive_input()

    elif choice == "3":
        print("\n[Batch] Running all demos...\n")
        for k, demo in DEMOS.items():
            print("\n" + "▓" * 60)
            print(f"  DEMO {k}: {demo['name']}")
            print("▓" * 60)
            m = demo["build"]()
            engine = LPEngine(m)
            results = engine.run(verbose=True)
            out_dir = f"lp_output_demo{k}"
            print(f"\n[Export] Generating visuals → {out_dir}/")
            export_results(results, out_dir)
        print("\n[Batch] All demos completed.")
        return
    else:
        print("Invalid choice.")
        return

    # ── Solve ──────────────────────────────────────────────────
    engine = LPEngine(model)
    results = engine.run(verbose=True)

    # ── Export ─────────────────────────────────────────────────
    print("\n" + "─" * 50)
    print("  EXPORT")
    print("─" * 50)
    out_dir = "lp_output"
    generated = export_results(results, out_dir)
    print(f"\n  Files saved to: {os.path.abspath(out_dir)}/")
    for f in generated:
        print(f"    ✓ {os.path.basename(f)}")

    # ── Scenario analysis ──────────────────────────────────────
    s_result = results.get("simplex")
    if s_result and s_result.status == "optimal":
        print("\n" + "─" * 50)
        do_scenario = input("\nRun scenario analysis? (y/n): ").strip().lower()
        if do_scenario == "y":
            from interpreter import ResultInterpreter
            interp = ResultInterpreter(model, s_result)
            print("Enter RHS changes as: constraint_label delta (one per line, blank to stop):")
            changes = {}
            while True:
                line = input("  > ").strip()
                if not line:
                    break
                parts = line.split()
                if len(parts) == 2:
                    try:
                        changes[parts[0]] = float(parts[1])
                    except ValueError:
                        print("  ⚠ Invalid.")
            if changes:
                print(interp.scenario_impact(changes))

    print("\n  ★ Done. Thank you for using the Universal LP Framework.\n")


if __name__ == "__main__":
    main()
