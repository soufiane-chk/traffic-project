"""
visualization.py — Advanced Visualization Module
Universal LP Framework
Includes: 2D feasible region, simplex path animation, 3D surface (3 vars), sensitivity plots
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
from typing import List, Optional
import warnings
warnings.filterwarnings("ignore")

from model import LPModel
from solver import SolverResult

# ── Color Palette ──────────────────────────────────────────
PALETTE = {
    "bg":         "#0d1117",
    "bg_light":   "#161b22",
    "feasible":   "#1f6feb",
    "feasible_a": 0.18,
    "constraint": "#58a6ff",
    "optimal":    "#f0883e",
    "vertex":     "#3fb950",
    "path":       "#ff7b72",
    "grid":       "#21262d",
    "text":       "#e6edf3",
    "subtext":    "#8b949e",
    "accent":     "#d2a8ff",
}

COLORS = ["#58a6ff", "#3fb950", "#f0883e", "#d2a8ff",
          "#ff7b72", "#ffa657", "#79c0ff", "#56d364"]

plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    PALETTE["bg_light"],
    "axes.edgecolor":    PALETTE["grid"],
    "axes.labelcolor":   PALETTE["text"],
    "text.color":        PALETTE["text"],
    "xtick.color":       PALETTE["subtext"],
    "ytick.color":       PALETTE["subtext"],
    "grid.color":        PALETTE["grid"],
    "grid.linewidth":    0.6,
    "font.family":       "monospace",
})


def _dark_fig(figsize=(10, 7)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg_light"])
    ax.grid(True, linewidth=0.5, color=PALETTE["grid"])
    return fig, ax


# ─────────────────────────────────────────────
# 2D Graphical Visualization
# ─────────────────────────────────────────────

class GraphicalVisualizer:
    def __init__(self, model: LPModel, result: SolverResult):
        self.model = model
        self.result = result

    def _axis_range(self) -> tuple:
        """Determine a good display range for x1, x2."""
        pts = self.result.extreme_points or []
        if pts:
            all_x = [p[0] for p in pts] + [0]
            all_y = [p[1] for p in pts] + [0]
            margin = 0.25
            x_max = max(all_x) * (1 + margin) + 2
            y_max = max(all_y) * (1 + margin) + 2
        else:
            # Fall back to RHS-based estimate
            rhs_vals = [abs(con.rhs) for con in self.model.constraints if con.rhs != 0]
            scale = max(rhs_vals) * 1.5 if rhs_vals else 10
            x_max = y_max = scale
        return 0, max(x_max, 2), 0, max(y_max, 2)

    def plot_feasible_region(self, save_path: str = "feasible_region.png"):
        m = self.model
        r = self.result
        x1_min, x1_max, x2_min, x2_max = self._axis_range()
        fig, ax = _dark_fig(figsize=(11, 8))

        x1_vals = np.linspace(x1_min, x1_max, 800)

        # ── Shade feasible region ────────────────────────────────
        X1, X2 = np.meshgrid(np.linspace(x1_min, x1_max, 400),
                              np.linspace(x2_min, x2_max, 400))
        feasible_mask = np.ones(X1.shape, dtype=bool)
        for con in m.constraints:
            a1, a2 = con.coefficients[0], con.coefficients[1]
            lhs = a1 * X1 + a2 * X2
            if con.sense == "<=":
                feasible_mask &= (lhs <= con.rhs + 1e-8)
            elif con.sense == ">=":
                feasible_mask &= (lhs >= con.rhs - 1e-8)
        if m.non_negativity:
            feasible_mask &= (X1 >= -1e-8) & (X2 >= -1e-8)

        ax.contourf(X1, X2, feasible_mask.astype(float),
                    levels=[0.5, 1.5],
                    colors=[PALETTE["feasible"]],
                    alpha=PALETTE["feasible_a"])
        ax.contour(X1, X2, feasible_mask.astype(float),
                   levels=[0.5], colors=[PALETTE["feasible"]], linewidths=0.5, alpha=0.4)

        # ── Plot constraint lines ────────────────────────────────
        for idx, con in enumerate(m.constraints):
            a1, a2 = con.coefficients[0], con.coefficients[1]
            color = COLORS[idx % len(COLORS)]
            label = con.label or f"C{idx+1}"
            if abs(a2) > 1e-10:
                x2_line = (con.rhs - a1 * x1_vals) / a2
                valid = (x2_line >= x2_min - 1) & (x2_line <= x2_max + 1)
                ax.plot(x1_vals[valid], x2_line[valid],
                        color=color, linewidth=2, label=label, zorder=3)
            elif abs(a1) > 1e-10:
                x1_val = con.rhs / a1
                ax.axvline(x=x1_val, color=color, linewidth=2, label=label, zorder=3)

        # ── Axes (non-negativity) ────────────────────────────────
        ax.axhline(0, color=PALETTE["subtext"], linewidth=1.2, linestyle="--", alpha=0.6)
        ax.axvline(0, color=PALETTE["subtext"], linewidth=1.2, linestyle="--", alpha=0.6)

        # ── Extreme points ───────────────────────────────────────
        for pt in r.extreme_points:
            z_val = m.evaluate_objective(pt)
            ax.scatter(*pt, s=70, color=PALETTE["vertex"], zorder=6, alpha=0.85)
            ax.annotate(f"({pt[0]:.2f}, {pt[1]:.2f})\nZ={z_val:.2f}",
                        xy=pt, xytext=(pt[0] + 0.15, pt[1] + 0.15),
                        fontsize=7.5, color=PALETTE["vertex"],
                        bbox=dict(boxstyle="round,pad=0.3", fc=PALETTE["bg"], alpha=0.7))

        # ── Objective function iso-lines ─────────────────────────
        if r.x:
            c1, c2 = m.objective_coefficients
            z_opt = r.objective_value
            for frac in [0.4, 0.7, 1.0]:
                z_iso = z_opt * frac
                if abs(c2) > 1e-10:
                    x2_iso = (z_iso - c1 * x1_vals) / c2
                    ax.plot(x1_vals, x2_iso, "--",
                            color=PALETTE["accent"], alpha=0.3 + 0.25 * frac,
                            linewidth=1, zorder=2)

        # ── Optimal point ────────────────────────────────────────
        if r.x:
            ax.scatter(*r.x, s=250, color=PALETTE["optimal"],
                       zorder=8, marker="*", edgecolors="white", linewidth=0.8)
            ax.annotate(
                f"  ★ OPTIMAL\n  x₁={r.x[0]:.4f}\n  x₂={r.x[1]:.4f}\n  Z={r.objective_value:.4f}",
                xy=r.x, xytext=(r.x[0] + (x1_max * 0.08), r.x[1] + (x2_max * 0.05)),
                fontsize=9, color=PALETTE["optimal"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.4", fc=PALETTE["bg_light"],
                          ec=PALETTE["optimal"], alpha=0.9),
                arrowprops=dict(arrowstyle="->", color=PALETTE["optimal"], lw=1.5)
            )

        ax.set_xlim(x1_min, x1_max)
        ax.set_ylim(x2_min, x2_max)
        ax.set_xlabel(m.variable_names[0], fontsize=11, labelpad=8)
        ax.set_ylabel(m.variable_names[1], fontsize=11, labelpad=8)
        ax.set_title(f"{m.problem_name}  —  Feasible Region & Optimal Solution",
                     fontsize=13, color=PALETTE["text"], pad=14)
        ax.legend(loc="upper right", fontsize=8.5,
                  facecolor=PALETTE["bg_light"], edgecolor=PALETTE["grid"],
                  labelcolor=PALETTE["text"])

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        plt.close()
        print(f"  [Visualization] Saved: {save_path}")
        return save_path


# ─────────────────────────────────────────────
# Simplex Path Animation (2D)
# ─────────────────────────────────────────────

class SimplexAnimator:
    def __init__(self, model: LPModel, result: SolverResult):
        self.model = model
        self.result = result

    def plot_simplex_path(self, save_path: str = "simplex_path.png"):
        """Static version showing the path through extreme points."""
        m = self.model
        r = self.result
        if m.n_vars != 2 or not r.extreme_points:
            print("  [Animator] Skipping — requires 2 variables and graphical result.")
            return None

        fig, ax = _dark_fig(figsize=(11, 8))

        # Shade feasible region
        X1, X2 = np.meshgrid(np.linspace(0, max(p[0] for p in r.extreme_points) * 1.3 + 2,
                                          300),
                              np.linspace(0, max(p[1] for p in r.extreme_points) * 1.3 + 2,
                                          300))
        feasible_mask = np.ones(X1.shape, dtype=bool)
        for con in m.constraints:
            a1, a2 = con.coefficients[0], con.coefficients[1]
            lhs = a1 * X1 + a2 * X2
            if con.sense == "<=":
                feasible_mask &= lhs <= con.rhs + 1e-8
            elif con.sense == ">=":
                feasible_mask &= lhs >= con.rhs - 1e-8
        if m.non_negativity:
            feasible_mask &= (X1 >= -1e-8) & (X2 >= -1e-8)

        ax.contourf(X1, X2, feasible_mask.astype(float),
                    levels=[0.5, 1.5], colors=[PALETTE["feasible"]], alpha=0.12)

        # All extreme points
        for pt in r.extreme_points:
            ax.scatter(*pt, s=60, color=PALETTE["vertex"], zorder=5, alpha=0.7)

        # Simplex path: follow basic feasible solutions from steps
        if r.simplex_steps:
            # Build trajectory from simplex steps (extract x1, x2 from basis)
            trajectory = []
            for step in r.simplex_steps:
                x_step = np.zeros(m.n_vars)
                for i, bv in enumerate(step.basis):
                    if bv < m.n_vars:
                        x_step[bv] = step.tableau[i, -1]
                if m.is_feasible(x_step.tolist()):
                    trajectory.append(x_step.tolist())

            if len(trajectory) >= 2:
                xs = [p[0] for p in trajectory]
                ys = [p[1] for p in trajectory]
                ax.plot(xs, ys, color=PALETTE["path"], linewidth=2.5,
                        zorder=6, alpha=0.85, label="Simplex path")
                for k, pt in enumerate(trajectory):
                    ax.scatter(*pt, s=90, color=PALETTE["path"], zorder=7)
                    ax.annotate(f"  Step {k}", xy=pt, fontsize=7.5,
                                color=PALETTE["path"])

        # Optimal
        if r.x:
            ax.scatter(*r.x, s=280, color=PALETTE["optimal"],
                       marker="*", zorder=9, edgecolors="white", linewidth=0.8)

        ax.set_xlim(0, X1.max())
        ax.set_ylim(0, X2.max())
        ax.set_xlabel(m.variable_names[0], fontsize=10)
        ax.set_ylabel(m.variable_names[1], fontsize=10)
        ax.set_title("Simplex Path Through Feasible Region", fontsize=12,
                     color=PALETTE["text"], pad=12)
        ax.legend(facecolor=PALETTE["bg_light"], edgecolor=PALETTE["grid"],
                  labelcolor=PALETTE["text"])
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        plt.close()
        print(f"  [Visualization] Saved: {save_path}")
        return save_path


# ─────────────────────────────────────────────
# 3D Visualization (3 variables)
# ─────────────────────────────────────────────

class Visualizer3D:
    def __init__(self, model: LPModel, result: SolverResult):
        self.model = model
        self.result = result

    def plot_3d(self, save_path: str = "plot_3d.png"):
        m = self.model
        r = self.result
        if m.n_vars < 3:
            return None

        fig = plt.figure(figsize=(13, 9))
        fig.patch.set_facecolor(PALETTE["bg"])
        ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor(PALETTE["bg_light"])

        # Grid
        v_range = max(abs(con.rhs) for con in m.constraints) * 1.3 + 2
        grid = np.linspace(0, v_range, 25)
        X1, X2 = np.meshgrid(grid, grid)

        # Plot constraint planes
        for idx, con in enumerate(m.constraints):
            a = con.coefficients
            color = COLORS[idx % len(COLORS)]
            if abs(a[2]) > 1e-10:
                X3 = (con.rhs - a[0] * X1 - a[1] * X2) / a[2]
                mask = (X3 >= 0) & (X3 <= v_range)
                X3_plot = np.where(mask, X3, np.nan)
                ax.plot_surface(X1, X2, X3_plot, alpha=0.2, color=color,
                                label=con.label or f"C{idx+1}")

        # Objective function surface (iso-surface at optimal)
        if r.x and r.objective_value is not None:
            c = m.objective_coefficients
            if abs(c[2]) > 1e-10:
                z_opt = r.objective_value
                X3_obj = (z_opt - c[0] * X1 - c[1] * X2) / c[2]
                mask = (X3_obj >= 0) & (X3_obj <= v_range)
                X3_obj_plot = np.where(mask, X3_obj, np.nan)
                ax.plot_surface(X1, X2, X3_obj_plot, alpha=0.15,
                                color=PALETTE["accent"])

        # Optimal point
        if r.x:
            x = r.x
            ax.scatter(*x[:3], s=300, color=PALETTE["optimal"],
                       marker="*", zorder=10, depthshade=False)
            ax.text(x[0], x[1], x[2],
                    f"★ Z={r.objective_value:.3f}\n({x[0]:.2f},{x[1]:.2f},{x[2]:.2f})",
                    color=PALETTE["optimal"], fontsize=8, fontweight="bold")

        ax.set_xlabel(m.variable_names[0], color=PALETTE["text"])
        ax.set_ylabel(m.variable_names[1], color=PALETTE["text"])
        ax.set_zlabel(m.variable_names[2], color=PALETTE["text"])
        ax.tick_params(colors=PALETTE["subtext"])
        ax.set_title(f"{m.problem_name} — 3D View", fontsize=12,
                     color=PALETTE["text"], pad=14)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        plt.close()
        print(f"  [Visualization] Saved: {save_path}")
        return save_path


# ─────────────────────────────────────────────
# Simplex Tableau Visualization
# ─────────────────────────────────────────────

def plot_simplex_tableau(result: SolverResult,
                          save_path: str = "simplex_tableau.png"):
    """Render simplex tableaux as a figure."""
    steps = result.simplex_steps
    if not steps:
        return None

    n_steps = min(len(steps), 6)
    fig, axes = plt.subplots(1, n_steps, figsize=(min(5 * n_steps, 28), 5))
    if n_steps == 1:
        axes = [axes]
    fig.patch.set_facecolor(PALETTE["bg"])

    for ax, step in zip(axes, steps[:n_steps]):
        T = step.tableau
        n_rows, n_cols = T.shape
        ax.set_facecolor(PALETTE["bg_light"])
        ax.set_xlim(-0.5, n_cols - 0.5)
        ax.set_ylim(-0.5, n_rows - 0.5)
        ax.invert_yaxis()
        ax.axis("off")

        for r in range(n_rows):
            for c in range(n_cols):
                val = T[r, c]
                color = PALETTE["text"]
                bg = PALETTE["bg_light"]
                if step.entering == c and step.leaving == r:
                    bg = PALETTE["optimal"]
                    color = "#000000"
                elif step.entering == c:
                    bg = "#1f4e79"
                elif step.leaving is not None and step.leaving == r:
                    bg = "#4a1f00"
                ax.text(c, r, f"{val:.2f}", ha="center", va="center",
                        fontsize=7.5, color=color, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.3", fc=bg, ec=PALETTE["grid"], lw=0.5))

        ax.set_title(f"Iter {step.iteration}", fontsize=8.5,
                     color=PALETTE["subtext"], pad=6)

    fig.suptitle("Simplex Tableau — Step by Step", fontsize=12,
                 color=PALETTE["text"], y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  [Visualization] Saved: {save_path}")
    return save_path


# ─────────────────────────────────────────────
# Sensitivity / Shadow Price Chart
# ─────────────────────────────────────────────

def plot_sensitivity(result: SolverResult, model: LPModel,
                     save_path: str = "sensitivity.png"):
    if not result.dual_info:
        return None

    di = result.dual_info
    labels = [model.constraints[i].label or f"C{i+1}"
              for i in range(model.n_constraints)]
    values = di.dual_variables

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(PALETTE["bg"])

    # ── Shadow prices bar ────────────────────────────────────
    ax1.set_facecolor(PALETTE["bg_light"])
    colors_bar = [PALETTE["optimal"] if v > 1e-8 else PALETTE["subtext"] for v in values]
    bars = ax1.barh(labels, values, color=colors_bar, edgecolor=PALETTE["grid"],
                    linewidth=0.7, height=0.55)
    for bar, val in zip(bars, values):
        ax1.text(bar.get_width() + max(abs(v) for v in values) * 0.02, bar.get_y() + 0.25,
                 f"{val:.4f}", va="center", fontsize=9, color=PALETTE["text"])
    ax1.set_xlabel("Shadow Price", fontsize=10, color=PALETTE["text"])
    ax1.set_title("Shadow Prices (Dual Variables)", fontsize=11,
                  color=PALETTE["text"], pad=10)
    ax1.axvline(0, color=PALETTE["subtext"], linewidth=0.8)
    ax1.grid(True, axis="x", linewidth=0.4, color=PALETTE["grid"])
    ax1.tick_params(colors=PALETTE["subtext"])

    # ── Objective ranging ────────────────────────────────────
    ax2.set_facecolor(PALETTE["bg_light"])
    if result.sensitivity and "objective_ranging" in result.sensitivity:
        ranging = result.sensitivity["objective_ranging"]
        var_names = list(ranging.keys())
        lbs = [ranging[k]["lower_bound"] for k in var_names]
        ubs = [ranging[k]["upper_bound"] for k in var_names]
        curs = [ranging[k]["current"] for k in var_names]
        y_pos = range(len(var_names))

        for yi, (lb, ub, cur) in enumerate(zip(lbs, ubs, curs)):
            lb_plot = max(lb, cur - abs(cur) * 2 - 5)
            ub_plot = min(ub, cur + abs(cur) * 2 + 5) if ub != float("inf") else cur + abs(cur) * 2 + 5
            ax2.barh(yi, ub_plot - lb_plot, left=lb_plot,
                     color=PALETTE["feasible"], alpha=0.4, height=0.5,
                     edgecolor=PALETTE["constraint"])
            ax2.scatter(cur, yi, color=PALETTE["optimal"], s=90, zorder=5)

        ax2.set_yticks(list(y_pos))
        ax2.set_yticklabels(var_names, fontsize=9, color=PALETTE["text"])
        ax2.set_xlabel("Coefficient Value", fontsize=10, color=PALETTE["text"])
        ax2.set_title("Objective Coefficient Ranges", fontsize=11,
                      color=PALETTE["text"], pad=10)
        ax2.grid(True, axis="x", linewidth=0.4, color=PALETTE["grid"])
        ax2.tick_params(colors=PALETTE["subtext"])
    else:
        ax2.text(0.5, 0.5, "No sensitivity data", ha="center", va="center",
                 transform=ax2.transAxes, color=PALETTE["subtext"])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  [Visualization] Saved: {save_path}")
    return save_path
