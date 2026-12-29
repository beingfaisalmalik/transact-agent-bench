"""
Generates IEEE Transactions Publication-Quality Figures (Vector PDF + 300 DPI PNG)
from the authentic experimental output in results/all_experimental_results.json.
"""

from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


# IEEE Transactions Typography & Styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})

PALETTE = {
    "ReAct-NoTx": "#8c8c8c",
    "AutoGen-NaiveMA": "#d95f02",
    "Reflexion-Retry": "#e6ab02",
    "SagaLLM-Reactive": "#7570b3",
    "Pessimistic-2PL": "#66a61e",
    "TransactAgent": "#0b559f",
}


def save_both(fig: plt.Figure, out_dir: str, basename: str) -> None:
    pdf_p = os.path.join(out_dir, f"{basename}.pdf")
    png_p = os.path.join(out_dir, f"{basename}.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {basename}.pdf and {basename}.png")


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#f4f7fb", ec="#1f4e78", lw=1.2, title_color="#0d253f"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                fontsize=7.7, fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + h * 0.31, subtitle, ha="center", va="center",
                fontsize=6.6, color="#262626", linespacing=1.22, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=7.9, fontweight="bold", color=title_color, zorder=3)


def draw_arrow(ax, x1, y1, x2, y2, label="", color="#2c3e50", style="-|>", lw=1.15, rad=0.0, lx=None, ly=None):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=9.5,
        linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=4
    )
    ax.add_patch(arr)
    if label:
        mx = lx if lx is not None else (x1 + x2) / 2
        my = ly if ly is not None else (y1 + y2) / 2
        ax.text(
            mx, my, label, ha="center", va="center",
            fontsize=6.4, color=color, fontweight="bold", zorder=5,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88)
        )


def generate_fig1_architecture(out_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(7.16, 3.55))  # IEEE double-column width = 7.16 in
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Column 1: Multi-Agent Reasoning & Epistemic Layer (x: 0.01 .. 0.24)
    draw_box(ax, 0.01, 0.72, 0.23, 0.23, "Concurrent LLM Agents",
             "Intake | Resource | Compliance\nContext Buffers $C = \\{C_1 \\dots C_M\\}$",
             fc="#eef4fa", ec="#1b4f72", lw=1.3)
    draw_box(ax, 0.01, 0.40, 0.23, 0.22, "Epistemic Risk Estimator",
             "Semantic Entropy $u_t \\in [0, 1]$\nNormalized Blast Factor $\\tilde{B}(a_t)$",
             fc="#fef9e7", ec="#b7950b", lw=1.2, title_color="#5d4c06")
    draw_box(ax, 0.01, 0.07, 0.23, 0.23, "CGCR Replanner",
             "Symbolic Negation Guard $\\neg\\phi_k$\nBounded Counterfactual Replay",
             fc="#f4ecf7", ec="#6c3483", lw=1.2, title_color="#4a235a")

    # Column 2: Transactional Control Plane (x: 0.32 .. 0.61)
    draw_box(ax, 0.32, 0.72, 0.29, 0.23, "1. Risk-Blast Gate (ERBG)",
             "$\\mathcal{R}(a_t) = u_t[\\alpha_r\\psi(\\kappa) + (1-\\alpha_r)\\tilde{B}]$\nAllow ($\\mathcal{R} \\leq \\tau$) vs. Intercept ($\\mathcal{R} > \\tau$)",
             fc="#e8f8f5", ec="#117864", lw=1.4, title_color="#0b5345")
    draw_box(ax, 0.32, 0.40, 0.29, 0.22, "2. Irreversible Staging (2PIS)",
             "Deferred Commit Buffer ($\\kappa = \\infty$)\nInvariant Barrier $\\Phi(S') = \\mathrm{True}$",
             fc="#ebf5fb", ec="#1f618d", lw=1.3, title_color="#154360")
    draw_box(ax, 0.32, 0.07, 0.29, 0.23, "3. MinCut-Rollback & Purge",
             "Reverse-Topo Compensation on $\\mathcal{T}_S(v_f)$\nContext Purge on $\\mathcal{T}_C(v_f)$ (Zero ICSDR)",
             fc="#fdedec", ec="#922b21", lw=1.3, title_color="#641e16")

    # Column 3: Provenance DAG & Enterprise Execution (x: 0.69 .. 0.99)
    draw_box(ax, 0.69, 0.56, 0.30, 0.39, "Bipartite Causal DAG $\\mathcal{G}_{\\mathrm{SC}}$",
             "Storage Nodes $\\mathcal{V}_S$ (RAW/WAW)\nContext Nodes $\\mathcal{V}_C$ (Read-From)\n$O(|\\mathcal{V}| + |\\mathcal{E}|)$ Causal Closure",
             fc="#f2f4f4", ec="#2c3e50", lw=1.4, title_color="#1b2631")
    draw_box(ax, 0.69, 0.07, 0.30, 0.38, "Enterprise State & Tools",
             "ERP-O2C | Fin-Settle | HIMS-Care\nReversible ($\\kappa=0$), Costly ($\\kappa>0$),\n& Irreversible External Webhooks",
             fc="#eaf2f8", ec="#1b4f72", lw=1.4, title_color="#154360")

    # Clean Non-Overlapping Orthogonal / Direct Arrows
    draw_arrow(ax, 0.24, 0.84, 0.32, 0.84, "Proposal $a_t$", "#1b4f72", lx=0.28, ly=0.875)
    draw_arrow(ax, 0.125, 0.72, 0.125, 0.62, "$a_t$", "#5d4c06", lx=0.15, ly=0.67)
    draw_arrow(ax, 0.24, 0.52, 0.32, 0.76, "$u_t, \\tilde{B}$", "#b7950b", lx=0.275, ly=0.65)
    draw_arrow(ax, 0.465, 0.72, 0.465, 0.62, "$\\kappa=\\infty$", "#1f618d", lx=0.505, ly=0.67)
    draw_arrow(ax, 0.61, 0.83, 0.69, 0.83, "Log $\\mathcal{V}_S,\\mathcal{V}_C$", "#2c3e50", lx=0.65, ly=0.865)
    draw_arrow(ax, 0.61, 0.48, 0.69, 0.33, "Commit", "#117864", lx=0.65, ly=0.435)
    draw_arrow(ax, 0.84, 0.56, 0.84, 0.45, "$\\Phi(S)$ Audit", "#2c3e50", lx=0.895, ly=0.505)
    draw_arrow(ax, 0.69, 0.18, 0.61, 0.18, "Fault $v_f$", "#922b21", lx=0.65, ly=0.145)
    draw_arrow(ax, 0.32, 0.18, 0.24, 0.18, "Guard $\\neg\\phi_k$", "#6c3483", lx=0.28, ly=0.145)
    draw_arrow(ax, 0.125, 0.30, 0.125, 0.40, "Replay", "#6c3483", lx=0.16, ly=0.35)
    draw_arrow(ax, 0.32, 0.74, 0.24, 0.26, "$\\mathcal{R}>\\tau$", "#922b21", rad=0.12, lx=0.268, ly=0.48)
    draw_arrow(ax, 0.61, 0.26, 0.69, 0.62, "Purge $\\mathcal{T}(v_f)$", "#922b21", rad=-0.10, lx=0.65, ly=0.545)

    save_both(fig, out_dir, "fig1_architecture")


def generate_fig2_cross_domain(data: dict, out_dir: str) -> None:
    main_res = data["main_results"]
    methods = [
        "ReAct-NoTx",
        "AutoGen-NaiveMA",
        "Reflexion-Retry",
        "SagaLLM-Reactive",
        "Pessimistic-2PL",
        "TransactAgent",
    ]
    domains = ["ERP-O2C", "Fin-Settle", "HIMS-Care"]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75))

    x = np.arange(len(domains))
    width = 0.13

    # Panel (a): Valid Branch Completion Rate (VCR %)
    ax = axes[0]
    for idx, m in enumerate(methods):
        means = [main_res[m]["by_domain"][d]["vcr"]["mean"] for d in domains]
        stds = [main_res[m]["by_domain"][d]["vcr"]["std"] for d in domains]
        offset = (idx - 2.5) * width
        ax.bar(
            x + offset, means, width, yerr=stds, capsize=2,
            label=m, color=PALETTE[m], edgecolor="black", linewidth=0.45, alpha=0.92
        )
    ax.set_title("(a) Valid Branch Completion Rate (VCR % ↑)")
    ax.set_xticks(x)
    ax.set_xticklabels(domains)
    ax.set_ylabel("Valid Completion Rate (%)")
    ax.set_ylim(0, 106)

    # Panel (b): Residual State Corruption (RSCR %) & Irreversible Safety Violation
    ax2 = axes[1]
    for idx, m in enumerate(methods):
        means = [main_res[m]["by_domain"][d]["rscr"]["mean"] for d in domains]
        stds = [main_res[m]["by_domain"][d]["rscr"]["std"] for d in domains]
        offset = (idx - 2.5) * width
        ax2.bar(
            x + offset, means, width, yerr=stds, capsize=2,
            label=m, color=PALETTE[m], edgecolor="black", linewidth=0.45, alpha=0.92
        )
    ax2.set_title("(b) Residual State Corruption Rate (RSCR % ↓)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(domains)
    ax2.set_ylabel("Corrupted Episodes (%)")
    ax2.set_ylim(0, 102)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    save_both(fig, out_dir, "fig2_cross_domain_performance")


def generate_fig3_fault_robustness(data: dict, out_dir: str) -> None:
    sweep = data["fault_rate_sweep"]
    pfs = sorted([float(k) for k in sweep.keys()])
    pf_keys = [str(p) for p in pfs]
    methods = ["ReAct-NoTx", "Reflexion-Retry", "SagaLLM-Reactive", "TransactAgent"]
    markers = {"ReAct-NoTx": "s", "Reflexion-Retry": "^", "SagaLLM-Reactive": "D", "TransactAgent": "o"}

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55))

    # Panel (a): VCR vs Fault Probability
    for m in methods:
        ys = [sweep[k][m]["vcr"]["mean"] for k in pf_keys]
        ci = [sweep[k][m]["vcr"]["ci95"] for k in pf_keys]
        axes[0].plot(pfs, ys, marker=markers[m], linewidth=1.6, markersize=4.5, label=m, color=PALETTE[m])
        axes[0].fill_between(pfs, np.array(ys) - np.array(ci), np.array(ys) + np.array(ci), color=PALETTE[m], alpha=0.14)

    axes[0].set_title("(a) Throughput Retention vs. Agent Fault Rate")
    axes[0].set_xlabel("Per-Step Tool Hallucination Probability ($p_f$)")
    axes[0].set_ylabel("Valid Completion Rate (%) ↑")
    axes[0].set_ylim(0, 105)

    # Panel (b): Irreversible Safety Violation Rate (ISVR %) vs Fault Probability
    for m in methods:
        ys = [sweep[k][m]["isvr"]["mean"] for k in pf_keys]
        ci = [sweep[k][m]["isvr"]["ci95"] for k in pf_keys]
        axes[1].plot(pfs, ys, marker=markers[m], linewidth=1.6, markersize=4.5, label=m, color=PALETTE[m])
        axes[1].fill_between(pfs, np.maximum(0, np.array(ys) - np.array(ci)), np.array(ys) + np.array(ci), color=PALETTE[m], alpha=0.14)

    axes[1].set_title("(b) Irreversible Safety Violations vs. Fault Rate")
    axes[1].set_xlabel("Per-Step Tool Hallucination Probability ($p_f$)")
    axes[1].set_ylabel("Irreversible Violation Rate (%) ↓")
    axes[1].set_ylim(-2, 85)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.09))
    fig.tight_layout()
    save_both(fig, out_dir, "fig3_fault_robustness")


def generate_fig4_ablation_and_tau(data: dict, out_dir: str) -> None:
    abl = data["ablation_results"]
    variants = [
        "TransactAgent (Full)",
        "w/o ERBG",
        "w/o 2PIS",
        "w/o CtxSanitize",
        "w/o MinCut (Full-Abort)",
        "w/o CGCR",
    ]
    short_labels = ["Full", "w/o ERBG", "w/o 2PIS", "w/o CtxSan", "w/o MinCut", "w/o CGCR"]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.65))

    x = np.arange(len(variants))
    w = 0.26
    vcr_vals = [abl[v]["overall"]["vcr"]["mean"] for v in variants]
    icsdr_vals = [abl[v]["overall"]["icsdr"]["mean"] for v in variants]
    isvr_vals = [abl[v]["overall"]["isvr"]["mean"] for v in variants]

    axes[0].bar(x - w, vcr_vals, w, label="VCR (%) ↑", color="#0b559f", edgecolor="black", linewidth=0.45)
    axes[0].bar(x, icsdr_vals, w, label="ICSDR (%) ↓", color="#d95f02", edgecolor="black", linewidth=0.45)
    axes[0].bar(x + w, isvr_vals, w, label="ISVR (%) ↓", color="#c0392b", edgecolor="black", linewidth=0.45)
    axes[0].set_title("(a) Component-Wise Ablation Analysis")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, rotation=22, ha="right")
    axes[0].set_ylabel("Rate (%)")
    axes[0].set_ylim(0, 122)
    axes[0].legend(loc="upper center", ncol=3, fontsize=7.0, frameon=True)

    # Panel (b): Risk-Gate Threshold tau sensitivity
    tau_sw = data["tau_sensitivity_sweep"]
    taus = sorted([float(k) for k in tau_sw.keys()])
    t_keys = [f"{t:.2f}" for t in taus]
    vcr_t = [tau_sw[k]["vcr"]["mean"] for k in t_keys]
    mcuc_t = [tau_sw[k]["mcuc"]["mean"] for k in t_keys]

    ax_b1 = axes[1]
    ax_b2 = ax_b1.twinx()
    ax_b2.spines["top"].set_visible(False)

    l1 = ax_b1.plot(taus, vcr_t, "o-", color="#0b559f", linewidth=1.6, markersize=4.5, label="VCR (%) ↑")
    l2 = ax_b2.plot(taus, mcuc_t, "s--", color="#d95f02", linewidth=1.5, markersize=4.5, label="Unwind Cost (MCUC) ↓")
    ax_b1.axvline(0.28, color="#117864", linestyle=":", linewidth=1.2, label="Operating $\\tau=0.28$")

    ax_b1.set_title("(b) Risk-Blast Threshold ($\\tau$) Sensitivity")
    ax_b1.set_xlabel("Epistemic Risk-Blast Gate Threshold ($\\tau$)")
    ax_b1.set_ylabel("Valid Completion Rate (%)", color="#0b559f")
    ax_b2.set_ylabel("Mean Compensation Cost (MCUC)", color="#d95f02")
    ax_b2.grid(False)

    lines = l1 + l2
    labs = [l.get_label() for l in lines]
    ax_b1.legend(lines, labs, loc="lower right", frameon=True)

    fig.tight_layout()
    save_both(fig, out_dir, "fig4_ablation_and_tau")


def generate_fig5_scalability(data: dict, out_dir: str) -> None:
    rows = data["scalability_benchmark"]
    nodes = np.array([r["nodes"] for r in rows], dtype=float)
    mean_ms = np.array([r["mean_ms"] for r in rows], dtype=float)
    p95_ms = np.array([r["p95_ms"] for r in rows], dtype=float)
    std_ms = np.array([r["std_ms"] for r in rows], dtype=float)

    # Linear O(|V| + |E|) fit
    coeffs = np.polyfit(nodes, mean_ms, 1)
    fit_line = np.polyval(coeffs, nodes)
    ss_res = np.sum((mean_ms - fit_line) ** 2)
    ss_tot = np.sum((mean_ms - np.mean(mean_ms)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot if ss_tot > 0 else 0.0)

    fig, ax = plt.subplots(figsize=(3.5, 2.35))  # IEEE single-column figure width = 3.5 in
    ax.plot(nodes, mean_ms, "o-", color="#0b559f", linewidth=1.6, markersize=4.5, label="Measured Mean Latency")
    ax.plot(nodes, p95_ms, "^:", color="#7570b3", linewidth=1.3, markersize=4.0, label="95th Percentile Latency")
    ax.plot(nodes, fit_line, "--", color="#c0392b", linewidth=1.2, label=f"Linear Fit ($R^2={r2:.4f}$)")
    ax.fill_between(nodes, np.maximum(0, mean_ms - std_ms), mean_ms + std_ms, color="#0b559f", alpha=0.14)

    ax.set_title("MinCut-Rollback & Sanitization Scalability")
    ax.set_xlabel("Bipartite Provenance Graph Nodes ($|\\mathcal{V}_S \\cup \\mathcal{V}_C|$)")
    ax.set_ylabel("Rollback & Purge Latency (ms)")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    save_both(fig, out_dir, "fig5_scalability")


def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(__file__))
    res_path = os.path.join(base_dir, "results", "all_experimental_results.json")
    fig_dir = os.path.join(base_dir, "figures")
    paper_fig_dir = os.path.join(base_dir, "paper", "figures")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(paper_fig_dir, exist_ok=True)

    with open(res_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for target_dir in (fig_dir, paper_fig_dir):
        generate_fig1_architecture(target_dir)
        generate_fig2_cross_domain(data, target_dir)
        generate_fig3_fault_robustness(data, target_dir)
        generate_fig4_ablation_and_tau(data, target_dir)
        generate_fig5_scalability(data, target_dir)


if __name__ == "__main__":
    main()
