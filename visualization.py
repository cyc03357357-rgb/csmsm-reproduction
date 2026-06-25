"""
Visualization module for CSMSM spatial IPD simulation.

Generates:
  - Figure 5-style dual-axis population/payoff curves
  - Figure 4/8-style spatial color-block snapshots
  - Figure 7-style multi-subplot opponent comparison
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os


# --- Color scheme ---
CSMSM_COLOR = '#1f1f1f'
TFT_COLOR = '#f0f0f0'
MASTER_COLOR = '#2c7bb6'
SLAVE_COLOR = '#d7191c'
SNAPSHOT_CSMSM = '#1a6b3c'    # Forest green
SNAPSHOT_OPPONENT = '#f5c842'  # Golden yellow
OPPONENT_COLORS = {
    'TFT': '#f0f0f0',
    'AllC': '#1b9e77',
    'AllD': '#d95f02',
    'TFTT': '#7570b3',
    'Grim': '#e7298a',
}


def setup_plot_style():
    """Configure matplotlib for publication-quality figures."""
    sns.set_style("whitegrid")
    plt.rcParams.update({
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 13,
        'legend.fontsize': 11,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'font.family': 'sans-serif',
    })


def plot_figure5(history, opponent_ratios, opponent_name, output_dir, auto_zoom=True):
    """
    Generate Figure 5: dual-axis population ratio and payoff curves.

    Parameters
    ----------
    history : dict
        Simulation history with keys: generation, csmsm_ratio, master_ratio,
        slave_ratio, master_avg_payoff, slave_avg_payoff.
    opponent_ratios : dict
        Maps opponent strategy ID to list of ratios per generation.
    opponent_name : str
        Name of the opponent strategy.
    output_dir : str
        Directory to save figures and CSV data.
    auto_zoom : bool
        If True, auto-detect extinction generation and zoom left subplot.
    """
    setup_plot_style()

    generations = np.array(history['generation'])
    csmsm_ratio = np.array(history['csmsm_ratio']) * 100
    master_avg = np.array(history['master_avg_payoff'])
    slave_avg = np.array(history['slave_avg_payoff'])

    # Get opponent ratio
    opp_ratios = None
    for opp_id, ratios in opponent_ratios.items():
        opp_ratios = np.array(ratios) * 100
        break

    # Auto-detect extinction generation for zoom
    if auto_zoom:
        ext_gen = None
        for i, r in enumerate(history['csmsm_ratio']):
            if r >= 0.999:
                ext_gen = history['generation'][i]
                break
        zoom_left = (ext_gen is not None and ext_gen <= 20)
    else:
        zoom_left = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # --- Left subplot (5a): Population ratios ---
    mark_every = max(1, len(generations) // 20)
    ax1.plot(generations, csmsm_ratio, color='#1f1f1f', linewidth=2,
             label='CSMSM', linestyle='-', marker='o', markersize=4, markevery=mark_every)
    if opp_ratios is not None:
        ax1.plot(generations, opp_ratios, color='#999999', linewidth=2,
                 label=opponent_name, linestyle='--', marker='s', markersize=4, markevery=mark_every)
    ax1.set_xlabel('Generation')
    ax1.set_ylabel('Population Ratio (%)')
    ax1.set_title('(a) Population Dynamics')
    ax1.legend(loc='best')
    ax1.set_ylim(-2, 102)

    if zoom_left:
        ax1.set_xlim(0, ext_gen + 5)
        ax1.set_title(f'(a) Population Dynamics (zoom to Gen {ext_gen + 5})')
    else:
        ax1.set_xlim(0, generations[-1])

    # --- Right subplot (5b): Average payoffs per round (4 curves) ---
    csmsm_avg = np.array(history['csmsm_avg_payoff'])
    opp_avg = np.array(history['opponent_avg_payoff'])

    ax2.plot(generations, csmsm_avg, color='#1f1f1f', linewidth=2,
             label='CSMSM (all)', linestyle='-', marker='o', markersize=4, markevery=mark_every)
    ax2.plot(generations, master_avg, color=MASTER_COLOR, linewidth=1.5,
             label='Master', linestyle='--', marker='s', markersize=4, markevery=mark_every)
    ax2.plot(generations, slave_avg, color=SLAVE_COLOR, linewidth=1.5,
             label='Slave', linestyle='--', marker='^', markersize=4, markevery=mark_every)
    ax2.plot(generations, opp_avg, color='#999999', linewidth=1.5,
             label=f'{opponent_name}', linestyle=':', marker='d', markersize=4, markevery=mark_every)
    ax2.set_xlabel('Generation')
    ax2.set_ylabel('Total Payoff (8 games)')
    ax2.set_title('(b) Average Payoff per Generation')
    ax2.legend(loc='best')
    ax2.set_xlim(0, 20)

    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'figure5_population_payoff.png')
    fig.savefig(fig_path)
    plt.close(fig)
    print(f"  Saved Figure 5: {fig_path}")

    # --- Save CSV data ---
    _save_population_csv(history, opponent_ratios, opponent_name, output_dir)
    _save_payoff_csv(history, output_dir)


def _save_population_csv(history, opponent_ratios, opponent_name, output_dir):
    """Save generation vs population CSV."""
    import csv
    path = os.path.join(output_dir, 'generation_vs_population.csv')
    generations = history['generation']
    csmsm = history['csmsm_ratio']
    opp_ratios = None
    for ratios in opponent_ratios.values():
        opp_ratios = ratios
        break

    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Generation', 'CSMSM_Ratio', f'{opponent_name}_Ratio'])
        for i in range(len(generations)):
            opp_val = opp_ratios[i] if opp_ratios and i < len(opp_ratios) else 0
            writer.writerow([generations[i], csmsm[i], opp_val])
    print(f"  Saved CSV: {path}")


def _save_payoff_csv(history, output_dir):
    """Save generation vs payoff CSV."""
    import csv
    path = os.path.join(output_dir, 'generation_vs_payoff.csv')
    generations = history['generation']
    master_avg = history['master_avg_payoff']
    slave_avg = history['slave_avg_payoff']
    csmsm_avg = history['csmsm_avg_payoff']
    opp_avg = history['opponent_avg_payoff']

    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Generation', 'CSMSM_AvgPayoff', 'Master_AvgPayoff',
                          'Slave_AvgPayoff', 'Opponent_AvgPayoff'])
        for i in range(len(generations)):
            writer.writerow([generations[i], csmsm_avg[i], master_avg[i],
                              slave_avg[i], opp_avg[i]])
    print(f"  Saved CSV: {path}")


def plot_spatial_snapshots(snapshots, generations, output_dir, prefix='figure4',
                          opponent_name='Opponent'):
    """
    Generate spatial color-block snapshots (Figure 4/8).

    Parameters
    ----------
    snapshots : list of np.ndarray
        Each snapshot is a 2D grid of strategy IDs.
    generations : list of int
        Generation number for each snapshot.
    output_dir : str
    prefix : str
        Filename prefix.
    opponent_name : str
        Name of the opponent strategy for the legend.
    """
    setup_plot_style()
    n = len(snapshots)

    # Adaptive layout: 1 row for <=4 panels, 2 rows for >4
    if n <= 4:
        nrows, ncols = 1, n
    else:
        nrows = 2
        ncols = int(np.ceil(n / 2))

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 4.5 * nrows))
    axes = axes.flatten() if n > 1 else [axes]

    # Color map: CSMSM = forest green, opponent = golden yellow
    cmap = matplotlib.colors.ListedColormap([SNAPSHOT_CSMSM, SNAPSHOT_OPPONENT])

    for idx, (snap, gen) in enumerate(zip(snapshots, generations)):
        ax = axes[idx]
        binary_grid = (snap != 0).astype(int)
        ax.imshow(binary_grid, cmap=cmap, interpolation='nearest', aspect='equal')
        ax.set_title(f'Generation {gen}', fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])

    # Hide unused subplots
    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)

    # Add colorbar legend
    legend_elements = [
        mpatches.Patch(color=SNAPSHOT_CSMSM, label='CSMSM'),
        mpatches.Patch(color=SNAPSHOT_OPPONENT, label=opponent_name),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=2,
               fontsize=11, frameon=True)

    plt.subplots_adjust(hspace=0.35, wspace=0.15)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig_path = os.path.join(output_dir, f'{prefix}_spatial_snapshots.png')
    fig.savefig(fig_path)
    plt.close(fig)
    print(f"  Saved spatial snapshots: {fig_path}")


def plot_figure7(all_histories, output_dir, auto_zoom=True):
    """
    Generate Figure 7: multi-subplot comparison of CSMSM vs various opponents.

    Parameters
    ----------
    all_histories : dict
        Maps opponent name to dict with 'generation', 'csmsm_ratio', 'opponent_ratio'.
    output_dir : str
    auto_zoom : bool
        If True, auto-detect early convergence and zoom x-axis per subplot.
    """
    setup_plot_style()

    opponents = list(all_histories.keys())
    n = len(opponents)

    # Determine grid layout
    if n <= 3:
        nrows, ncols = 1, n
    elif n <= 4:
        nrows, ncols = 2, 2
    else:
        nrows, ncols = 2, 3

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    axes = axes.flatten() if n > 1 else [axes]

    for idx, opp_name in enumerate(opponents):
        ax = axes[idx]
        hist = all_histories[opp_name]
        gens = np.array(hist['generation'])
        csmsm_r = np.array(hist['csmsm_ratio']) * 100
        opp_r = np.array(hist['opponent_ratio']) * 100

        # Auto-detect extinction generation for this opponent
        if auto_zoom:
            ext_gen = None
            for i, r in enumerate(hist['csmsm_ratio']):
                if r >= 0.999:
                    ext_gen = hist['generation'][i]
                    break
            if ext_gen is not None and ext_gen <= 20:
                xlim_max = ext_gen + 5
            else:
                xlim_max = gens[-1]
        else:
            xlim_max = gens[-1]

        color = OPPONENT_COLORS.get(opp_name, '#999999')
        mark_every = max(1, len(gens) // 20)
        ax.plot(gens, csmsm_r, color='#1f1f1f', linewidth=2, label='CSMSM',
                marker='o', markersize=4, markevery=mark_every)
        ax.plot(gens, opp_r, color=color, linewidth=2, label=opp_name,
                marker='s', markersize=4, markevery=mark_every)
        ax.set_xlabel('Generation')
        ax.set_ylabel('Population Ratio (%)')
        ax.set_title(f'CSMSM vs {opp_name}')
        ax.legend(loc='best')
        ax.set_xlim(0, xlim_max)
        ax.set_ylim(-2, 102)

    # Hide unused subplots
    for idx in range(len(opponents), len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'figure7_opponent_comparison.png')
    fig.savefig(fig_path)
    plt.close(fig)
    print(f"  Saved Figure 7: {fig_path}")


def save_summary(sim_a, sim_b_results, output_dir, init_ratio_a, opponent_a):
    """
    Save summary statistics to summary.txt.

    Parameters
    ----------
    sim_a : SIPDSimulation
        Simulation from Experiment A.
    sim_b_results : dict
        Dict mapping opponent name to SIPDSimulation from Experiment B.
    output_dir : str
    init_ratio_a : float
    opponent_a : str
    """
    lines = []
    lines.append("=" * 60)
    lines.append("CSMSM Spatial IPD Simulation - Summary Report")
    lines.append("=" * 60)
    lines.append("")

    # Experiment A summary
    lines.append("--- Experiment A: CSMSM vs TFT (50% initial) ---")
    lines.append(f"  Initial CSMSM ratio: {init_ratio_a * 100:.0f}%")

    # Find TFT extinction generation (CSMSM >= 99.9%)
    csmsm_ratios = np.array(sim_a.history['csmsm_ratio'])
    extinction_gen = None
    for i, r in enumerate(csmsm_ratios):
        if r >= 0.999:
            extinction_gen = sim_a.history['generation'][i]
            break
    if extinction_gen is not None:
        lines.append(f"  TFT extinction generation: {extinction_gen}")
    else:
        lines.append(f"  TFT extinction generation: Not reached in {sim_a.max_generations} generations")

    # Final payoffs
    final_csmsm = sim_a.history['csmsm_avg_payoff'][-1]
    final_master = sim_a.history['master_avg_payoff'][-1]
    final_slave = sim_a.history['slave_avg_payoff'][-1]
    lines.append(f"  Final CSMSM avg payoff (weighted avg): {final_csmsm:.4f}")
    lines.append(f"  Final Master avg payoff: {final_master:.4f}")
    lines.append(f"  Final Slave avg payoff: {final_slave:.4f}")
    lines.append("")

    # Experiment B summary
    lines.append("--- Experiment B: CSMSM vs Various Opponents (20% initial) ---")
    for opp_name, sim_b in sim_b_results.items():
        csmsm_final = sim_b.history['csmsm_ratio'][-1]
        won = "WIN" if csmsm_final > 0.95 else "LOSE"
        lines.append(f"  CSMSM vs {opp_name}: Final CSMSM = {csmsm_final * 100:.1f}% -> {won}")
    lines.append("")

    lines.append("=" * 60)
    lines.append("End of Report")
    lines.append("=" * 60)

    summary_text = "\n".join(lines)
    path = os.path.join(output_dir, 'summary.txt')
    with open(path, 'w') as f:
        f.write(summary_text)
    print(f"\n{summary_text}")
    print(f"Saved summary: {path}")