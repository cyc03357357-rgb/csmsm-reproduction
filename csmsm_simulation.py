#!/usr/bin/env python3
"""
CSMSM Spatial Iterated Prisoner's Dilemma Simulation
=====================================================
Replication of the paper:
"Collective Strategies With a Master-Slave Mechanism Dominate in
 Spatial-Iterated Prisoner's Dilemma"

Usage:
  python csmsm_simulation.py --experiment A
  python csmsm_simulation.py --experiment B
  python csmsm_simulation.py --experiment ALL
  python csmsm_simulation.py --experiment A --grid_size 100 --max_generations 50

All parameters are configurable via command-line arguments.
"""

import argparse
import os
import sys
import time
import numpy as np
from tqdm import tqdm

# Add project directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from strategies import (
    CSMSM, TFT, AllC, AllD, TFTT, GRIM,
    MASTER, SLAVE, STRATEGY_NAMES,
)
from fast_simulation import FastSIPDSimulation
from visualization import (
    plot_figure5, plot_spatial_snapshots, plot_figure7, save_summary,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description='CSMSM Spatial IPD Simulation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python csmsm_simulation.py --experiment A
  python csmsm_simulation.py --experiment B
  python csmsm_simulation.py --experiment ALL
  python csmsm_simulation.py --experiment A --grid_size 100 --max_generations 50
  python csmsm_simulation.py --experiment A --slave_prob 0.5 --seed 123
        """,
    )

    # Experiment selection
    parser.add_argument('--experiment', type=str, default='A',
                        choices=['A', 'B', 'ALL'],
                        help='Experiment to run: A (CSMSM vs TFT 50%%), '
                             'B (CSMSM vs various 20%%), ALL (both)')

    # Payoff matrix
    parser.add_argument('--T', type=float, default=5.0, help='Temptation payoff (default: 5)')
    parser.add_argument('--R', type=float, default=3.0, help='Reward payoff (default: 3)')
    parser.add_argument('--P', type=float, default=1.0, help='Punishment payoff (default: 1)')
    parser.add_argument('--S', type=float, default=0.0, help='Sucker payoff (default: 0)')

    # Simulation parameters
    parser.add_argument('--grid_size', type=int, default=200,
                        help='Grid size (default: 200)')
    parser.add_argument('--n_iterations', type=int, default=50,
                        help='IPD iterations per game (default: 50)')
    parser.add_argument('--slave_prob', type=float, default=0.7,
                        help='Probability of Master becoming Slave (default: 0.7)')
    parser.add_argument('--max_generations', type=int, default=200,
                        help='Maximum generations (default: 200)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')

    # Experiment-specific
    parser.add_argument('--init_ratio_a', type=float, default=0.5,
                        help='Initial CSMSM ratio for Experiment A (default: 0.5)')
    parser.add_argument('--init_ratio_b', type=float, default=0.2,
                        help='Initial CSMSM ratio for Experiment B (default: 0.2)')

    # Output
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory (default: ./output)')
    parser.add_argument('--no_plots', action='store_true',
                        help='Skip plot generation (CSV only)')

    # Performance
    parser.add_argument('--snapshot_size', type=int, default=0,
                        help='Snapshot region size (0 = full grid, default: 0)')

    return parser.parse_args()


def run_experiment_a(args, output_dir):
    """Experiment A: 50% CSMSM vs 50% TFT (Figure 4 & 5)."""
    print("\n" + "=" * 60)
    print("EXPERIMENT A: CSMSM (50%) vs TFT (50%)")
    print("=" * 60)

    sim = FastSIPDSimulation(
        grid_size=args.grid_size,
        seed=args.seed,
        T_val=args.T,
        R_val=args.R,
        P_val=args.P,
        S_val=args.S,
        n_iterations=args.n_iterations,
        slave_prob=args.slave_prob,
        max_generations=args.max_generations,
    )

    sim.initialize_grid(init_ratio=args.init_ratio_a, opponent_strat=TFT)
    print(f"Grid: {args.grid_size}x{args.grid_size}, "
          f"CSMSM: {args.init_ratio_a*100:.0f}%, "
          f"TFT: {(1-args.init_ratio_a)*100:.0f}%")
    print(f"Slave prob: {args.slave_prob}, Iterations: {args.n_iterations}, "
          f"Max generations: {args.max_generations}")

    # Snapshots: generations 1-8 (8 frames)
    snapshot_gens = [1, 2, 3, 4, 5, 6, 7, 8]
    snapshots = {}
    snap_size = None if args.snapshot_size == 0 else args.snapshot_size

    start_time = time.time()
    anomaly_detected = False

    pbar = tqdm(range(1, args.max_generations + 1), desc="Experiment A",
                unit="gen", ncols=90)
    for gen in pbar:
        sim.run_generation()

        # Check for anomalies
        csmsm_ratio = sim.history['csmsm_ratio'][-1]
        if csmsm_ratio <= 0 or np.isnan(csmsm_ratio):
            print(f"\n[ERROR] Anomaly detected at generation {gen}: "
                  f"CSMSM ratio = {csmsm_ratio:.6f}. Aborting.")
            anomaly_detected = True
            break

        # Logging every 10 generations
        if gen % 10 == 0:
            stats = sim.get_stats()
            master_avg = sim.history['master_avg_payoff'][-1]
            slave_avg = sim.history['slave_avg_payoff'][-1]
            opp_ratio = 1.0 - stats['csmsm_ratio']
            tqdm.write(
                f"Gen {gen:4d} | CSMSM: {stats['csmsm_ratio']*100:5.1f}% | "
                f"TFT: {opp_ratio*100:5.1f}% | "
                f"Master Avg: {master_avg:.3f} | Slave Avg: {slave_avg:.3f}"
            )

        # Capture snapshots
        if gen in snapshot_gens:
            snapshots[gen] = sim.get_snapshot(size=snap_size)

        # Update progress bar
        pbar.set_postfix({
            'CSMSM': f"{csmsm_ratio*100:.1f}%",
            'TFT': f"{(1-csmsm_ratio)*100:.1f}%",
        })

    elapsed = time.time() - start_time
    print(f"\nExperiment A completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")

    if anomaly_detected:
        return sim, None

    # --- Generate outputs ---
    if not args.no_plots:
        print("\nGenerating Figure 5 (population & payoff curves)...")
        plot_figure5(sim.history, sim.opponent_ratios, 'TFT', output_dir)

        print("\nGenerating Figure 4 (spatial snapshots)...")
        snap_list = [snapshots[g] for g in snapshot_gens if g in snapshots]
        plot_spatial_snapshots(snap_list, snapshot_gens[:len(snap_list)],
                               output_dir, prefix='figure4',
                               opponent_name='TFT')

    # Save raw data
    _save_full_history(sim, 'TFT', output_dir, 'expA')

    return sim, None


def run_experiment_b(args, output_dir):
    """Experiment B: 20% CSMSM vs 80% opponents (Figure 7 & 8)."""
    print("\n" + "=" * 60)
    print("EXPERIMENT B: CSMSM (20%) vs Various Opponents (80%)")
    print("=" * 60)

    opponents = {
        'AllC': AllC,
        'AllD': AllD,
        'TFT': TFT,
        'TFTT': TFTT,
        'Grim': GRIM,
    }

    all_histories = {}
    sim_results = {}

    for opp_name, opp_id in opponents.items():
        print(f"\n--- CSMSM vs {opp_name} ---")

        sim = FastSIPDSimulation(
            grid_size=args.grid_size,
            seed=args.seed,
            T_val=args.T,
            R_val=args.R,
            P_val=args.P,
            S_val=args.S,
            n_iterations=args.n_iterations,
            slave_prob=args.slave_prob,
            max_generations=args.max_generations,
        )

        sim.initialize_grid(init_ratio=args.init_ratio_b, opponent_strat=opp_id)

        anomaly_detected = False
        pbar = tqdm(range(1, args.max_generations + 1), desc=f"  vs {opp_name}",
                    unit="gen", ncols=80)
        for gen in pbar:
            sim.run_generation()

            csmsm_ratio = sim.history['csmsm_ratio'][-1]
            if csmsm_ratio <= 0 or np.isnan(csmsm_ratio):
                print(f"\n[ERROR] Anomaly at generation {gen}: CSMSM={csmsm_ratio:.6f}")
                anomaly_detected = True
                break

            if gen % 10 == 0:
                opp_ratio = 1.0 - csmsm_ratio
                tqdm.write(
                    f"  Gen {gen:4d} | CSMSM: {csmsm_ratio*100:5.1f}% | "
                    f"{opp_name}: {opp_ratio*100:5.1f}%"
                )

            pbar.set_postfix({'CSMSM': f"{csmsm_ratio*100:.1f}%"})

        if not anomaly_detected:
            # Store history for Figure 7
            opp_ratios_list = None
            for oid, ratios in sim.opponent_ratios.items():
                opp_ratios_list = ratios
                break

            all_histories[opp_name] = {
                'generation': sim.history['generation'],
                'csmsm_ratio': sim.history['csmsm_ratio'],
                'opponent_ratio': opp_ratios_list if opp_ratios_list else [],
            }
            sim_results[opp_name] = sim

            # Save individual history
            _save_full_history(sim, opp_name, output_dir, f'expB_{opp_name}')

    # --- Generate Figure 7 ---
    if not args.no_plots and all_histories:
        print("\nGenerating Figure 7 (multi-opponent comparison)...")
        plot_figure7(all_histories, output_dir)

    # --- Generate Figure 8 (spatial snapshots for TFT) ---
    if 'TFT' in sim_results and not args.no_plots:
        print("\nGenerating Figure 8 (spatial snapshots for TFT)...")
        tft_sim = sim_results['TFT']
        # Re-run with snapshot capture
        snap_sim = FastSIPDSimulation(
            grid_size=args.grid_size, seed=args.seed,
            T_val=args.T, R_val=args.R, P_val=args.P, S_val=args.S,
            n_iterations=args.n_iterations, slave_prob=args.slave_prob,
            max_generations=args.max_generations,
        )
        snap_sim.initialize_grid(init_ratio=args.init_ratio_b, opponent_strat=TFT)

        snapshot_gens = [1, 2, 5, 10, 15, 30, 50, 100]
        snap_size = None if args.snapshot_size == 0 else args.snapshot_size
        snapshots = {}

        for gen in range(1, args.max_generations + 1):
            snap_sim.run_generation()
            if gen in snapshot_gens:
                snapshots[gen] = snap_sim.get_snapshot(size=snap_size)

        snap_list = [snapshots[g] for g in snapshot_gens if g in snapshots]
        plot_spatial_snapshots(snap_list, snapshot_gens[:len(snap_list)],
                               output_dir, prefix='figure8',
                               opponent_name='TFT')

    return None, sim_results


def _save_full_history(sim, opponent_name, output_dir, prefix):
    """Save full simulation history to CSV."""
    import csv
    path = os.path.join(output_dir, f'{prefix}_full_history.csv')
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['Generation', 'CSMSM_Ratio', 'Master_Ratio', 'Slave_Ratio',
                  'CSMSM_AvgPayoff', 'Master_AvgPayoff', 'Slave_AvgPayoff',
                  f'{opponent_name}_AvgPayoff', f'{opponent_name}_Ratio']
        writer.writerow(header)

        opp_ratios = None
        for ratios in sim.opponent_ratios.values():
            opp_ratios = ratios
            break

        for i in range(len(sim.history['generation'])):
            opp_val = opp_ratios[i] if opp_ratios and i < len(opp_ratios) else 0
            writer.writerow([
                sim.history['generation'][i],
                sim.history['csmsm_ratio'][i],
                sim.history['master_ratio'][i],
                sim.history['slave_ratio'][i],
                sim.history['csmsm_avg_payoff'][i],
                sim.history['master_avg_payoff'][i],
                sim.history['slave_avg_payoff'][i],
                sim.history['opponent_avg_payoff'][i],
                opp_val,
            ])
    print(f"  Saved full history: {path}")


def main():
    args = parse_args()

    # Setup output directory
    if args.output_dir is None:
        args.output_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'output'
        )
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("CSMSM Spatial IPD Simulation")
    print("=" * 60)
    print(f"Payoff: T={args.T}, R={args.R}, P={args.P}, S={args.S}")
    print(f"Grid: {args.grid_size}x{args.grid_size}, "
          f"Iterations: {args.n_iterations}, "
          f"Slave prob: {args.slave_prob}")
    print(f"Seed: {args.seed}, Max generations: {args.max_generations}")
    print(f"Output: {args.output_dir}")

    sim_a = None
    sim_b_results = None

    if args.experiment in ('A', 'ALL'):
        sim_a, _ = run_experiment_a(args, args.output_dir)

    if args.experiment in ('B', 'ALL'):
        _, sim_b_results = run_experiment_b(args, args.output_dir)

    # --- Summary ---
    if args.experiment in ('A', 'ALL') and sim_a is not None:
        print("\n" + "=" * 60)
        print("FINAL SUMMARY")
        print("=" * 60)

        if sim_b_results is None:
            # Only Experiment A was run
            print("\n--- Experiment A: CSMSM vs TFT ---")
            csmsm_ratios = np.array(sim_a.history['csmsm_ratio'])
            extinction_gen = None
            for i, r in enumerate(csmsm_ratios):
                if r >= 0.999:
                    extinction_gen = sim_a.history['generation'][i]
                    break
            if extinction_gen is not None:
                print(f"  TFT extinction generation: {extinction_gen}")
            else:
                print(f"  TFT not extinct within {args.max_generations} generations")
                print(f"  Final CSMSM ratio: {csmsm_ratios[-1]*100:.2f}%")

            final_csmsm = sim_a.history['csmsm_avg_payoff'][-1]
            final_master = sim_a.history['master_avg_payoff'][-1]
            final_slave = sim_a.history['slave_avg_payoff'][-1]
            print(f"  Final CSMSM avg payoff (per gen, weighted avg): {final_csmsm:.4f}")
            print(f"  Final Master avg payoff (per gen): {final_master:.4f}")
            print(f"  Final Slave avg payoff (per gen): {final_slave:.4f}")

        if sim_b_results is not None:
            print("\n--- Experiment B: CSMSM vs Various Opponents ---")
            for opp_name, sim_b in sim_b_results.items():
                csmsm_final = sim_b.history['csmsm_ratio'][-1]
                won = "WIN" if csmsm_final > 0.95 else "LOSE"
                print(f"  CSMSM vs {opp_name}: Final={csmsm_final*100:.1f}% -> {won}")

    if args.experiment in ('ALL',) and sim_a is not None and sim_b_results is not None:
        save_summary(sim_a, sim_b_results, args.output_dir,
                     args.init_ratio_a, 'TFT')

    print(f"\nAll outputs saved to: {args.output_dir}")
    print("Done.")


if __name__ == '__main__':
    main()