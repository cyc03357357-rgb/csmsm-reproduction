# CSMSM Spatial IPD Simulation

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An implementation of the **Cooperative Strategy with Master-Slave Mechanism (CSMSM)** for spatial iterated prisoner's dilemma simulations. This project reproduces the experimental results from the paper describing the CSMSM strategy.

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
  - [Quick Start](#quick-start)
  - [Command Line Arguments](#command-line-arguments)
  - [Experiments](#experiments)
- [Output Files](#output-files)
- [Code Structure](#code-structure)
- [Simulation Parameters](#simulation-parameters)
- [Contributing](#contributing)
- [License](#license)

## Project Overview

This project implements a spatial iterated prisoner's dilemma (IPD) simulation where agents are arranged on a 2D grid and play repeated games with their 8 Moore neighbors. The core strategy under investigation is **CSMSM** (Cooperative Strategy with Master-Slave Mechanism), which introduces a role-based cooperation mechanism:

- **Master**: Initiates cooperation, plays Tit-for-Tat (TFT)
- **Slave**: Responds to Master's cooperation, plays reverse TFT

The simulation explores how CSMSM competes against other strategies like TFT, AllC, AllD, Grim, and TFTT across generations.

## Features

- 🎮 **Two Experiment Modes**: 
  - Experiment A: CSMSM vs TFT competition
  - Experiment B: CSMSM vs multiple opponent strategies
- ⚡ **Vectorized Simulation**: Fast numpy-based implementation for large-scale simulations
- 📊 **Comprehensive Visualization**: 
  - Spatial snapshots of strategy distribution
  - Population ratio and average payoff curves
  - Opponent comparison charts
- 💾 **Data Export**: CSV files for full simulation history
- 🎯 **Progress Tracking**: Real-time progress bar with tqdm
- 🔧 **Configurable Parameters**: Grid size, payoff matrix, slave probability, and more

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Install Dependencies

```bash
pip install numpy matplotlib seaborn tqdm
```

Or install from requirements:

```bash
pip install -r requirements.txt
```

### Clone the Repository

```bash
git clone https://github.com/cyc03357357-rgb/csmsm-reproduction.git
cd csmsm-reproduction
```

## Usage

### Quick Start

Run Experiment A with default parameters:

```bash
python csmsm_simulation.py --experiment A
```

Run Experiment B comparing CSMSM against all opponent strategies:

```bash
python csmsm_simulation.py --experiment B
```

Run both experiments sequentially:

```bash
python csmsm_simulation.py --experiment ALL
```

### Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--experiment` | str | A | Experiment type: A, B, or ALL |
| `--grid_size` | int | 200 | Grid size (N x N) |
| `--n_iterations` | int | 1 | Number of iterations per experiment |
| `--max_generations` | int | 200 | Maximum generations per iteration |
| `--slave_prob` | float | 0.3 | Probability of a CSMSM agent being a Slave |
| `--init_ratio_a` | float | 0.5 | Initial ratio of CSMSM in Experiment A |
| `--init_ratio_b` | float | 0.5 | Initial ratio of CSMSM in Experiment B |
| `--seed` | int | 42 | Random seed for reproducibility |
| `--snapshot_size` | int | 0 | Size of spatial snapshots (0 = no snapshots) |
| `--T` | float | 5.0 | Temptation payoff |
| `--R` | float | 3.0 | Reward payoff |
| `--P` | float | 1.0 | Punishment payoff |
| `--S` | float | 0.0 | Sucker payoff |
| `--output_dir` | str | output | Output directory path |
| `--no_plots` | flag | - | Disable plot generation |

### Example Commands

```bash
# Small grid for quick testing
python csmsm_simulation.py --experiment A --grid_size 50 --max_generations 50 --no_plots

# Custom payoff matrix
python csmsm_simulation.py --experiment A --T 6.0 --R 4.0 --P 2.0 --S 0.0

# Run with spatial snapshots
python csmsm_simulation.py --experiment A --snapshot_size 200

# Reproduce paper results
python csmsm_simulation.py --experiment ALL --grid_size 200 --max_generations 200 --slave_prob 0.3
```

## Output Files

All outputs are saved to the `output/` directory by default:

### CSV Files

| File | Description |
|------|-------------|
| `generation_vs_population.csv` | Population ratios per generation |
| `generation_vs_payoff.csv` | Average payoffs per generation |
| `expA_full_history.csv` | Full history for Experiment A |
| `expB_*_full_history.csv` | Full history for each Experiment B run |
| `summary.txt` | Comprehensive experiment summary |

### Plot Files

| File | Description |
|------|-------------|
| `figure4_spatial_snapshots.png` | Spatial snapshots of Experiment A |
| `figure5_population_payoff.png` | Population ratio and payoff curves |
| `figure7_opponent_comparison.png` | CSMSM vs all opponent strategies |
| `figure8_spatial_snapshots.png` | Spatial snapshots of Experiment B |

## Code Structure

```
csmsm-reproduction/
├── csmsm_simulation.py    # Main entry point, CLI, experiment orchestration
├── strategies.py          # Strategy definitions and IPD game logic
├── fast_simulation.py     # Vectorized simulation engine
├── visualization.py       # Plot generation and data export
├── requirements.txt       # Python dependencies
├── output/                # Generated output files
│   ├── *.csv              # Simulation data
│   └── *.png              # Visualization plots
└── README.md              # This file
```

### File Details

#### csmsm_simulation.py

The main entry point that:
- Parses command line arguments
- Orchestrates experiment execution
- Handles output directory creation
- Prints experiment summaries

#### strategies.py

Contains strategy definitions:
- **CSMSM**: Cooperative Strategy with Master-Slave Mechanism
- **TFT**: Tit-for-Tat
- **TFTT**: Tit-for-Two-Tats
- **Grim**: Grim Trigger
- **AllC**: Always Cooperate
- **AllD**: Always Defect

Also implements the IPD game logic and neighbor index computation.

#### fast_simulation.py

The simulation engine that:
- Manages the spatial grid of agents
- Handles strategy updates via synchronous replication
- Tracks statistics (population ratios, average payoffs)
- Precomputes payoff tables for efficiency

#### visualization.py

Generates all visualizations:
- Spatial snapshot plots
- Population ratio time series
- Average payoff curves
- CSV data export

## Simulation Parameters

### Payoff Matrix

The prisoner's dilemma payoff matrix follows the standard format:

|          | Cooperate | Defect |
|----------|-----------|--------|
| **Cooperate** | R, R | S, T |
| **Defect** | T, S | P, P |

Default values: T=5, R=3, P=1, S=0

### Grid and Time

- **Grid Size**: Typically 200x200 (as in the original paper)
- **Generations**: Typically 200 generations per run
- **Moore Neighborhood**: Each agent interacts with 8 neighbors
- **Synchronous Update**: All agents update simultaneously

### Strategy Parameters

- **Slave Probability**: 0.3 (30% of CSMSM agents are Slaves)
- **Initial Ratio**: 50% CSMSM, 50% opponent strategy
- **Handshake Length**: 5 moves for role detection

## Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a new branch for your feature: `git checkout -b feature-name`
3. Make your changes
4. Run tests to verify correctness
5. Commit your changes: `git commit -m "feat: add feature-name"`
6. Push to your fork: `git push origin feature-name`
7. Create a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## References

If you use this code in your research, please cite the original paper:

> [Insert original paper citation here]

---

**Project maintained by:** [cyc03357357-rgb](https://github.com/cyc03357357-rgb)