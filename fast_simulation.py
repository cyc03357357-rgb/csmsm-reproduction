"""
Optimized simulation engine using pre-computed payoff tables and vectorized operations.

Key optimizations:
1. Pre-compute payoff table for all possible strategy-role pairs
2. Vectorized payoff accumulation using numpy indexing
3. Vectorized synchronous update
"""

import numpy as np
from strategies import (
    CSMSM, TFT, AllC, AllD, TFTT, GRIM,
    MASTER, SLAVE, STRATEGY_NAMES, C, D,
    play_ipd,
)


def precompute_payoff_table(T_val, R_val, P_val, S_val, n_iter):
    """
    Pre-compute payoff table for all strategy-role combinations.

    The table is indexed as: payoff[strat_a][role_a][strat_b][role_b]
    For non-CSMSM strategies, role is ignored (always MASTER=0).

    Returns
    -------
    payoff_table : np.ndarray of shape (6, 2, 6, 2)
        payoff_table[sa][ra][sb][rb] = (payoff_a, payoff_b)
    """
    n_strats = 6
    n_roles = 2
    payoff_table = np.zeros((n_strats, n_roles, n_strats, n_roles, 2), dtype=np.float64)

    for sa in range(n_strats):
        for ra in range(n_roles):
            for sb in range(n_strats):
                for rb in range(n_roles):
                    pa, pb = play_ipd(sa, sb, ra, rb, T_val, R_val, P_val, S_val, n_iter)
                    payoff_table[sa, ra, sb, rb, 0] = pa
                    payoff_table[sa, ra, sb, rb, 1] = pb

    return payoff_table


class FastSIPDSimulation:
    """Optimized Spatial IPD Simulation using pre-computed payoff tables."""

    def __init__(self, grid_size=200, seed=42, T_val=5, R_val=3, P_val=1, S_val=0,
                 n_iterations=50, slave_prob=0.7, max_generations=200):
        self.grid_size = grid_size
        self.seed = seed
        self.T_val = T_val
        self.R_val = R_val
        self.P_val = P_val
        self.S_val = S_val
        self.n_iterations = n_iterations
        self.slave_prob = slave_prob
        self.max_generations = max_generations

        self.rng = np.random.RandomState(seed)

        # Pre-compute payoff table
        print("  Pre-computing payoff table...")
        self.payoff_table = precompute_payoff_table(T_val, R_val, P_val, S_val, n_iterations)
        print("  Done.")

        # Pre-compute Moore neighbor offsets
        self._offsets = np.array([
            [-1, -1], [-1, 0], [-1, 1],
            [0, -1],           [0, 1],
            [1, -1],  [1, 0],  [1, 1],
        ], dtype=np.int32)

        # Grid state
        self.strat_grid = None
        self.role_grid = None
        self.payoff_grid = None
        self.current_generation = 0

        # History tracking
        self.history = {
            'generation': [],
            'csmsm_ratio': [],
            'master_ratio': [],
            'slave_ratio': [],
            'master_avg_payoff': [],
            'slave_avg_payoff': [],
            'csmsm_avg_payoff': [],
            'opponent_avg_payoff': [],
        }
        self.opponent_ratios = {}

    def initialize_grid(self, init_ratio, opponent_strat):
        """Initialize grid with random CSMSM placement."""
        H = W = self.grid_size
        self.strat_grid = np.full((H, W), opponent_strat, dtype=np.int8)
        n_csmsm = int(H * W * init_ratio)
        all_indices = np.arange(H * W)
        csmsm_indices = self.rng.choice(all_indices, size=n_csmsm, replace=False)
        self.strat_grid.flat[csmsm_indices] = CSMSM

        self.role_grid = np.full((H, W), MASTER, dtype=np.int8)
        self._assign_roles()

        self.current_generation = 0
        self.history = {
            'generation': [], 'csmsm_ratio': [], 'master_ratio': [],
            'slave_ratio': [], 'master_avg_payoff': [], 'slave_avg_payoff': [],
            'csmsm_avg_payoff': [], 'opponent_avg_payoff': [],
        }
        self.opponent_ratios = {opponent_strat: []}

    def _assign_roles(self):
        """Assign Master/Slave roles to CSMSM agents."""
        csmsm_mask = self.strat_grid == CSMSM
        self.role_grid[csmsm_mask] = MASTER
        n_csmsm = csmsm_mask.sum()
        if n_csmsm > 0:
            slave_mask = self.rng.random(n_csmsm) < self.slave_prob
            rows, cols = np.where(csmsm_mask)
            self.role_grid[rows[slave_mask], cols[slave_mask]] = SLAVE

    def run_generation(self):
        """Execute one generation: play games, compute payoffs, update."""
        H = W = self.grid_size

        # Assign roles
        self._assign_roles()

        # Compute payoffs using vectorized lookup
        self.payoff_grid = self._compute_payoffs_vectorized()

        # Record statistics
        self._record_statistics()

        # Synchronous update
        self._synchronous_update_vectorized()

        self.current_generation += 1

    def _compute_payoffs_vectorized(self):
        """Compute payoffs for all agents using pre-computed payoff table."""
        H = W = self.grid_size
        payoff_grid = np.zeros((H, W), dtype=np.float64)

        sg = self.strat_grid
        rg = self.role_grid
        pt = self.payoff_table

        # For each of the 8 neighbor offsets, accumulate payoffs
        for di, dj in self._offsets:
            # Shift the grid to get neighbor strategies and roles
            ni = (np.arange(H).reshape(-1, 1) + di) % H
            nj = (np.arange(W).reshape(1, -1) + dj) % W

            # Neighbor strategies and roles
            ns = sg[ni, nj]
            nr = rg[ni, nj]

            # Look up payoffs: payoff[my_strat, my_role, neighbor_strat, neighbor_role, 0]
            payoff_grid += pt[sg, rg, ns, nr, 0]

        return payoff_grid

    def _record_statistics(self):
        """Record population ratios and average payoffs."""
        total = self.grid_size * self.grid_size
        csmsm_mask = self.strat_grid == CSMSM
        csmsm_count = csmsm_mask.sum()

        self.history['generation'].append(self.current_generation)
        self.history['csmsm_ratio'].append(csmsm_count / total)

        master_mask = csmsm_mask & (self.role_grid == MASTER)
        slave_mask = csmsm_mask & (self.role_grid == SLAVE)
        master_count = master_mask.sum()
        slave_count = slave_mask.sum()

        self.history['master_ratio'].append(master_count / total)
        self.history['slave_ratio'].append(slave_count / total)

        self.history['master_avg_payoff'].append(
            self.payoff_grid[master_mask].mean() if master_count > 0 else float('nan'))
        self.history['slave_avg_payoff'].append(
            self.payoff_grid[slave_mask].mean() if slave_count > 0 else float('nan'))

        self.history['csmsm_avg_payoff'].append(
            self.payoff_grid[csmsm_mask].mean() if csmsm_count > 0 else float('nan'))

        for opp_id in self.opponent_ratios:
            opp_mask = self.strat_grid == opp_id
            opp_count = opp_mask.sum()
            self.history['opponent_avg_payoff'].append(
                self.payoff_grid[opp_mask].mean() if opp_count > 0 else float('nan'))
            self.opponent_ratios[opp_id].append(opp_count / total)

    def _synchronous_update_vectorized(self):
        """
        Vectorized synchronous update: each cell adopts the strategy of the
        neighbor (including self) with the highest payoff.
        If tied, keep original strategy.
        """
        H = W = self.grid_size
        pg = self.payoff_grid
        sg = self.strat_grid

        # Collect payoffs of self + 8 neighbors: shape (H, W, 9)
        all_payoffs = np.zeros((H, W, 9), dtype=np.float64)
        all_strats = np.zeros((H, W, 9), dtype=np.int8)

        # Self
        all_payoffs[:, :, 0] = pg
        all_strats[:, :, 0] = sg

        # 8 neighbors
        for k, (di, dj) in enumerate(self._offsets):
            ni = (np.arange(H).reshape(-1, 1) + di) % H
            nj = (np.arange(W).reshape(1, -1) + dj) % W
            all_payoffs[:, :, k + 1] = pg[ni, nj]
            all_strats[:, :, k + 1] = sg[ni, nj]

        # Find max payoff for each cell
        max_payoff = all_payoffs.max(axis=2)  # (H, W)

        # Count how many neighbors achieve the max
        is_max = (all_payoffs == max_payoff[:, :, np.newaxis])
        n_max = is_max.sum(axis=2)  # (H, W)

        # For cells with unique max, adopt that strategy
        unique_max = (n_max == 1)
        if unique_max.any():
            # Find the index of the max
            max_idx = all_payoffs.argmax(axis=2)  # (H, W)
            # Use advanced indexing to get the strategy
            i_idx, j_idx = np.where(unique_max)
            best_strats = all_strats[i_idx, j_idx, max_idx[i_idx, j_idx]]
            sg[i_idx, j_idx] = best_strats

        # For tied max, keep original (already in sg)

    def get_stats(self):
        """Return current statistics."""
        csmsm_mask = self.strat_grid == CSMSM
        csmsm_count = csmsm_mask.sum()
        total = self.grid_size * self.grid_size
        master_count = (csmsm_mask & (self.role_grid == MASTER)).sum()
        slave_count = (csmsm_mask & (self.role_grid == SLAVE)).sum()
        return {
            'generation': self.current_generation,
            'csmsm_ratio': csmsm_count / total,
            'master_count': master_count,
            'slave_count': slave_count,
            'total': total,
        }

    def get_snapshot(self, size=None):
        """Return snapshot. If size is None, return full grid."""
        if size is None:
            return self.strat_grid.copy()
        return self.strat_grid[:size, :size].copy()