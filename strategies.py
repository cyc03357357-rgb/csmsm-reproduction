"""
Strategy implementations for Spatial Iterated Prisoner's Dilemma.

Strategies:
  - CSMSM: Collective Strategy with Master-Slave Mechanism
  - TFT: Tit-for-Tat
  - AllC: Always Cooperate
  - AllD: Always Defect
  - TFTT: Tit-for-Two-Tats
  - Grim: Grim Trigger

Payoff matrix: T=5, R=3, P=1, S=0
"""

import numpy as np

# Strategy IDs
CSMSM = 0
TFT = 1
AllC = 2
AllD = 3
TFTT = 4
GRIM = 5

STRATEGY_NAMES = {
    CSMSM: "CSMSM",
    TFT: "TFT",
    AllC: "AllC",
    AllD: "AllD",
    TFTT: "TFTT",
    GRIM: "Grim",
}

# Role constants for CSMSM
MASTER = 0
SLAVE = 1

# Move constants
C = 0  # Cooperate
D = 1  # Defect

# CSMSM handshake sequence: [C, D, C, C, D]
HANDSHAKE = np.array([C, D, C, C, D], dtype=np.int8)
HANDSHAKE_LEN = 5


def play_ipd(strat_a, strat_b, role_a, role_b, T_val, R_val, P_val, S_val, n_iter):
    """
    Play a single IPD game between two strategies.

    Parameters
    ----------
    strat_a, strat_b : int
        Strategy IDs for player A and B.
    role_a, role_b : int
        Roles (MASTER/SLAVE) for CSMSM players; ignored for non-CSMSM.
    T_val, R_val, P_val, S_val : float
        Payoff matrix values.
    n_iter : int
        Number of iterations.

    Returns
    -------
    payoff_a, payoff_b : float
        Total payoffs for A and B.
    """
    # Payoff lookup: payoff[my_move][opp_move]
    payoff_lookup = np.array([[R_val, S_val],
                               [T_val, P_val]], dtype=np.float64)

    hist_a = np.zeros(n_iter, dtype=np.int8)
    hist_b = np.zeros(n_iter, dtype=np.int8)

    both_csmsm = (strat_a == CSMSM and strat_b == CSMSM)
    a_is_csmsm = (strat_a == CSMSM)
    b_is_csmsm = (strat_b == CSMSM)

    # Track whether opponent passed handshake (for CSMSM players)
    a_kin_confirmed = False
    b_kin_confirmed = False
    a_kin_failed = False
    b_kin_failed = False

    for t in range(n_iter):
        if t < HANDSHAKE_LEN:
            # --- Handshake phase ---
            if a_is_csmsm:
                move_a = HANDSHAKE[t]
            else:
                move_a = _non_csmsm_move(strat_a, hist_a, hist_b, t)

            if b_is_csmsm:
                move_b = HANDSHAKE[t]
            else:
                move_b = _non_csmsm_move(strat_b, hist_b, hist_a, t)

            # Check handshake matching
            if a_is_csmsm and not a_kin_failed:
                if move_b != HANDSHAKE[t]:
                    a_kin_failed = True
            if b_is_csmsm and not b_kin_failed:
                if move_a != HANDSHAKE[t]:
                    b_kin_failed = True

        elif t == HANDSHAKE_LEN:
            # --- First post-handshake move ---
            a_kin_confirmed = a_is_csmsm and not a_kin_failed
            b_kin_confirmed = b_is_csmsm and not b_kin_failed

            if both_csmsm and a_kin_confirmed and b_kin_confirmed:
                # Both CSMSM, both passed handshake -> apply master-slave logic
                if role_a == MASTER and role_b == MASTER:
                    move_a, move_b = C, C
                elif role_a == MASTER and role_b == SLAVE:
                    move_a, move_b = D, C
                elif role_a == SLAVE and role_b == MASTER:
                    move_a, move_b = C, D
                else:  # Both SLAVE
                    move_a, move_b = D, D  # reverse TFT: first move D
            else:
                if a_is_csmsm:
                    move_a = D if a_kin_failed else C  # non-kin: defect; kin with non-CSMSM: coop
                else:
                    move_a = _non_csmsm_move(strat_a, hist_a, hist_b, t)
                if b_is_csmsm:
                    move_b = D if b_kin_failed else C
                else:
                    move_b = _non_csmsm_move(strat_b, hist_b, hist_a, t)

        else:
            # --- Post-handshake phase (t > 5) ---
            if both_csmsm and a_kin_confirmed and b_kin_confirmed:
                if role_a == MASTER and role_b == MASTER:
                    move_a, move_b = C, C
                elif role_a == MASTER and role_b == SLAVE:
                    move_a, move_b = D, C
                elif role_a == SLAVE and role_b == MASTER:
                    move_a, move_b = C, D
                else:  # Both SLAVE -> reverse TFT
                    move_a = 1 - hist_b[t - 1]
                    move_b = 1 - hist_a[t - 1]
            else:
                if a_is_csmsm:
                    move_a = D if a_kin_failed else C
                else:
                    move_a = _non_csmsm_move(strat_a, hist_a, hist_b, t)
                if b_is_csmsm:
                    move_b = D if b_kin_failed else C
                else:
                    move_b = _non_csmsm_move(strat_b, hist_b, hist_a, t)

        hist_a[t] = move_a
        hist_b[t] = move_b

    payoff_a = payoff_lookup[hist_a, hist_b].sum()
    payoff_b = payoff_lookup[hist_b, hist_a].sum()
    return payoff_a, payoff_b


def _non_csmsm_move(strat, my_hist, opp_hist, t):
    """Determine the move for a non-CSMSM strategy at round t."""
    if strat == TFT:
        if t == 0:
            return C
        return opp_hist[t - 1]
    elif strat == AllC:
        return C
    elif strat == AllD:
        return D
    elif strat == TFTT:
        if t == 0:
            return C
        if t == 1:
            return C  # Not enough history for two-tat check
        if opp_hist[t - 1] == D and opp_hist[t - 2] == D:
            return D
        return C
    elif strat == GRIM:
        if t == 0:
            return C
        if D in opp_hist[:t]:
            return D
        return C
    else:
        raise ValueError(f"Unknown strategy: {strat}")


def play_all_neighbor_games(strat_grid, role_grid, neighbor_indices, T_val, R_val, P_val, S_val, n_iter):
    """
    Play IPD games for all agents against all 8 neighbors.

    Parameters
    ----------
    strat_grid : np.ndarray (H, W)
        Strategy ID for each cell.
    role_grid : np.ndarray (H, W)
        Role (MASTER/SLAVE) for each cell; only meaningful for CSMSM cells.
    neighbor_indices : np.ndarray (H, W, 8, 2)
        Pre-computed neighbor indices (row, col) for each cell's 8 Moore neighbors.
    T_val, R_val, P_val, S_val : float
    n_iter : int

    Returns
    -------
    payoff_grid : np.ndarray (H, W)
        Total payoff for each cell.
    master_payoffs : np.ndarray (H, W)
        Payoff for CSMSM masters (NaN for non-masters).
    slave_payoffs : np.ndarray (H, W)
        Payoff for CSMSM slaves (NaN for non-slaves).
    """
    H, W = strat_grid.shape
    payoff_grid = np.zeros((H, W), dtype=np.float64)
    master_payoffs = np.full((H, W), np.nan, dtype=np.float64)
    slave_payoffs = np.full((H, W), np.nan, dtype=np.float64)

    # Iterate over all cells
    for i in range(H):
        for j in range(W):
            strat_a = strat_grid[i, j]
            role_a = role_grid[i, j]
            total_payoff = 0.0

            for k in range(8):
                ni, nj = neighbor_indices[i, j, k]
                strat_b = strat_grid[ni, nj]
                role_b = role_grid[ni, nj]

                pa, pb = play_ipd(strat_a, strat_b, role_a, role_b,
                                  T_val, R_val, P_val, S_val, n_iter)
                total_payoff += pa

            payoff_grid[i, j] = total_payoff

            if strat_a == CSMSM:
                if role_a == MASTER:
                    master_payoffs[i, j] = total_payoff
                else:
                    slave_payoffs[i, j] = total_payoff

    return payoff_grid, master_payoffs, slave_payoffs


def compute_neighbor_indices(H, W):
    """
    Pre-compute Moore neighborhood indices with torus (periodic) boundary.

    Returns
    -------
    np.ndarray of shape (H, W, 8, 2)
    """
    indices = np.zeros((H, W, 8, 2), dtype=np.int32)
    # Moore neighborhood offsets: 8 directions
    offsets = [(-1, -1), (-1, 0), (-1, 1),
                (0, -1),           (0, 1),
                (1, -1),  (1, 0),  (1, 1)]

    for i in range(H):
        for j in range(W):
            for k, (di, dj) in enumerate(offsets):
                ni = (i + di) % H
                nj = (j + dj) % W
                indices[i, j, k, 0] = ni
                indices[i, j, k, 1] = nj

    return indices