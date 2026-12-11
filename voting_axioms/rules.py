"""
Voting rules, copied from voting_experiments.ipynb, plus a few helpers for the axiom checks.

R is a ranks matrix: R[v, c] = rank voter v gives candidate c (1 = best).
Every rule returns an array of 0-based winners (several if tied, empty if no winner).
"""
import numpy as np


def plurality(R):
    """Most first-place votes."""
    counts = np.sum(R == 1, axis=0)
    return np.flatnonzero(counts == counts.max())


def borda(R):
    """Rank r earns m - r points (1st = m-1, ..., last = 0). Highest total wins."""
    m = R.shape[1]
    scores = (m - R).sum(axis=0)
    return np.flatnonzero(scores == scores.max())


def instant_runoff(R):
    """
    Repeatedly eliminate the remaining candidate with the fewest first-choice votes until
    someone has a strict majority. Ties for elimination remove the lowest index.
    """
    n, m = R.shape
    eliminated = np.zeros(m, dtype=bool)
    while True:
        active = np.flatnonzero(~eliminated)
        top = active[np.argmin(R[:, active], axis=1)]          # each voter's top remaining choice
        counts = np.bincount(top, minlength=m)
        if counts.max() * 2 > n:
            return np.array([counts.argmax()])
        eliminated[np.where(eliminated, np.inf, counts).argmin()] = True


def pairwise_matrix(R):
    """P[a, b] = number of voters who rank candidate a above candidate b."""
    return (R[:, :, None] < R[:, None, :]).sum(axis=0)


def condorcet(R):
    """Candidate who beats every other candidate head-to-head (empty if none exists)."""
    m = R.shape[1]
    P = pairwise_matrix(R)
    return np.flatnonzero((P > P.T).sum(axis=1) == m - 1)


RULES = {"plurality": plurality, "borda": borda, "irv": instant_runoff, "condorcet": condorcet}
RULES_NO_CONDORCET = {k: RULES[k] for k in ["plurality", "borda", "irv"]}   # condorcet has no winner on cycles


# ---- helpers ----

def single_winner(winners):
    """Lowest-index winner (same tie-break as IRV), or None if there's no winner."""
    winners = np.asarray(winners).ravel()
    return int(winners.min()) if len(winners) else None


def irv_has_tie(R):
    """True if some IRV round had a tie for last place, i.e. the lowest-index tie-break decided it.
    (IRV results on these depend on how the candidates are numbered.)"""
    n, m = R.shape
    eliminated = np.zeros(m, dtype=bool)
    while True:
        active = np.flatnonzero(~eliminated)
        top = active[np.argmin(R[:, active], axis=1)]
        counts = np.bincount(top, minlength=m)
        if counts.max() * 2 > n:
            return False
        c = counts[active]
        if (c == c.min()).sum() > 1:
            return True
        eliminated[active[c.argmin()]] = True


def smith_set(R):
    """Smallest set of candidates who each beat everyone outside it (just the Condorcet winner if there is one)."""
    P = pairwise_matrix(R)
    reach = P >= P.T                       # a beats or ties b
    for k in range(len(P)):                # transitive closure
        reach = reach | (reach[:, [k]] & reach[[k], :])
    return np.flatnonzero(reach.all(axis=1))


def pareto_dominated(R):
    """Candidates y where some x is ranked above y by every single voter (unanimity says y can't win)."""
    D = (R[:, :, None] < R[:, None, :]).all(axis=0)     # D[x, y] = everyone prefers x to y
    return np.flatnonzero(D.any(axis=0))
