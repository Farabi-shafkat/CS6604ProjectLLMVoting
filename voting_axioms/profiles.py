"""
Generating and editing profiles for the axiom checks. All functions take/return ranks matrices
and return copies (nothing is edited in place).
"""
import itertools

import numpy as np

from .rules import RULES, condorcet, instant_runoff, irv_has_tie, single_winner


def mallows_profile(num_voters, num_candidates, phi, rng=None, center=None):
    """
    Mallows model: rankings cluster around a central ranking.
    phi in [0, 1]: 0 = everyone submits the center ranking, 1 = impartial culture.
    center: central ranking as candidates listed best -> worst (default 0, 1, ..., m-1).
    Same as in voting_experiments.ipynb (don't change it, same seed should give the same profiles).
    """
    rng = rng or np.random.default_rng()
    m = num_candidates
    center = np.arange(m) if center is None else np.asarray(center)
    if sorted(center.tolist()) != list(range(m)):
        raise ValueError(f"center must be an ordering of all {m} candidates, e.g. {list(range(m))}")
    R = np.empty((num_voters, m), dtype=int)
    for v in range(num_voters):
        order = []
        for i in range(m):
            w = phi ** (i - np.arange(i + 1))          # inserting at position j costs (i - j) inversions
            j = rng.choice(i + 1, p=w / w.sum())
            order.insert(j, center[i])
        R[v] = np.argsort(order) + 1                  # best->worst order -> ranks
    return R


def sample_profiles(num, n, m, rng=0, phi=1.0, keep=None, max_tries=100000):
    """Draw Mallows profiles (random center) and keep the ones where keep(R) is True."""
    rng = np.random.default_rng(rng)
    out = []
    for _ in range(max_tries):
        if len(out) >= num:
            break
        R = mallows_profile(n, m, phi, rng, center=rng.permutation(m))
        if keep is None or keep(R):
            out.append(R)
    if len(out) < num:
        print(f"warning: only found {len(out)} of {num} profiles")
    return out


def order_str(ballot):
    """[2, 1, 4, 3] -> '2 > 1 > 4 > 3' (candidates best first, 1-based like the prompts)."""
    return " > ".join(str(c + 1) for c in np.argsort(ballot))


# ---- edits ----

def raise_candidate(R, voters, c, steps=1):
    """Move candidate c up `steps` places (None = to the top) on each ballot in `voters`."""
    R = R.copy()
    for v in np.atleast_1d(voters):
        order = list(np.argsort(R[v]))       # best -> worst
        i = order.index(c)
        j = 0 if steps is None else max(0, i - steps)
        order.insert(j, order.pop(i))
        R[v] = np.argsort(order) + 1
    return R


def replace_ballot(R, v, ballot):
    R = R.copy()
    R[v] = ballot
    return R


def relabel(R, perm):
    """Rename candidates: old candidate c becomes perm[c]. np.argsort(perm)[w] maps a winner back."""
    R2 = np.empty_like(R)
    R2[:, perm] = R
    return R2


def make_pareto(R, x, y):
    """Make every voter rank x above y. Where y was above x, x gets moved to right above y,
    so y only drops one place (stays a strong candidate)."""
    R = R.copy()
    for v in range(len(R)):
        if R[v, y] < R[v, x]:
            order = list(np.argsort(R[v]))
            order.remove(x)
            order.insert(order.index(y), x)
            R[v] = np.argsort(order) + 1
    return R


# ---- test cases ----

def pareto_traps(num, n, m, rng=0):
    """Profiles for the unanimity check: take the Borda winner y, pick another candidate x, and make
    everyone rank x above y. y was winning a moment ago, so picking it is a real mistake."""
    rng = np.random.default_rng(rng)
    out = []
    for R in sample_profiles(num, n, m, rng):
        y = single_winner(RULES["borda"](R))
        x = int(rng.choice([c for c in range(m) if c != y]))
        out.append(make_pareto(R, x, y))
    return out


def find_irv_monotonicity_cases(num, n, m, rng=0, max_group=3, max_tries=100000):
    """
    Profiles where raising the IRV winner on a few ballots makes it lose, with no ties anywhere.
    Returns dicts with profile, voters (raised together), steps (None = to the top), irv_before, irv_after.

    Note: on a single ballot this can only happen through a tie. Raising the winner on one ballot
    moves one first-place vote (winner +1, someone else -1), and that can only flip the elimination
    order by making two counts equal. So every case here has 2+ voters. At n = 7 there are none at
    all (even with 3 ballots); n = 15, m = 4 works.
    """
    rng = np.random.default_rng(rng)
    cases = []
    for _ in range(max_tries):
        if len(cases) >= num:
            break
        R = mallows_profile(n, m, 1.0, rng, center=rng.permutation(m))
        if irv_has_tie(R):
            continue
        w = int(instant_runoff(R)[0])
        can_raise = [v for v in range(n) if R[v, w] != 1]
        found = None
        for size in range(1, max_group + 1):
            for group in itertools.combinations(can_raise, size):
                for steps in [1, None]:
                    R2 = raise_candidate(R, list(group), w, steps)
                    if not irv_has_tie(R2) and instant_runoff(R2)[0] != w:
                        found = {"profile": R, "voters": [int(v) for v in group], "steps": steps,
                                 "irv_before": w, "irv_after": int(instant_runoff(R2)[0])}
                        break
                if found:
                    break
            if found:
                break
        if found:
            cases.append(found)
    if len(cases) < num:
        print(f"warning: only found {len(cases)} of {num} cases")
    return cases


def manipulations(rule, R, v):
    """All ballots voter v could report instead that get them a winner they truly like more
    (everyone else fixed, ties broken by lowest index). Returns [(ballot as tuple of ranks, new winner)]."""
    w = single_winner(rule(R))
    if w is None:
        return []
    out = []
    for ballot in itertools.permutations(range(1, R.shape[1] + 1)):
        if np.array_equal(ballot, R[v]):
            continue
        w2 = single_winner(rule(replace_ballot(R, v, ballot)))
        if w2 is not None and R[v, w2] < R[v, w]:
            out.append((ballot, w2))
    return out


def manipulable_voters(R, rules=("plurality", "borda", "irv")):
    """Voters who can do better under at least one of these rules by lying. Usually empty when
    one candidate is way ahead."""
    return [v for v in range(len(R)) if any(manipulations(RULES[r], R, v) for r in rules)]


def rules_disagree(R):
    """True if plurality / Borda / IRV / Condorcet don't all give the same winner(s) (condorcet ignored on cycles)."""
    outcomes = {tuple(f(R).tolist()) for f in RULES.values()} - {()}
    return len(outcomes) > 1


def has_condorcet_winner(R):
    return len(condorcet(R)) > 0
