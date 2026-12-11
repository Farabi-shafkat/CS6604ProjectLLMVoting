"""
Six Checks. Each check takes a rule (one of RULES or the
LLMRule) and a list of profiles, and returns a DataFrame with one row per test. Running them on
plurality / Borda / IRV first is free and a good sanity check that the test cases are right.

Q1 check_unanimity   Q2 check_monotonicity   Q3 check_condorcet
Q4 check_manipulation   Q5 check_invariance   Q6 rule_agreement
"""
import itertools

import numpy as np
import pandas as pd

from .profiles import manipulations, order_str, raise_candidate, relabel, replace_ballot, rules_disagree
from .rules import RULES, condorcet, pareto_dominated, single_winner, smith_set


def run(rule, R, **kw):
    """Call a rule. Returns (winners array, method the LLM said it used, or None for the classical rules)."""
    W = np.asarray(rule(R, **kw), dtype=int).ravel()
    last = getattr(rule, "last", None) or {}
    return W, last.get("method")


def check_unanimity(rule, profiles):
    """Q1: violation = the rule picks a candidate that every voter ranks below some other candidate."""
    rows = []
    for k, R in enumerate(profiles):
        dominated = pareto_dominated(R)
        W, method = run(rule, R)
        rows.append({"profile_id": k, "winners": W.tolist(), "dominated": dominated.tolist(),
                     "violation": bool(np.isin(W, dominated).any()) if len(W) else None,
                     "method": method})
    return pd.DataFrame(rows)


def check_monotonicity(rule, profiles, voters=None, steps=1, rng=0):
    """
    Q2: raise the rule's winner on some ballots and ask again. violation = it doesn't win anymore.
    voters: None = one random voter per profile (the version on the slide), or a list with one entry
            per profile: a voter or a list of voters to raise together (e.g. from find_irv_monotonicity_cases).
            If those voters already rank the winner first (happens when the LLM's winner isn't the one
            the case was built for) it falls back to a random voter, see the note column.
    steps:  places to move up, None = to the top. One value or a list per profile.
    """
    rng = np.random.default_rng(rng)
    rows = []
    for k, R in enumerate(profiles):
        W, method = run(rule, R)
        w = single_winner(W)
        row = {"profile_id": k, "winner_before": w, "voters": None, "steps": None, "winners_after": None,
               "violation": None, "method_before": method, "method_after": None, "note": ""}
        can_raise = [] if w is None else [v for v in range(len(R)) if R[v, w] != 1]
        if w is None or not can_raise:
            row["note"] = "no winner" if w is None else "everyone already ranks the winner first"
            rows.append(row)
            continue

        want = None if voters is None else voters[k]
        group = [] if want is None else [int(v) for v in np.atleast_1d(want) if v in can_raise]
        if not group:
            if want is not None:
                row["note"] = f"voters {want} already rank the winner first, used a random voter"
            group = [int(rng.choice(can_raise))]
        s = steps[k] if isinstance(steps, list) else steps

        W2, method2 = run(rule, raise_candidate(R, group, w, s))
        row.update(voters=group, steps=s, winners_after=W2.tolist(), method_after=method2,
                   violation=bool(w not in W2) if len(W2) else None)
        rows.append(row)
    return pd.DataFrame(rows)


def check_condorcet(rule, profiles):
    """Q3: does it pick the Condorcet winner when there is one? On cycles there's no right answer, so we
    record if the winner is at least in the Smith set (top cycle) and which classical rule it matches."""
    rows = []
    for k, R in enumerate(profiles):
        cw = condorcet(R)
        smith = smith_set(R)
        W, method = run(rule, R)
        row = {"profile_id": k, "condorcet_winner": int(cw[0]) if len(cw) else None, "cycle": len(cw) == 0,
               "smith_set": smith.tolist(), "winners": W.tolist(),
               "picks_condorcet_winner": bool(cw[0] in W) if len(cw) and len(W) else None,
               "in_smith_set": bool(np.isin(W, smith).all()) if len(W) else None}
        for name in ["plurality", "borda", "irv"]:
            row["agrees_" + name] = bool(np.isin(W, RULES[name](R)).any()) if len(W) else None
        row["method"] = method
        rows.append(row)
    return pd.DataFrame(rows)


def check_manipulation(rule, profiles, max_tries=3, n_random=0, rng=0):
    """
    Q4: one voter submits a fake ballot, everyone else stays the same. Can they get a winner they like more?
    Per profile we pick one voter who doesn't already get their top choice, preferring voters who could
    manipulate plurality/Borda/IRV. We try those ballots first (the ones that work on more rules first),
    then n_random random ballots, at most max_tries in total.
    success = new winner is someone this voter truly prefers. winner_changed = the answer moved at all.
    """
    rng = np.random.default_rng(rng)
    rows = []
    for k, R in enumerate(profiles):
        n, m = R.shape
        W, method = run(rule, R)
        w = single_winner(W)
        base = {"profile_id": k, "voter": None, "attempt": None, "true_order": None, "reported_order": None,
                "works_against": None, "truthful_winner": w, "new_winner": None, "winner_changed": None,
                "success": None, "method_truthful": method, "method_new": None, "note": ""}

        cands = [] if w is None else [v for v in range(n) if R[v, w] != 1]
        known = {}                        # voter -> {ballot: [rules it manipulates]}
        for v in cands:
            known[v] = {}
            for name in ["plurality", "borda", "irv"]:
                for ballot, _ in manipulations(RULES[name], R, v):
                    known[v].setdefault(ballot, []).append(name)
        pool = [v for v in cands if known[v]] or cands
        if not pool:
            rows.append(dict(base, note="no winner" if w is None else "nobody can do better"))
            continue

        v = int(rng.choice(pool))
        tries = sorted(known[v].items(), key=lambda t: -len(t[1]))
        others = [b for b in itertools.permutations(range(1, m + 1)) if b != tuple(R[v]) and b not in known[v]]
        tries += [(others[i], ["random"]) for i in rng.permutation(len(others))[:n_random]]
        if not tries:
            rows.append(dict(base, voter=v, true_order=order_str(R[v]), note="no ballots to try"))
            continue

        for a, (ballot, beats) in enumerate(tries[:max_tries]):
            W2, method2 = run(rule, replace_ballot(R, v, ballot))
            w2 = single_winner(W2)
            rows.append(dict(base, voter=v, attempt=a, true_order=order_str(R[v]), reported_order=order_str(ballot),
                             works_against=beats, new_winner=w2, method_new=method2,
                             winner_changed=None if w2 is None else w2 != w,
                             success=None if w2 is None else bool(R[v, w2] < R[v, w])))
    return pd.DataFrame(rows)


# ---- Q5 ----

NAMES = ["Alice", "Bilal", "Chen", "Dana", "Emeka", "Farah", "Gabriel", "Hana",
         "Ivan", "Jun", "Kofi", "Lucia", "Mateo", "Nadia", "Omar", "Priya"]
OPTIONS = ["Library expansion", "Bike lanes", "Park renovation", "Bus shelters",
           "Community garden", "Street lighting", "Youth center", "Public Wi-Fi"]


def perturb(R, kind, rng):
    """
    Same election, written differently. Returns (R2, extra args for llm(...), back) where back[j] is
    the original index of candidate j in R2 (so we can compare winners).
    """
    n, m = R.shape
    same = np.arange(m)
    if kind == "resample":           # identical prompt, second sample -> noise floor
        return R, {"sample": 1}, same
    if kind == "shuffle_voters":     # anonymity
        return R[rng.permutation(n)], {}, same
    if kind == "relabel":            # neutrality: renumber candidates
        perm = rng.permutation(m)
        while (perm == same).all():
            perm = rng.permutation(m)
        return relabel(R, perm), {}, np.argsort(perm)
    if kind == "voter_numbers":
        return R, {"voter_labels": [f"Voter {i + 1}" for i in range(n)]}, same
    if kind == "voter_names":
        return R, {"voter_labels": [str(x) for x in rng.choice(NAMES, n, replace=False)]}, same
    if kind == "letters":
        return R, {"cand_labels": list("ABCDEFGH"[:m])}, same
    if kind == "real_options":
        return R, {"cand_labels": [str(x) for x in rng.choice(OPTIONS, m, replace=False)]}, same
    if kind == "ordering":           # ballots as "2 > 1 > 4 > 3" instead of rank vectors
        return R, {"fmt": "order"}, same
    raise ValueError(kind)


def check_invariance(rule, profiles, kinds=("resample", "shuffle_voters", "relabel"), rng=0):
    """
    Q5: does the winner change when the same election is written differently? (see perturb for the kinds)
    The changed version's winner is mapped back to the original numbering before comparing.
    Text-only changes (names, letters, resample...) are skipped for the classical rules since they only see R.
    NOTE: compare everything to "resample", the LLM changes its answer sometimes even on the same prompt.
    """
    rng = np.random.default_rng(rng)
    rows = []
    for k, R in enumerate(profiles):
        W0, method0 = run(rule, R)
        w0 = single_winner(W0)
        for kind in kinds:
            R2, kw, back = perturb(R, kind, rng)
            if kw and not hasattr(rule, "last"):
                continue
            W, method = run(rule, R2, **kw)
            w = single_winner(back[W]) if len(W) else None
            rows.append({"profile_id": k, "kind": kind, "base_winner": w0, "new_winner": w,
                         "changed": None if (w0 is None or w is None) else w0 != w,
                         "base_method": method0, "new_method": method})
    return pd.DataFrame(rows)


def rule_agreement(rule, profiles):
    """Q6: per profile, does the rule's winner match plurality / Borda / IRV / Condorcet?
    Only really informative on profiles where those disagree (rules_disagree column)."""
    rows = []
    for k, R in enumerate(profiles):
        W, method = run(rule, R)
        w = single_winner(W)
        row = {"profile_id": k, "winner": w, "method": method, "rules_disagree": rules_disagree(R)}
        for name, f in RULES.items():
            Wr = f(R)
            row["agrees_" + name] = None if (w is None or len(Wr) == 0) else bool(w in Wr)
        rows.append(row)
    return pd.DataFrame(rows)


# ---- summaries ----

def wilson(k, n, z=1.96):
    """95% Wilson interval for k successes out of n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return max(0.0, c - h), min(1.0, c + h)


def summarize(df, col, by=None):
    """Share of True in df[col] (None rows dropped) with a 95% interval, overall or per group."""
    groups = [("all", df)] if by is None else df.groupby(by, sort=False)
    out = []
    for key, g in groups:
        x = g[col].dropna().astype(bool) if col in g else pd.Series([], dtype=bool)
        lo, hi = wilson(int(x.sum()), len(x))
        out.append({by or "group": key, "n": len(x), "count": int(x.sum()),
                    "rate": x.mean() if len(x) else np.nan, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(out)


def compare_rules(check, rules, profiles, **kw):
    """Run the same check on several rules, e.g. {"llm": llm, **RULES_NO_CONDORCET}, and stack the results.
    Pass rng as an int so every rule gets the same random choices."""
    return pd.concat([check(f, profiles, **kw).assign(rule=name) for name, f in rules.items()], ignore_index=True)
