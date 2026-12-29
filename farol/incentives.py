"""Expected payoffs for each of the four rules, holding the other 99 rules fixed."""

import csv
from math import comb, fsum, isfinite
from numbers import Integral, Real

import numpy as np

TOL = 1e-12
# Codes 0, 1, 2 and 3 mean neither, green only, red only and both.


def mass(n, p):
    """Binomial probabilities P(X=k), k=0,...,n."""
    return [comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]


def visit_value(always, matching, opposite, e, target, penalty=1.0):
    """Payoff from joining. Counts exclude the customer under consideration."""
    # Conditional on the display, i and j are the two kinds of reading errors.
    # An error loses one matching guest or brings in one opposite guest.
    miss, extra = mass(matching, e), mass(opposite, e)

    def payoff(count):
        return count / target if count <= target else -penalty

    return fsum(
        x * y * payoff(always + matching - i + j + 1)
        for i, x in enumerate(miss)
        for j, y in enumerate(extra)
    )


def conditional_values(counts, code, e, target=60, penalty=1.0):
    """Visit value for each READING. Remove the focal player before pricing entry."""
    counts = np.asarray(counts)
    if (
        counts.shape != (4,)
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or code not in range(4)
        or counts[code] == 0
    ):
        raise ValueError("The selected rule must have a customer.")
    others = counts.copy()
    others[code] -= 1
    _, g, r, a = map(int, others)
    green = visit_value(a, g, r, e, target, penalty)
    red = visit_value(a, r, g, e, target, penalty)
    return (1 - e) * green + e * red, e * green + (1 - e) * red


def value_rules(policy, e=0.05, target=60, penalty=1.0):
    """Return each customer's expected payoff and largest unilateral improvement."""
    policy = np.asarray(policy)
    if (
        policy.ndim != 2
        or policy.shape[1] != 2
        or not np.isin(policy, (0, 1)).all()
        or not 0 <= e <= 0.5
        or not isinstance(target, Integral)
        or not 1 < target < len(policy)
        or not isinstance(penalty, Real)
        or isinstance(penalty, bool)
        or not isfinite(penalty)
        or penalty <= 0
    ):
        raise ValueError("Check binary decisions, error rate and attendance target.")
    codes = policy.astype(int) @ np.array([1, 2])
    counts = np.bincount(codes, minlength=4)
    current = np.empty(len(codes))
    gain = np.empty(len(codes))
    for code in np.flatnonzero(counts):
        green, red = conditional_values(counts, code, e, target, penalty)
        # Each reading has probability one half before the display is drawn.
        on_g, on_r = 0.5 * green, 0.5 * red
        menu = (0.0, on_g, on_r, on_g + on_r)
        current[codes == code] = menu[code]
        gain[codes == code] = max(menu) - menu[code]
    return current, gain


def minimum_losses(before, after):
    """Minimum number losing more than TOL under any reassignment.

    Read new payoffs in ascending order. If a payoff cannot cover even the
    smallest remaining baseline, discard it. Otherwise match those two.
    In any optimal matching that uses this new payoff for a higher baseline,
    swapping their assignments preserves the number of people covered.
    """
    if (
        np.ndim(before) != 1
        or np.shape(before) != np.shape(after)
        or not len(before)
        or not np.isfinite(before).all()
        or not np.isfinite(after).all()
    ):
        raise ValueError("Two equally long finite payoff vectors are required.")
    required = np.sort(np.asarray(before, float))
    covered = 0
    for offer in np.sort(np.asarray(after, float)):
        if offer - required[covered] >= -TOL:
            covered += 1
    return len(required) - covered


def compare_customers(before, after):
    """Same simulated seed and customer index in the two training conditions."""
    before, after = np.asarray(before, float), np.asarray(after, float)
    if (
        before.shape != after.shape
        or before.ndim != 1
        or not before.size
        or not np.isfinite(before).all()
        or not np.isfinite(after).all()
    ):
        raise ValueError("One pair of payoffs per customer is required.")
    change = after - before
    winners = int(np.sum(change > TOL))
    losers = int(np.sum(change < -TOL))
    return dict(
        better_off=winners,
        worse_off=losers,
        unchanged=len(before) - winners - losers,
        minimum_losers=minimum_losses(before, after),
        # Lower bound independent of the assignment of customer IDs.
        fewer_positive=max(0, int((before > TOL).sum() - (after > TOL).sum())),
        pareto=int(winners > 0 and losers == 0),
    )


def participation_changes(clear, noisy, before, after):
    """Distinguish net access from changes in individual expected payoffs."""
    if (
        clear.shape != noisy.shape
        or clear.ndim != 2
        or clear.shape[1] != 2
        or before.shape != after.shape
        or before.shape != (len(clear),)
        or not np.isin(clear, (0, 1)).all()
        or not np.isin(noisy, (0, 1)).all()
        or not np.isfinite(before).all()
        or not np.isfinite(after).all()
    ):
        raise ValueError("Misaligned policies or payoffs.")
    attends_before = clear.any(axis=1)
    attends_after = noisy.any(axis=1)
    loss = after - before < -TOL
    return {
        "stop_visiting": int((attends_before & ~attends_after).sum()),
        "start_visiting": int((~attends_before & attends_after).sum()),
        "lose_and_stop": int((loss & attends_before & ~attends_after).sum()),
        "lose_and_continue": int((loss & attends_before & attends_after).sum()),
    }


def read_values(path, key):
    with np.load(path, allow_pickle=False) as data:
        q = data[key]
    if q.shape != (100, 100, 2) or q.dtype.kind != "f" or not np.isfinite(q).all():
        raise ValueError(f"{path} requires 100 complete two-colour runs.")
    return q > 0


def load_sample(root, repeat):
    if repeat:
        path = root / "confirmation/repetition.npz"
        profiles = [read_values(path, key) for key in ("q0", "q5")]
        source = root / "confirmation/essais.csv"
    else:
        profiles = [
            read_values(root / "resultats" / path, "q")
            for path in ("principal/public_2.npz", "signal/lecture_05.npz")
        ]
        source = root / "resultats/lecture.csv"
    with source.open(encoding="utf-8", newline="") as fh:
        rows = [
            r
            for r in csv.DictReader(fh)
            if r.get("pourcent", "5") == "5" and r["mode"] in ("fixe", "appris")
        ]
    ref = {(int(row["graine"]), row["mode"]): row for row in rows}
    start = 100 if repeat else 0
    expected = {(g, m) for g in range(start, start + 100) for m in ("fixe", "appris")}
    if len(rows) != len(expected) or set(ref) != expected:
        raise ValueError("Expected 100 pairs of reference rows at 5%.")
    return profiles, ref


def sample(root, repeat=False):
    profiles, ref = load_sample(root, repeat)
    rows = []
    for seed, pair in enumerate(zip(*profiles), start=100 if repeat else 0):
        row = dict(seed=seed)
        payoffs = []
        for pol, label, mode in zip(pair, ("clear", "noisy"), ("fixe", "appris")):
            u, g = value_rules(pol)
            payoffs.append(u)
            target = ref[seed, mode]
            for k, result in [("gain_moyen", u.mean()), ("gain_deviation_max", g.max())]:
                if not abs(result - float(target[k])) < 1e-10:
                    raise ArithmeticError(f"Mismatch in {k} at seed {seed}, {mode}.")
            row.update(
                {
                    label + "_equilibrium": int(g.max() < TOL),
                    label + "_can_gain": int((g >= TOL).sum()),
                    label + "_gain_over_005": int((g > 0.05).sum()),
                    label + "_best_gain": float(g.max()),
                    label + "_absent_can_gain": int(np.sum((g >= TOL) & ~pol.any(axis=1))),
                }
            )
        row.update(compare_customers(*payoffs))
        row.update(participation_changes(*pair, *payoffs))
        rows.append(row)
    return rows


def summary(rows):
    out = {"pairs": len(rows)}
    for k in rows[0]:
        if k == "seed":
            continue
        x = [r[k] for r in rows]
        out[k] = sum(x) if (k.endswith("_equilibrium") or k == "pareto") else fsum(x) / len(x)
    out["pairs_with_losers"] = sum(r["worse_off"] > 0 for r in rows)
    out["unavoidable_loss_pairs"] = sum(r["minimum_losers"] > 0 for r in rows)
    out["pairs_with_fewer_positive"] = sum(r["fewer_positive"] > 0 for r in rows)
    return out


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(root, out=None):
    rows, comparisons = [], []
    for repeat, name in [(False, "main"), (True, "repeat")]:
        values = sample(root, repeat)
        rows.extend(values)
        rec = dict(sample=name, **summary(values))
        comparisons.append(rec)
        print(
            f"{name}: equilibrium profiles {rec['clear_equilibrium']} vs "
            f"{rec['noisy_equilibrium']} / 100. At 5% test error, "
            f"{rec['better_off']:.2f} better off, {rec['worse_off']:.2f} worse off, "
            f"{rec['unchanged']:.2f} unchanged per 100 customers."
        )
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise FileExistsError("Use an empty directory for the new tables.")
        write_csv(out / "pairs.csv", rows)
        write_csv(out / "summary.csv", comparisons)
    return rows, comparisons
