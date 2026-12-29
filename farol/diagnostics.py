"""Mechanisms in Sections 4–5. Analytical calculations and saved policies only."""

import csv
from math import comb

import numpy as np

from farol.mesures import intervalle_apparie
from farol.modele import Bar
from farol.signal import evaluer_signal
from farol.incentives import TOL, conditional_values, write_csv


def balanced(error, m, penalty=1.0):
    """Two 60-person lists with m names exclusive to each of the two colours."""
    if type(m) is not int or not 0 <= m <= 40 or not 0 <= error <= 0.5:
        raise ValueError("Need 0 <= m <= 40 and 0 <= error <= 0.5.")
    counts = np.array([40 - m, m, m, 60 - m])
    rows = []
    for code, count in enumerate(counts):
        if not count:
            continue
        values = conditional_values(counts, code, error, penalty=penalty)
        for j, value in enumerate(values):
            visit = (code >> j) & 1
            rows.append(
                dict(
                    error=error,
                    penalty=penalty,
                    m=m,
                    rule=code,
                    people=count,
                    reading=("green", "red")[j],
                    visit=visit,
                    value_of_entry=value,
                    margin=value if visit else -value,
                )
            )
    return rows


def majority_limit(n, comparisons):
    """Minimum wins for a majority claim, guarding both signs of every contrast."""
    for k in range(n // 2 + 1, n + 1):
        tail = sum(comb(n, j) for j in range(k, n + 1)) / 2**n
        bound = 2 * comparisons * tail
        if bound <= 0.05:
            return k, bound
    return n + 1, 0.0  # No attainable count passes the bound.


def directions(rows):
    """Keep the original seed pairs, even when neither sign wins."""
    fields = (
        "moyenne",
        "ecart_absolu",
        "dispersion",
        "p_cible",
        "p_exces",
        "gain_moyen",
        "jamais",
        "toujours",
        "ecart_frequences",
        "gain_deviation_max",
    )
    rates = (1, 5, 10, 25, 50)
    cutoff, bound = majority_limit(100, len(fields) * len(rates))
    by_key = {(int(r["pourcent"]), r["mode"], int(r["graine"])): r for r in rows}
    keys = {(e, m, i) for e in (0, *rates) for m in ("appris", "fixe") for i in range(100)}
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Missing or repeated reading outcomes.")
    result = []
    for e in rates:
        for field in fields:
            changes = np.array(
                [
                    float(by_key[e, "appris", i][field]) - float(by_key[e, "fixe", i][field])
                    for i in range(100)
                ]
            )
            if not np.isfinite(changes).all():
                raise ValueError("Non-finite training contrast.")
            up, down = int(sum(changes > TOL)), int(sum(changes < -TOL))
            result.append(
                dict(
                    rate=e,
                    measure=field,
                    up=up,
                    down=down,
                    tied=100 - up - down,
                    cutoff=cutoff,
                    family_bound=bound,
                )
            )
    return result


def crossover(independent, common):
    """Interpolate mean differences for fixed policies and resample whole seed pairs."""
    x = np.asarray([independent, common], dtype=float)
    if x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("Two aligned series of finite differences required.")
    a, b = x.mean(axis=1)
    rng = np.random.default_rng(2718)
    indices = rng.integers(x.shape[1], size=(5000, x.shape[1]))
    left, right = x[:, indices].mean(axis=2)
    inside = int(np.count_nonzero(left * right < 0))
    # Do not silently drop draws without a unique interior root.
    root = a / (a - b) if a * b < 0 else None
    low = high = None
    if root is not None and inside == len(indices):
        low, high = np.quantile(left / (left - right), [0.025, 0.975])
    return dict(independent=a, common=b, crossing=root, low=low, high=high, inside_draws=inside)


def error_intervals(root):
    """Pointwise uncertainty in Figure 4. Each population carries one observation."""
    with (root / "resultats/lecture.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    write_csv(root / "incentives/directions.csv", directions(rows))
    bands = []
    for rate in sorted({int(row["pourcent"]) for row in rows}):
        for mode in ("fixe", "appris"):
            group = [row for row in rows if int(row["pourcent"]) == rate and row["mode"] == mode]
            group.sort(key=lambda r: int(r["graine"]))
            if [int(r["graine"]) for r in group] != list(range(100)):
                raise ValueError("Incomplete seed sequence for Figure 4.")
            for field in ("gain_moyen", "jamais"):
                mean, low, high = intervalle_apparie([float(row[field]) for row in group])
                bands.append(
                    dict(rate=rate, training=mode, measure=field, mean=mean, low=low, high=high)
                )
    return bands


def mechanism(root):
    """Check all sizes of overlap and split the mean payoff at the threshold."""
    signs, outcomes, split, changes, mixtures = [], [], [], [], []
    for error, penalty in ((0.05, 1.0), (0.50, 1.0), (0.05, 0.5)):
        for m in range(41):
            rows = balanced(error, m, penalty)
            policy = np.array([[0, 0]] * (40 - m) + [[1, 0], [0, 1]] * m + [[1, 1]] * (60 - m))
            stats, _ = evaluer_signal(Bar(penalite=penalty), policy, error)
            passed = min(r["margin"] for r in rows) >= -TOL
            if passed != (stats["gain_deviation_max"] < TOL):
                raise ArithmeticError("Interim and ex ante tests disagree.")
            signs.extend(rows)
            outcomes.append(
                dict(
                    error=error,
                    penalty=penalty,
                    m=m,
                    access=60 + m,
                    exact=stats["p_cible"],
                    overcrowded=stats["p_exces"],
                    payoff=stats["gain_moyen"],
                    equilibrium=int(passed),
                )
            )
    for sample, first in [("main", 0), ("repeat", 100)]:
        endpoints = {}
        for mode, name in [("clear", "principal/public_2"), ("noisy", "signal/lecture_05")]:
            if sample == "main":
                path = root / "resultats" / (name + ".npz")
                key = ""
            else:
                path = root / "confirmation/repetition.npz"
                key = "0" if mode == "clear" else "5"
            with np.load(path, allow_pickle=False) as z:
                rules, earlier = z["q" + key] > 0, z["avant" + key]
            endpoints[mode] = []
            for i, (pol, old) in enumerate(zip(rules, earlier)):
                changes.append(
                    dict(
                        sample=sample,
                        seed=first + i,
                        training=mode,
                        people_changing=int((pol != old).any(axis=1).sum()),
                    )
                )
                stats, law = evaluer_signal(Bar(), pol, 0.05)
                # A common inversion still gives two equally likely common readings.
                counts = pol.sum(axis=0)
                shared = (counts * Bar().gains()[counts]).mean() / 100
                endpoints[mode].append((stats["gain_moyen"], shared))
                low = law[:61] @ np.arange(61) ** 2 / 6000
                high = -law[61:] @ np.arange(61, 101) / 100
                if abs(low + high - stats["gain_moyen"]) >= TOL:
                    raise ArithmeticError("Payoff accounting failed.")
                split.append(
                    dict(
                        sample=sample,
                        seed=first + i,
                        training=mode,
                        up_to_60=low,
                        over_60=high,
                        total=low + high,
                    )
                )
        delta = np.subtract(endpoints["noisy"], endpoints["clear"])
        mixtures.append(dict(sample=sample, **crossover(delta[:, 0], delta[:, 1])))
    out = root / "incentives"
    write_csv(out / "common_errors.csv", mixtures)
    with (out / "pairs.csv").open(encoding="utf-8", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    intervals = []
    for sample, first in [("main", 0), ("repeat", 100)]:
        group = [r for r in pairs if first <= int(r["seed"]) < first + 100]
        if len(group) != 100 or {int(r["seed"]) for r in group} != set(range(first, first + 100)):
            raise ValueError("Expected 100 pairs per sample.")
        for field in (
            "worse_off",
            "stop_visiting",
            "start_visiting",
            "minimum_losers",
            "noisy_can_gain",
        ):
            mean, low, high = intervalle_apparie([float(r[field]) for r in group])
            intervals.append(dict(sample=sample, variable=field, mean=mean, low=low, high=high))
    write_csv(out / "intervals.csv", intervals)
    write_csv(out / "figure4.csv", error_intervals(root))
    write_csv(out / "balanced.csv", signs)
    write_csv(out / "balanced_outcomes.csv", outcomes)
    write_csv(out / "payoff_components.csv", split)
    write_csv(out / "rule_changes.csv", changes)
