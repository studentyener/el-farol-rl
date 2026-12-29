"""Generate English Tables 5 to 9 from raw simulation outputs."""

import csv

import numpy as np


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)


def number(row, field, decimals=2):
    return f"{float(row[field]):.{decimals}f}"


def probability(row, field):
    return f"{float(row[field]):.2%}"


def export(root):
    data = root / "resultats"
    out = root / "tables"
    out.mkdir(exist_ok=True)
    by_model = {(r["variante"], r["scenario"]): r for r in read(data / "synthese.csv")}
    errors = {(int(r["pourcent"]), r["mode"]): r for r in read(data / "synthese_lecture.csv")}

    training = [["Training condition", "First 500", "1,751 to 2,250", "Last 500"]]
    for name, file in [
        ("Shared light", "principal/public_2.npz"),
        ("5% errors", "signal/lecture_05.npz"),
        ("Private colours", "principal/prive_2.npz"),
    ]:
        with np.load(data / file, allow_pickle=False) as store:
            distance = np.abs(store["affluence"].astype(float) - 60)
        if distance.shape != (4000, 100):
            raise ValueError("Table 5 requires the full training protocol.")
        periods = [distance[:500], distance[1750:2250], distance[-500:]]
        training.append([name, *(f"{x.mean():.2f}" for x in periods)])
    write(out / "table_5.csv", training)

    access = [["Signal", "Mean K", "K = 60", "Never go", "Always go", "Payoff"]]
    for name, key in [
        ("None", "aucun"),
        ("Two public colours", "public_2"),
        ("Two private colours", "prive_2"),
        ("Four public colours", "public_4"),
    ]:
        row = by_model["principal", key]
        access.append(
            [
                name,
                number(row, "moyenne", 3),
                probability(row, "p_cible"),
                number(row, "jamais"),
                number(row, "toujours"),
                number(row, "gain_moyen", 3),
            ]
        )
    write(out / "table_6.csv", access)

    comparison = [["Training", "Mean K", "K = 60", "K > 60", "Never go", "Payoff"]]
    for title, key in [("Without errors", "fixe"), ("With 5% errors", "appris")]:
        row = errors[5, key]
        comparison.append(
            [
                title,
                number(row, "moyenne", 3),
                probability(row, "p_cible"),
                probability(row, "p_exces"),
                number(row, "jamais"),
                number(row, "gain_moyen", 4),
            ]
        )
    write(out / "table_7.csv", comparison)

    sensitivity = [["Model", "Target", "At target", "Never go", "Always go"]]
    for title, key in [
        ("Table, step 0.05", "principal"),
        ("Table, step 0.10", "alpha_010"),
        ("Strict cutoff, step 0.05", "strict"),
        ("Shared output, step 0.05", "reseau"),
    ]:
        row = by_model[key, "public_2"]
        sensitivity.append(
            [
                title,
                59 if key == "strict" else 60,
                probability(row, "p_cible"),
                number(row, "jamais"),
                number(row, "toujours"),
            ]
        )
    extra = root / "robustness"
    networks = read(extra / "networks.csv")
    for mode, label in [("reordered", "Reordered inputs"), ("separate", "Separate outputs")]:
        group = [r for r in networks if r["output"] == mode]
        if len(group) != 100 or {int(r["seed"]) for r in group} != set(range(100)):
            raise ValueError("Missing or repeated neural controls.")
        mean = {k: np.mean([float(r[k]) for r in group]) for k in ("p_cible", "jamais", "toujours")}
        sensitivity.append(
            [
                label + ", step 0.05",
                60,
                probability(mean, "p_cible"),
                number(mean, "jamais"),
                number(mean, "toujours"),
            ]
        )
    write(out / "table_8.csv", sensitivity)
    effects = {
        (r["contrast"], r["measure"]): float(r["estimate"]) for r in read(extra / "effects.csv")
    }
    penalty = [["Visit payoff above 60", "K > 60 (pp)", "K = 60 (pp)", "Never go", "Payoff"]]
    for label, amount in (("standard", "−1.00"), ("half", "−0.50")):
        values = [effects[label, k] for k in ("p_exces", "p_cible", "jamais", "gain_moyen")]
        penalty.append(
            [
                amount,
                *[f"{100 * x:+.2f}" for x in values[:2]],
                f"{values[2]:+.2f}",
                f"{values[3]:+.3f}",
            ]
        )
    write(out / "table_8b.csv", [[str(s).replace("-", "−") for s in r] for r in penalty])

    samples = {r["sample"]: r for r in read(root / "incentives" / "summary.csv")}
    items = [
        ("Higher expected payoff", "better_off"),
        ("Lower expected payoff", "worse_off"),
        ("Unchanged expected payoff", "unchanged"),
        ("Minimum losses after reassignment", "minimum_losers"),
        ("Can gain by changing their rule alone", "noisy_can_gain"),
        ("Can gain more than 0.05 by doing so", "noisy_gain_over_005"),
    ]
    counts = [["Customers per 100", "Main sample", "Repeat"]]
    for label, key in items:
        counts.append([label, number(samples["main"], key), number(samples["repeat"], key)])
    write(out / "table_9.csv", counts)
