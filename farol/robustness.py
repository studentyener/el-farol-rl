"""Sensitivity checks. Same observation law within each paired comparison."""


import numpy as np

from farol.agents import Reseaux
from farol.experience import Protocole, entrainer
from farol.mesures import evaluer, intervalle_apparie
from farol.modele import Bar
from farol.signal import evaluer_signal
from farol.incentives import TOL, value_rules, write_csv
from farol.verifier import check_arrays, controler

FRESH = range(200, 300)


def contrast(label, field, x):
    """x contains one paired difference per seed, never one per individual."""
    estimate, lower, upper = intervalle_apparie(x)
    return dict(contrast=label, measure=field, estimate=estimate, lower=lower, upper=upper)


def train(out, name, seeds, protocol, monitor=False):
    snapshots = []
    late = {} if monitor else None
    q, counts = entrainer(seeds, protocol, "public_2", avant_fin=snapshots, suivi=late)
    old = snapshots[0]
    check_arrays(q, counts, old, len(seeds), protocol.soirees, 2)
    if monitor:
        if not np.array_equal(late["visits"].sum(axis=1), counts[-500:].sum(axis=0)):
            raise ArithmeticError("Late visit counts do not match attendance.")
        if np.any(np.any(old != (q > 0), axis=2) & (late["changes"] == 0)):
            raise ArithmeticError("Missing change in a final rule.")
    np.savez_compressed(out / (name + ".npz"), q=q, affluence=counts, avant=old, **(late or {}))
    return q > 0, old, late


def penalty_experiment(out):
    """Cross the congestion cost with training error on four matched sets of seeds."""
    records, summaries, effects = [], [], {}
    for label, cost in [("standard", 1.0), ("half", 0.5)]:
        bar = Bar(penalite=cost)
        groups = {}
        for rate in (0, 5):
            p = Protocole(bar=bar, erreur=rate / 100)
            current, earlier, late = train(out, f"{label}_{rate}", FRESH, p, monitor=True)
            group, payoffs = [], []
            for i, (seed, policy) in enumerate(zip(FRESH, current)):
                m, _ = evaluer_signal(bar, policy, 0.05)
                controler(policy, 0.05, False, m, cost)
                u, regret = value_rules(policy, penalty=cost)
                if not np.allclose(
                    [u.mean(), regret.max()],
                    [m["gain_moyen"], m["gain_deviation_max"]],
                    atol=1e-10,
                    rtol=0,
                ):
                    raise ArithmeticError("Mismatch between individual and aggregate payoffs.")
                payoffs.append(u)
                idle_gain = ~policy.any(axis=1) & (regret >= TOL)
                row = dict(
                    seed=seed,
                    penalty=cost,
                    training_pct=rate,
                    **m,
                    equilibrium=int(regret.max() < TOL),
                    changed=int((late["changes"][i] > 0).sum()),
                    different=int(np.any(policy != earlier[i], axis=1).sum()),
                    absent_can_gain=int(idle_gain.sum()),
                    absent_gain_no_update=int((idle_gain & (late["visits"][i] == 0)).sum()),
                )
                records.append(row)
                group.append(row)
            groups[rate] = group
            if rate == 0:
                base = np.stack(payoffs)
        diffs = {
            field: np.array([b[field] - a[field] for a, b in zip(groups[0], groups[5])])
            for field in ("p_exces", "p_cible", "jamais", "gain_moyen", "equilibrium")
        }
        diffs["worse_off"] = (np.stack(payoffs) < base - TOL).sum(axis=1)
        effects[label] = diffs
    # Subtract both within-seed effects before resampling the 100 quadruples.
    effects["half_minus_standard"] = {
        k: effects["half"][k] - v for k, v in effects["standard"].items()
    }
    for label, values in effects.items():
        for field, x in values.items():
            summaries.append(contrast(label, field, x))
    write_csv(out / "penalties.csv", records)
    write_csv(out / "effects.csv", summaries)


def output_experiment(root, out):
    """Match draws across networks. Change the initial overlap or separate the outputs."""
    seeds = range(100)
    with np.load(root / "resultats/reseau/public_2.npz", allow_pickle=False) as data:
        shared = data["q"] > 0
    ordered, _, _ = train(out, "reordered", seeds, Protocole(methode="inverse"))
    distinct, _, _ = train(out, "separate", seeds, Protocole(methode="separe"))
    if shared.shape != distinct.shape or ordered.shape != shared.shape:
        raise ValueError("Unmatched networks.")
    rows, arms = [], {}
    for name, rules in [("shared", shared), ("reordered", ordered), ("separate", distinct)]:
        initial = Reseaux(seeds, 100, 2, inverse=name == "reordered").entree
        overlaps = (initial[:, :, 0] * initial[:, :, 1]).sum(axis=-1).mean(axis=-1)
        arms[name] = []
        for seed, pol in enumerate(rules):
            m, _ = evaluer(Bar(), pol)
            controler(pol, None, False, m)
            m["rotate"] = int((pol[:, 0] != pol[:, 1]).sum())
            m["initial_dot"] = overlaps[seed]
            arms[name].append(m)
            rows.append(dict(seed=seed, output=name, **m))
    effects = []
    for name in ("separate", "reordered"):
        for field in ("rotate", "p_cible", "jamais", "gain_moyen", "initial_dot"):
            paired = [b[field] - a[field] for a, b in zip(arms["shared"], arms[name])]
            effects.append(contrast(name + "_minus_shared", field, paired))
    write_csv(out / "networks.csv", rows)
    write_csv(out / "network_effects.csv", effects)


def horizon_experiment(out, horizons=(2000, 8000), seeds=range(100)):
    """Repeat the Table 7 contrast with exploration rescaled to each horizon."""
    rows, effects = [], []
    for nights in horizons:
        arms = {}
        for rate in (0, 5):
            p = Protocole(soirees=nights, erreur=rate / 100)
            rules, _, _ = train(out, f"nights_{nights}_{rate}", seeds, p)
            arms[rate] = []
            for seed, policy in zip(seeds, rules):
                m, _ = evaluer_signal(p.bar, policy, 0.05)
                controler(policy, 0.05, False, m)
                m["equilibrium"] = int(m["gain_deviation_max"] < TOL)
                rows.append(dict(nights=nights, training_pct=rate, seed=seed, **m))
                arms[rate].append(m)
        for key in ("p_exces", "p_cible", "jamais", "gain_moyen", "equilibrium"):
            paired = [b[key] - a[key] for a, b in zip(arms[0], arms[5])]
            effects.append(contrast(nights, key, paired))
    write_csv(out / "horizons.csv", rows)
    write_csv(out / "horizon_effects.csv", effects)


def run(root):
    out = root / "robustness"
    out.mkdir()
    penalty_experiment(out)
    output_experiment(root, out)
    horizon_experiment(out)
