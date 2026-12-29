"""Contrôle des résultats par dénombrement, sans le moteur d'évaluation."""

import csv
import json
from collections import defaultdict
from math import comb, fsum, sqrt

import numpy as np

COLOURS = {"aucun": 1, "public_2": 2, "prive_2": 2, "public_4": 4}
RATES = (0, 1, 5, 10, 25, 50)


def binomiale(n, p):
    return [comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]


def loi_par_groupes(pol, e):
    """Addition directe des cas. e=None pour un signal public sans erreur."""
    n = len(pol)
    loi = [0.0] * (n + 1)
    if e is None:
        for k in pol.sum(axis=0):
            loi[k] += 1 / pol.shape[1]
        return loi
    # a = vert seul, b = rouge seul, t = les deux. Les autres restent chez eux.
    a, b, t = (
        int(np.sum((pol[:, 0] == x) & (pol[:, 1] == y))) for x, y in ((1, 0), (0, 1), (1, 1))
    )
    for u, v in [(a, b), (b, a)]:
        entrees = binomiale(v, e)
        for i, pi in enumerate(binomiale(u, e)):
            for j, pj in enumerate(entrees):
                loi[t + u - i + j] += 0.5 * pi * pj
    return loi


def controler(pol, e, strict, ligne, penalty=1.0):
    """Jeu à 100 clients. Regrouper les autres par règle, sans convolution."""
    loi = loi_par_groupes(pol, e)
    cible = 59 if strict else 60

    def utilite(k):
        return -penalty if k > cible else (1 if strict else k / 60)

    # Contrôle des regrets, par type de joueur. Les deux états vrais
    # sont intégrés AVANT la maximisation sur les actions possibles.
    regrets = []
    if e is None:
        totals = pol.astype(int).sum(axis=0)
        for decisions in np.unique(pol, axis=0):
            regrets.append(
                fsum(
                    max(0, (1 - 2 * int(a)) * utilite(int(k) + 1 - int(a)))
                    for a, k in zip(decisions, totals)
                )
                / len(decisions)
            )
    else:
        for actions, i in zip(*np.unique(pol, axis=0, return_index=True)):
            others = np.delete(pol, i, axis=0)
            always = int(others.all(axis=1).sum())
            g, r = (int(x) - always for x in others.sum(axis=0))

            def entry(a, b):
                missed, added = binomiale(a, e), binomiale(b, e)
                return fsum(
                    x * y * utilite(1 + always + a - u + v)
                    for u, x in enumerate(missed)
                    for v, y in enumerate(added)
                )

            green, red = entry(g, r), entry(r, g)
            v = ((1 - e) * green + e * red, e * green + (1 - e) * red)
            regrets.append(fsum(max(0, (1 - 2 * int(a)) * w) for a, w in zip(actions, v)) / 2)
    mean = fsum(i * p for i, p in enumerate(loi))
    rates = [sum(map(int, x)) / len(x) for x in pol]
    attendus = dict(
        gain_deviation_max=max(regrets),
        dispersion=sqrt(fsum((i - mean) ** 2 * p for i, p in enumerate(loi))),
        ecart_frequences=sqrt(fsum((f - mean / len(pol)) ** 2 for f in rates) / len(pol)),
        moyenne=mean,
        p_cible=loi[cible],
        p_exces=fsum(loi[cible + 1 :]),
        gain_moyen=fsum(i * utilite(i) * p / len(pol) for i, p in enumerate(loi)),
        ecart_absolu=fsum(abs(i - cible) * p for i, p in enumerate(loi)),
        jamais=sum(not any(x) for x in pol),
        toujours=sum(all(x) for x in pol),
    )
    if abs(fsum(loi) - 1) > 1e-10:
        raise ArithmeticError("Masse de probabilité incorrecte")
    for cle, valeur in attendus.items():
        if not abs(float(ligne[cle]) - valeur) < 1e-10:
            raise ArithmeticError(f"{cle} incorrect pour {ligne}")

    return np.array(loi)


def check_arrays(q, h, previous, runs, nights, colours):
    """Refuse les valeurs non finies, les mauvais axes et les effectifs impossibles."""
    if (
        q.shape != (runs, 100, colours)
        or not np.isfinite(q).all()
        or q.dtype.kind != "f"
        or h.shape != (nights, runs)
        or h.dtype.kind not in "iu"
        or h.min() < 0
        or h.max() > 100
        or previous.shape != q.shape
        or previous.dtype.kind != "b"
    ):
        raise ValueError("Dimensions, type ou valeurs invalides dans la trajectoire.")


def exact_keys(rows, fields, expected):
    keys = [tuple(row[k] for k in fields) for row in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f"Clés absentes, inattendues ou dupliquées pour {fields}.")


def check_law(distributions, block, strict=False):
    law = np.mean(distributions, axis=0)
    stored = np.asarray(block["loi"])
    if stored.shape != law.shape or not np.allclose(law, stored, atol=1e-10, rtol=0):
        raise ArithmeticError("Loi agrégée incohérente.")
    n = np.arange(101)
    payoff = np.where(n < 60, 1.0, -1.0) if strict else np.where(n <= 60, n / 60, -1.0)
    if not abs(float(block["gain_moyen"]) - law @ (n * payoff) / 100) < 1e-10:
        raise ArithmeticError("Gain agrégé incohérent.")


def lire(dossier, nom):
    with (dossier / nom).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mixte():
    """Un joueur est indifférent si son gain espéré de visite est nul."""

    def gain(p):
        return fsum(w * ((j + 1) / 60 if j < 60 else -1) for j, w in enumerate(binomiale(99, p)))

    a, b = 0.0, 1.0
    for _ in range(60):
        p = (a + b) / 2
        if gain(p) > 0:
            a = p
        else:
            b = p
    if abs(gain(p)) > 1e-12:
        raise ArithmeticError("Résidu du calcul d'indifférence")
    return p, binomiale(100, p)[60]


FIELDS = (
    "moyenne",
    "dispersion",
    "p_cible",
    "p_exces",
    "gain_moyen",
    "ecart_absolu",
    "jamais",
    "toujours",
    "gain_deviation_max",
    "ecart_frequences",
)


def check_summary(rows, summary, keys, blocks, ties=None):
    """Les moyennes, écarts-types et fréquences doivent suivre les essais contrôlés."""

    def key(row):
        return tuple(row[k] for k in keys)

    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    exact_keys(summary, keys, set(groups))
    if set(groups) != set(blocks):
        raise ValueError("Groupes manquants dans la synthèse.")
    for row in summary:
        group = groups[key(row)]
        block = blocks[key(row)]
        expected = {}
        for field in FIELDS:
            numbers = [float(r[field]) for r in group]
            avg = fsum(numbers) / len(group)
            expected[field] = avg
            if ties is not None:
                expected[field + "_et"] = (
                    sqrt(fsum((v - avg) ** 2 for v in numbers) / (len(group) - 1))
                    if len(group) > 1
                    else None
                )
        expected["sans_deviation"] = sum(
            float(r["gain_deviation_max"]) < 1e-12 for r in group
        ) / len(group)
        if ties is not None:
            expected["egalites_q"] = ties[key(row)]
            if int(row["graines"]) != len(group):
                raise ValueError("Nombre de graines incorrect.")
        for field, value in expected.items():
            for record in (row, block):
                observed = record[field]
                if value is None and observed in (None, ""):
                    continue
                if value is None or not abs(float(observed) - value) < 1e-10:
                    raise ArithmeticError(f"Synthèse incorrecte pour {key(row)}, {field}.")


def verifier(dossier):
    p, pk = mixte()
    print(f"Équilibre mixte du modèle principal. p={p:.9f}, Pr(K=60)={pk:.9f}")
    d = json.loads((dossier / "donnees.json").read_text(encoding="utf-8"))
    g, t = d["graines"], d["soirees"]
    if any(type(n) is not int for n in (g, t)) or not 1 <= g <= 1000 or t < 2:
        raise ValueError("Taille du protocole incorrecte.")
    variants = {"principal"}
    if "signal" in d:
        variants.update(("strict", "alpha_010", "reseau"))
    if set(d["variantes"]) != variants:
        raise ValueError("Variantes incorrectes.")
    expected = {(v, s): c for v in variants for s, c in COLOURS.items()}
    if "signal" in d:
        expected.update({("signal", f"lecture_{e:02}"): 2 for e in RATES[1:-1]})
    profils, ties = {}, {}
    for variant in variants:
        model = d["variantes"][variant]
        if (
            set(model["scenarios"]) != set(COLOURS)
            or model["cible"] != (59 if variant == "strict" else 60)
            or model["regle"] != ("strict" if variant == "strict" else "ambiance")
            or model["methode"] != ("reseau" if variant == "reseau" else "table")
            or model["alpha"] != (0.10 if variant == "alpha_010" else 0.05)
        ):
            raise ValueError("Le modèle sauvegardé ne correspond pas au protocole.")
    for (v, s), count in expected.items():
        nom = dossier / v / (s + ".npz")
        with np.load(nom, allow_pickle=False) as z:
            q, h = z["q"], z["affluence"]
            check_arrays(q, h, z["avant"], g, t, count)
            profils[v, s] = q > 0
            ties[v, s] = int((q == 0).sum())
            if v != "signal":
                if s == "public_2":
                    signatures = ["".join(map(str, row)) for row in (q > 0).astype(int) @ [1, 2]]
                    if signatures != d["variantes"][v]["controle"]["profils"]:
                        raise ValueError("Règles de visite incohérentes avec Q.")
                windows = np.array_split(h, min(80, t))
                target = d["variantes"][v]["cible"]
                expected_path = [
                    [len(part), part.mean(), np.abs(part.astype(float) - target).mean()]
                    for part in windows
                ]
                for i in range(1, len(windows)):
                    expected_path[i][0] += expected_path[i - 1][0]
                stored = d["variantes"][v]["scenarios"][s]["suivi"]
                if np.shape(stored) != np.shape(expected_path) or not np.allclose(
                    stored, expected_path, rtol=0, atol=1e-10
                ):
                    raise ArithmeticError("Effectifs incompatibles avec la courbe sauvegardée.")
    essais = lire(dossier, "essais.csv")
    exact_keys(
        essais,
        ("variante", "scenario", "graine"),
        {(v, s, str(i)) for v in variants for s in COLOURS for i in range(g)},
    )
    lois = {}
    for r in essais:
        k, s, i = r["variante"], r["scenario"], int(r["graine"])
        loi = controler(profils[k, s][i], 0.5 if s == "prive_2" else None, k == "strict", r)
        lois.setdefault((k, s), []).append(loi)
    for (v, s), group in lois.items():
        block = d["variantes"][v]["scenarios"][s]
        check_law(group, block, v == "strict")
    check_summary(
        essais,
        lire(dossier, "synthese.csv"),
        ("variante", "scenario"),
        {(v, s): d["variantes"][v]["scenarios"][s] for v, s in lois},
        ties,
    )
    print(f"{len(essais)} profils vérifiés, dix indicateurs par profil.")
    if "signal" in d:
        bruit = lire(dossier, "lecture.csv")
        exact_keys(
            bruit,
            ("pourcent", "mode", "graine"),
            {
                (str(e), mode, str(i))
                for e in RATES
                for mode in ("fixe", "appris")
                for i in range(g)
            },
        )
        if tuple(block["pourcent"] for block in d["signal"]) != RATES:
            raise ValueError("Grille de taux incorrecte.")
        lois = {}
        for r in bruit:
            pct, i, mode = int(r["pourcent"]), int(r["graine"]), r["mode"]
            if mode == "fixe" or pct == 0:
                cle = ("principal", "public_2")
            elif pct == 50:
                cle = ("principal", "prive_2")
            else:
                cle = ("signal", f"lecture_{pct:02}")
            loi = controler(profils[cle][i], pct / 100, False, r)
            lois.setdefault((pct, mode), []).append(loi)
        for block in d["signal"]:
            for mode in ("fixe", "appris"):
                check_law(lois[block["pourcent"], mode], block[mode])
        check_summary(
            bruit,
            lire(dossier, "synthese_lecture.csv"),
            ("pourcent", "mode"),
            {(str(b["pourcent"]), m): b[m] for b in d["signal"] for m in ("fixe", "appris")},
        )
        print(f"{len(bruit)} évaluations de signal vérifiées, dix indicateurs par cas.")
    print("Concordance des lois agrégées et des indicateurs vérifiés à 1e-10 près.")
