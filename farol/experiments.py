"""Simulations principales, erreurs de lecture et réplication sur les graines 100 à 199."""

import csv
import json
import platform
from pathlib import Path

import numpy as np

from farol.signal import evaluer_signal
from farol.verifier import check_arrays, controler
from farol.incentives import compare_customers, value_rules
from farol.experience import Protocole, entier, par_lots
from farol.mesures import dissocier, evaluer, evaluer_independants, intervalle_apparie, stats
from farol.modele import COULEURS, Bar


TAUX = (0, 1, 5, 10, 25, 50)


def ecrire_csv(chemin, lignes):
    with chemin.open("w", newline="", encoding="utf-8") as f:
        sortie = csv.DictWriter(f, fieldnames=list(lignes[0]))
        sortie.writeheader()
        sortie.writerows(lignes)


def enregistrer_indicateurs(p, scenario, resultats, dossier):
    """Évalue tous les profils finaux, y compris les résultats atypiques."""
    valeurs, frequentations, avant = resultats
    politiques = valeurs > 0  # Égalité résiduelle en évaluation : rester chez soi.
    stats_par_graine, lois = [], []
    for pol in politiques:
        mesures, loi = evaluer(p.bar, pol, prive=scenario == "prive_2")
        stats_par_graine.append(mesures)
        lois.append(loi)
    resume = {}
    for nom in stats_par_graine[0]:
        moy, ecart = stats([x[nom] for x in stats_par_graine])
        resume[nom] = moy
        resume[nom + "_et"] = ecart
    resume["egalites_q"] = int(np.count_nonzero(valeurs == 0))
    resume["sans_deviation"] = float(
        np.mean([x["gain_deviation_max"] < 1e-12 for x in stats_par_graine])
    )
    resume["loi"] = np.mean(lois, axis=0).tolist()
    # Fenêtres contiguës sur l'intégralité de l'apprentissage, exploration incluse.
    resume["suivi"] = [
        [
            int(indices[-1]) + 1,
            float(frequentations[indices].mean()),
            float(np.abs(frequentations[indices] - p.bar.cible).mean()),
        ]
        for indices in np.array_split(np.arange(p.soirees), min(80, p.soirees))
    ]
    np.savez_compressed(
        dossier / (scenario + ".npz"), q=valeurs, affluence=frequentations, avant=avant
    )
    return stats_par_graine, resume


def executer(sortie, graines=100, soirees=4000, taille=100, complet=True):
    if not all(entier(x) for x in (graines, soirees, taille)):
        raise ValueError("Les tailles et la durée doivent être des entiers.")
    if not (1 <= graines <= 1000 and 1 <= taille <= 1000 and soirees >= 2):
        raise ValueError("Graines et taille entre 1 et 1 000, au moins 2 soirées.")
    sortie = Path(sortie)
    sortie.mkdir(exist_ok=True, parents=True)
    if any(sortie.iterdir()):
        raise FileExistsError("Choisir un nouveau dossier pour préserver les simulations.")
    variantes = {"principal": Protocole(soirees=soirees)}
    if complet:
        variantes.update(
            {
                "alpha_010": Protocole(soirees=soirees, alpha=0.10),
                "strict": Protocole(bar=Bar(regle="strict"), soirees=soirees),
                "reseau": Protocole(soirees=soirees, methode="reseau"),
            }
        )
    series, synthese, comparaisons = [], [], []
    details, controles = {}, []
    for nom, p in variantes.items():
        dossier = sortie / nom
        dossier.mkdir()
        resultats = {}
        donnees = {}
        for scenario in COULEURS:
            q, historique, avant = par_lots(range(graines), p, scenario, taille)
            mesures, agregat = enregistrer_indicateurs(p, scenario, (q, historique, avant), dossier)
            if scenario == "public_2":
                controle, lignes = dissocier(p.bar, q, nom)
                controles.extend(lignes)
            resultats[scenario] = mesures
            donnees[scenario] = agregat
            for g, ligne in enumerate(mesures):
                series.append(dict(variante=nom, scenario=scenario, graine=g, **ligne))
            chiffres = {k: v for k, v in agregat.items() if k not in ("loi", "suivi")}
            synthese.append(dict(variante=nom, scenario=scenario, graines=graines, **chiffres))
            print(
                f"{nom:11s} {scenario:9s} moyenne {agregat['moyenne']:5.2f}  "
                f"cible {agregat['p_cible']:6.1%}  jamais {agregat['jamais']:5.2f}",
                flush=True,
            )
        for autre, temoin in (
            ("public_2", "aucun"),
            ("public_2", "prive_2"),
            ("public_4", "public_2"),
        ):
            for mesure in ("jamais", "p_cible", "ecart_absolu", "gain_moyen"):
                diff = [u[mesure] - v[mesure] for u, v in zip(resultats[autre], resultats[temoin])]
                ecart, bas, haut = intervalle_apparie(diff)
                comparaisons.append(
                    dict(
                        variante=nom,
                        traitement=autre,
                        temoin=temoin,
                        mesure=mesure,
                        difference=ecart,
                        bas=bas,
                        haut=haut,
                    )
                )
        alea, _ = evaluer_independants(p.bar, np.full(p.bar.population, 0.60))
        details[nom] = dict(
            cible=p.bar.cible,
            regle=p.bar.regle,
            alpha=p.alpha,
            methode=p.methode,
            scenarios=donnees,
            aleatoire=alea,
            controle=controle,
        )
    ecrire_csv(sortie / "essais.csv", series)
    ecrire_csv(sortie / "synthese.csv", synthese)
    ecrire_csv(sortie / "comparaisons.csv", comparaisons)
    ecrire_csv(sortie / "contrefactuel.csv", controles)
    contenu = dict(
        graines=graines,
        soirees=soirees,
        variantes=details,
        comparaisons=comparaisons,
        environnement=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            plateforme=platform.system(),
            machine=platform.machine(),
            taille_lots=taille,
            graine_initiale=0,
            epsilon_initial=0.30,
        ),
    )
    if complet:
        erreurs, contrastes, courbes = etudier(sortie, graines, soirees, taille)
        contenu["signal"] = courbes
        ecrire_csv(sortie / "lecture.csv", erreurs)
        ecrire_csv(sortie / "ecarts_lecture.csv", contrastes)
        ecrire_csv(
            sortie / "synthese_lecture.csv",
            [
                dict(
                    pourcent=b["pourcent"], mode=m, **{k: v for k, v in b[m].items() if k != "loi"}
                )
                for b in courbes
                for m in ("fixe", "appris")
            ],
        )
    texte = json.dumps(contenu, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (sortie / "donnees.json").write_text(texte, encoding="utf-8")
    return contenu


def etudier(dossier, graines, soirees, taille):
    dossier_signal = dossier / "signal"
    dossier_signal.mkdir()
    with np.load(dossier / "principal/public_2.npz", allow_pickle=False) as z:
        public = z["q"]
    lignes, comparaison, donnees = [], [], []
    for pct in TAUX:
        e = pct / 100
        protocole = Protocole(soirees=soirees, erreur=e)
        if pct == 0:
            appris = public
        elif pct == 50:
            # À 50 %, les couleurs perçues sont indépendantes et uniformes.
            with np.load(dossier / "principal/prive_2.npz", allow_pickle=False) as z:
                appris = z["q"]
        else:
            appris, historique, avant = par_lots(range(graines), protocole, "public_2", taille)
            np.savez_compressed(
                dossier_signal / f"lecture_{pct:02}.npz",
                q=appris,
                affluence=historique,
                avant=avant,
            )
        bloc = {"pourcent": pct}
        for mode, valeurs in (("fixe", public), ("appris", appris)):
            mesures, lois, gains = [], [], []
            for g, pol in enumerate(valeurs > 0):
                stats, loi = evaluer_signal(protocole.bar, pol, e)
                u, gain = value_rules(pol, e)
                if (
                    abs(u.mean() - stats["gain_moyen"]) >= 1e-10
                    or abs(gain.max() - stats["gain_deviation_max"]) >= 1e-10
                ):
                    raise ArithmeticError("Inconsistent payoff or best deviation.")
                gains.append(u)
                mesures.append(stats)
                lois.append(loi)
                lignes.append(dict(pourcent=pct, mode=mode, graine=g, **stats))
            sous = {k: float(np.mean([m[k] for m in mesures])) for k in mesures[0]}
            sous["loi"] = np.mean(lois, axis=0).tolist()
            sous["sans_deviation"] = float(
                np.mean([m["gain_deviation_max"] < 1e-12 for m in mesures])
            )
            bloc[mode] = sous
            if mode == "fixe":
                depart = mesures
                base_payoffs = gains
                if pct == 0:
                    reference = mesures
            for mesure in ("p_cible", "jamais", "gain_moyen", "p_exces"):
                for temoin, tab in (("commun", reference), ("fixe", depart)):
                    if (mode == "fixe" and temoin == "fixe") or pct == 0:
                        continue
                    d, bas, haut = intervalle_apparie(
                        [x[mesure] - y[mesure] for x, y in zip(mesures, tab)]
                    )
                    comparaison.append(
                        dict(
                            pourcent=pct,
                            mode=mode,
                            temoin=temoin,
                            mesure=mesure,
                            difference=d,
                            bas=bas,
                            haut=haut,
                        )
                    )
        comparisons = [compare_customers(a, b) for a, b in zip(base_payoffs, gains)]
        bloc["customers"] = {
            k: float(np.mean([d[k] for d in comparisons]))
            for k in ("better_off", "worse_off", "unchanged")
        }
        donnees.append(bloc)
        print(
            f"Erreur {pct:2}% | cible, règles fixes {bloc['fixe']['p_cible']:.2%} "
            f"| cible, après apprentissage {bloc['appris']['p_cible']:.2%}",
            flush=True,
        )
    return lignes, comparaison, donnees


def confirmer(dossier):
    dossier.mkdir(parents=True, exist_ok=True)
    if any(dossier.iterdir()):
        raise FileExistsError("Choisir un nouveau dossier.")
    graines = range(100, 200)
    standard, bruit = Protocole(), Protocole(erreur=0.05)
    q0, h0, a0 = par_lots(graines, standard, "public_2", 100)
    q5, h5, a5 = par_lots(graines, bruit, "public_2", 100)
    check_arrays(q0, h0, a0, 100, standard.soirees, 2)
    check_arrays(q5, h5, a5, 100, bruit.soirees, 2)
    np.savez_compressed(
        dossier / "repetition.npz", q0=q0, q5=q5, affluence0=h0, affluence5=h5, avant0=a0, avant5=a5
    )
    series, synthese, comparaisons = [], [], []
    for nom, pol, e in [("commun", q0 > 0, 0), ("fixe", q0 > 0, 0.05), ("appris", q5 > 0, 0.05)]:
        liste = []
        for i, x in zip(graines, pol):
            m, _ = evaluer_signal(standard.bar, x, e)
            controler(x, e, False, m)
            series.append(dict(graine=i, mode=nom, **m))
            liste.append(m)
        synthese.append(
            dict(mode=nom, **{k: float(np.mean([m[k] for m in liste])) for k in liste[0]})
        )
        if nom == "fixe":
            fixes = liste
        if nom == "appris":
            for k in ("jamais", "gain_moyen", "p_exces", "p_cible"):
                d, a, b = intervalle_apparie([i[k] - j[k] for i, j in zip(liste, fixes)])
                comparaisons.append(dict(mesure=k, difference=d, bas=a, haut=b))
    ecrire_csv(dossier / "essais.csv", series)
    ecrire_csv(dossier / "synthese.csv", synthese)
    ecrire_csv(dossier / "ecarts.csv", comparaisons)
    for ligne in synthese:
        print(
            ligne["mode"],
            {k: round(ligne[k], 5) for k in ("p_cible", "p_exces", "jamais", "gain_moyen")},
        )
