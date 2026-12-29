"""Évaluation exacte des choix figés. Une ligne d'analyse par entraînement."""

import numpy as np


def loi_independante(probabilites):
    """Distribution de la somme de décisions de Bernoulli indépendantes."""
    probabilites = np.asarray(probabilites, dtype=float)
    if probabilites.ndim != 1 or not ((probabilites >= 0) & (probabilites <= 1)).all():
        raise ValueError("Vecteur de probabilités invalides.")
    loi = np.ones(1)
    for p in probabilites:
        loi = np.convolve(loi, [1 - p, p])
    return loi


def indicateurs(bar, loi, taux, gains_deviation):
    n = np.arange(bar.population + 1)
    moyenne = float(loi @ n)
    return {
        "moyenne": moyenne,
        "ecart_absolu": float(loi @ np.abs(n - bar.cible)),
        "dispersion": float(np.sqrt(loi @ (n - moyenne) ** 2)),
        "p_cible": float(loi[bar.cible]),
        "p_exces": float(loi[bar.cible + 1 :].sum()),
        "gain_moyen": float(loi @ (n * bar.gains())) / bar.population,
        "jamais": int(np.count_nonzero(taux == 0)),
        "toujours": int(np.count_nonzero(taux == 1)),
        "ecart_frequences": float(np.std(taux)),
        "gain_deviation_max": float(np.max(gains_deviation)),
    }


def evaluer_independants(bar, taux):
    """Signaux privés. Chacun peut changer ses choix pour ses deux couleurs.

    L'information privée ne prédit rien sur les autres. La meilleure réponse
    a donc la même valeur pour les deux couleurs. Les individus de même taux
    rencontrent la même loi des autres, que l'on ne calcule qu'une fois.
    """
    taux = np.asarray(taux, dtype=float)
    if taux.shape != (bar.population,) or not ((0 <= taux) & (taux <= 1)).all():
        raise ValueError("Une probabilité valide est nécessaire par personne.")
    loi = loi_independante(taux)
    delta = np.empty_like(taux)
    for p in np.unique(taux):
        masque = taux == p
        i = np.flatnonzero(masque)[0]
        autres = loi_independante(np.delete(taux, i))
        valeur = float(autres @ bar.gains()[1:])
        delta[masque] = max(0.0, valeur) - p * valeur
    return indicateurs(bar, loi, taux, delta), loi


def evaluer(bar, politique, prive=False):
    """Actions binaires après entraînement, rangées par individu puis couleur."""
    pol = np.asarray(politique)
    if (
        pol.ndim != 2
        or pol.shape[0] != bar.population
        or pol.shape[1] == 0
        or not np.isin(pol, [0, 1]).all()
    ):
        raise ValueError("Politique attendue de forme (individus, couleurs), binaire.")
    taux = pol.mean(axis=1)
    if prive:
        return evaluer_independants(bar, taux)
    # Signal commun. Chaque colonne est un profil simultané complet.
    effectif = pol.astype(int).sum(axis=0)
    loi = np.bincount(effectif, minlength=bar.population + 1) / pol.shape[1]
    # Quel serait le gain de venir compte tenu des autres, soi exclu ?
    autres = effectif[None, :] - pol.astype(int)
    venir = bar.gains()[autres + 1]
    delta = (np.maximum(venir, 0) - pol * venir).mean(axis=1)
    return indicateurs(bar, loi, taux, delta), loi


def stats(valeurs):
    valeurs = np.asarray(valeurs, dtype=float)
    return float(valeurs.mean()), float(valeurs.std(ddof=1)) if len(valeurs) > 1 else None


def intervalle_apparie(ecarts, graine=2718):
    """Bootstrap des différences entre graines appariées, percentiles à 95 %."""
    x = np.asarray(ecarts, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Différences non finies, absentes ou multidimensionnelles.")
    if len(x) < 2:
        return float(x.mean()), None, None
    rng = np.random.default_rng(graine)
    simulations = rng.choice(x, size=(5000, len(x))).mean(axis=1)
    bas, haut = np.quantile(simulations, [0.025, 0.975])
    return float(x.mean()), float(bas), float(haut)


def dissocier(bar, valeurs, variante):
    """Réévalue chaque règle apprise en public avec des tirages privés.

    Les mêmes personnes ont les mêmes probabilités marginales de venir.
    Seule change la dépendance de leurs décisions au sein d'une soirée.
    """
    if valeurs.ndim != 3 or valeurs.shape[1:] != (bar.population, 2):
        raise ValueError("Il faut deux couleurs pour chaque personne et chaque essai.")
    profils = []
    lignes = []
    for g, pol in enumerate(valeurs > 0):
        commun, _ = evaluer(bar, pol)
        separe, _ = evaluer(bar, pol, prive=True)
        for k in ("moyenne", "jamais", "toujours"):
            if not np.isclose(commun[k], separe[k], rtol=0, atol=1e-10):
                raise ArithmeticError("Les probabilités individuelles ont changé.")
        # 0 = jamais, 1 = première seulement, 2 = seconde seulement, 3 = les deux.
        profils.append("".join(map(str, pol[:, 0] + 2 * pol[:, 1])))
        lignes.append(
            dict(
                variante=variante,
                graine=g,
                moyenne=commun["moyenne"],
                jamais=commun["jamais"],
                toujours=commun["toujours"],
                cible_commun=commun["p_cible"],
                cible_separe=separe["p_cible"],
                exces_commun=commun["p_exces"],
                exces_separe=separe["p_exces"],
                gain_commun=commun["gain_moyen"],
                gain_separe=separe["gain_moyen"],
            )
        )
    resume = {"profils": profils}
    for mesure in ("cible", "exces", "gain"):
        comme = np.array([x[mesure + "_commun"] for x in lignes])
        sans = np.array([x[mesure + "_separe"] for x in lignes])
        ecart, bas, haut = intervalle_apparie(sans - comme)
        resume[mesure] = dict(
            commun=float(comme.mean()),
            separe=float(sans.mean()),
            difference=ecart,
            bas=bas,
            haut=haut,
        )
    return resume, lignes
