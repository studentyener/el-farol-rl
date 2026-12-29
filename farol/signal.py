"""Signal binaire imparfait. Évaluation exacte des règles après apprentissage."""

import numpy as np

from .mesures import indicateurs, loi_independante


def evaluer_signal(bar, politique, erreur):
    """Renvoie les mesures et la loi de K, en intégrant les erreurs de lecture.

    La vraie couleur est équiprobable. Conditionnellement à elle, les erreurs
    sont indépendantes. Les deux colonnes donnent les actions pour les deux
    couleurs perçues. Le joueur qui dévie ignore la vraie couleur.
    """
    pol = np.asarray(politique, dtype=float)
    if pol.shape != (bar.population, 2) or not np.isin(pol, [0, 1]).all() or not 0 <= erreur <= 0.5:
        raise ValueError("Deux décisions binaires par client et une erreur entre 0 et 0,5.")
    canal = np.array([[1 - erreur, erreur], [erreur, 1 - erreur]])
    # p[i,c] est la probabilité de visite sachant que la vraie couleur est c.
    p = pol @ canal.T
    loi = (loi_independante(p[:, 0]) + loi_independante(p[:, 1])) / 2
    gain_visite = bar.gains()[1:]
    gains_des_autres = np.empty_like(p)
    # Quatre types de clients au plus. On retire le joueur étudié.
    for type_i in np.unique(pol, axis=0):
        masque = (pol == type_i).all(axis=1)
        autres = np.delete(p, np.flatnonzero(masque)[0], axis=0)
        for c in (0, 1):
            gains_des_autres[masque, c] = loi_independante(autres[:, c]) @ gain_visite
    # Bayes avec deux couleurs équiprobables et un canal symétrique.
    valeur = gains_des_autres @ canal
    gain_deviation = (np.maximum(0, valeur) - pol * valeur).mean(axis=1)
    return indicateurs(bar, loi, pol.mean(axis=1), gain_deviation), loi
