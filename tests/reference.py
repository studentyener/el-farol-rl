"""Simulation client par client pour vérifier la version vectorisée."""

import numpy as np

from farol.experience import tirages
from farol.modele import COULEURS


def reference(graines, protocole, scenario):
    """Version simple sans calcul vectoriel dans le modèle ni dans les agents."""
    if protocole.methode != "table":
        raise ValueError("Référence tabulaire uniquement.")
    n = protocole.bar.population
    nb = COULEURS[scenario]
    q = [[[0.0] * nb for _ in range(n)] for _ in graines]
    courbe = []
    for t, (couleurs, uniforms) in enumerate(tirages(graines, protocole, scenario)):
        ligne = []
        demi = protocole.epsilon(t) / 2
        for tables, signaux, u in zip(q, couleurs.tolist(), uniforms.tolist()):
            if len(signaux) == 1:
                signaux = signaux * n
            visiteurs = []
            for personne in range(n):
                valeur = tables[personne][signaux[personne]]
                p = (1 - demi) if valeur > 0 else (demi if valeur < 0 else 0.5)
                if u[personne] < p:
                    visiteurs.append(personne)
            k = len(visiteurs)
            ligne.append(k)
            seuil = protocole.bar.seuil
            if protocole.bar.regle == "strict":
                gain = 1.0 if k < seuil else -protocole.bar.penalite
            else:
                gain = k / seuil if k <= seuil else -protocole.bar.penalite
            for personne in visiteurs:
                couleur = signaux[personne]
                ancienne = tables[personne][couleur]
                tables[personne][couleur] = ancienne + protocole.alpha * (gain - ancienne)
        courbe.append(ligne)
    return np.array(q), np.array(courbe)
