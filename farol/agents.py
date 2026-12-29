"""Le premier axe représente les expériences, le second les personnes.

Aucune personne ne partage ses paramètres. L'action rester chez soi vaut zéro
par construction. Seule la valeur de venir est à estimer pour chaque couleur.
"""

import numpy as np


def observation(signal, taille):
    """Accepte la couleur commune du lot ou une lecture par client, sans index négatif."""
    obs = np.asarray(signal)
    runs, people, colours = taille[:3]
    if (
        obs.shape not in ((runs, 1), (runs, people))
        or obs.dtype.kind not in "iu"
        or obs.min() < 0
        or obs.max() >= colours
    ):
        raise ValueError("Lecture de couleur invalide.")
    return obs.copy()


class Tables:
    def __init__(self, repetitions, population, couleurs):
        self.index = None
        self.q = np.zeros((repetitions, population, couleurs))
        self.essai = np.arange(repetitions)[:, None]
        self.individu = np.arange(population)

    def predire(self, signal):
        self.index = (self.essai, self.individu, observation(signal, self.q.shape))
        self.valeur = self.q[self.index]
        return self.valeur.copy()

    def actualiser(self, visites, score, alpha):
        if self.index is None:
            raise RuntimeError("Il faut prédire avant chaque mise à jour.")
        # Chaque épisode est terminal. Aucun gain du jour suivant n'est ajouté.
        self.q[self.index] = self.valeur + alpha * visites * (score - self.valeur)
        self.index = None

    def valeurs(self):
        return self.q.copy()


class Reseaux:
    """Régression neuronale de Q(venir) sur la couleur, sans bibliothèque de DL.

    Entrée one-hot, couche de 8 unités ReLU, sortie linéaire sans biais.
    Un réseau par individu. L'indexation remplace la multiplication one-hot.
    Le vecteur de sortie est partagé, sauf dans le contrôle à sorties distinctes.
    """

    def __init__(self, graines, population, couleurs, largeur=8, *, separe=False, inverse=False):
        if not isinstance(largeur, int) or isinstance(largeur, bool) or largeur < 1:
            raise ValueError("Largeur entière strictement positive requise.")
        self.index = None
        self.separe = separe
        self.essai = np.arange(len(graines))[:, None]
        self.individu = np.arange(population)
        self.entree = np.stack(
            [
                np.random.default_rng([g, 30]).uniform(0.0, 1.0, (population, couleurs, largeur))
                for g in graines
            ]
        )
        self.entree /= np.linalg.norm(self.entree, axis=-1, keepdims=True)
        if inverse:
            if couleurs != 2 or separe:
                raise ValueError("Le contrôle par permutation exige deux couleurs et une sortie.")
            # Associer le plus fort poids vert au plus faible poids rouge, etc.
            # Les poids de chaque ligne et sa norme restent les mêmes.
            ordre = np.argsort(self.entree[:, :, 0], axis=-1)
            rouge = self.entree[:, :, 1]
            np.put_along_axis(rouge, ordre, np.sort(rouge, axis=-1)[..., ::-1], axis=-1)
        self.sortie = (
            np.zeros_like(self.entree) if separe else np.zeros((len(graines), population, largeur))
        )

    def predire(self, signal):
        self.index = (self.essai, self.individu, observation(signal, self.entree.shape))
        self.x = self.entree[self.index]
        self.h = np.maximum(0.0, self.x)
        self.v = self.sortie[self.index] if self.separe else self.sortie
        self.valeur = np.einsum("bih,bih->bi", self.h, self.v)
        return self.valeur.copy()

    def actualiser(self, visites, score, alpha):
        if self.index is None:
            raise RuntimeError("Il faut prédire avant chaque mise à jour.")
        # SGD sur (r - Q)^2 / 2. Les deux gradients utilisent les anciens poids.
        delta = (alpha * visites * (score - self.valeur))[..., None]
        self.entree[self.index] = self.x + delta * self.v * (self.x > 0)
        if self.separe:
            self.sortie[self.index] = self.v + delta * self.h
        else:
            self.sortie += delta * self.h
        self.index = None

    def valeurs(self):
        if self.separe:
            return np.einsum("bich,bich->bic", np.maximum(self.entree, 0), self.sortie)
        return np.einsum("bich,bih->bic", np.maximum(self.entree, 0), self.sortie)
