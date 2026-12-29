"""Simulations par lots, reproductibles quelle que soit la taille des lots."""

from dataclasses import dataclass, field
from numbers import Integral, Real

import numpy as np

from .agents import Reseaux, Tables
from .modele import COULEURS, Bar


def entier(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


def probabilite(x, maximum=1):
    return isinstance(x, Real) and not isinstance(x, bool) and 0 <= x <= maximum


@dataclass(frozen=True)
class Protocole:
    bar: Bar = field(default_factory=Bar)
    soirees: int = 4000
    alpha: float = 0.05
    exploration: float = 0.30
    methode: str = "table"
    erreur: float = 0.0

    def __post_init__(self):
        if not isinstance(self.bar, Bar):
            raise TypeError("Un modèle de bar est nécessaire.")
        if (
            not entier(self.soirees)
            or self.soirees < 2
            or not probabilite(self.alpha)
            or self.alpha == 0
            or not probabilite(self.exploration)
        ):
            raise ValueError("Paramètres d'apprentissage incorrects.")
        if not probabilite(self.erreur, 0.5):
            raise ValueError("Le taux d'erreur doit être compris entre 0 et 0,5.")
        if self.methode not in ("table", "reseau", "separe", "inverse"):
            raise ValueError("Méthode inconnue.")

    def epsilon(self, t):
        if not entier(t) or not 0 <= t < self.soirees:
            raise ValueError("Soirée hors de l'horizon.")
        return self.exploration * (1.0 - t / (self.soirees - 1)) ** 2


def tirages(graines, protocole, scenario, bloc=128):
    """Flux séparés par graine. Les mêmes uniformes servent aux décisions appariées."""
    graines = list(graines)
    valider(graines, scenario, bloc)
    n = protocole.bar.population
    nb = COULEURS[scenario]
    largeur = n if scenario == "prive_2" else 1
    if protocole.erreur and scenario != "public_2":
        raise ValueError("Les erreurs de lecture concernent deux couleurs communes.")
    erreurs = [np.random.default_rng([g, 40]) for g in graines] if protocole.erreur else []
    actions = [np.random.default_rng([g, 10]) for g in graines]
    signaux = [np.random.default_rng([g, 20]) for g in graines]
    for debut in range(0, protocole.soirees, bloc):
        k = min(bloc, protocole.soirees - debut)
        u = np.stack([r.random((k, n)) for r in actions], axis=1)
        if nb == 1:
            s = np.zeros((k, len(graines), 1), dtype=np.intp)
        else:
            s = (np.stack([r.random((k, largeur)) for r in signaux], axis=1) * nb).astype(np.intp)
        if erreurs:
            # La couleur réelle est commune, mais chaque client peut lire l'autre.
            mauvais = np.stack([r.random((k, n)) for r in erreurs], axis=1) < protocole.erreur
            s = np.bitwise_xor(s, mauvais)
        yield from zip(s, u)


def valider(graines, scenario, bloc):
    if (
        not graines
        or any(not entier(g) or g < 0 for g in graines)
        or len(set(graines)) != len(graines)
    ):
        raise ValueError("Les graines doivent être distinctes, positives ou nulles.")
    if scenario not in COULEURS or not entier(bloc) or bloc < 1:
        raise ValueError("Scénario ou taille de bloc incorrect.")


def proba_visite(q, epsilon):
    """Politique d'entraînement. Une égalité est départagée à pile ou face."""
    if not probabilite(epsilon):
        raise ValueError("Epsilon doit appartenir à [0, 1].")
    if not np.isfinite(q).all():
        raise ValueError("Estimation non finie.")
    demi = epsilon / 2
    return np.where(q > 0, 1 - demi, np.where(q < 0, demi, 0.5))


def entrainer(graines, protocole, scenario, bloc=128, *, avant_fin=None, suivi=None):
    """Retourne Q et les effectifs. Optionnellement, conserve une copie des
    règles avant les 500 dernières soirées (ou avant la première si T <= 500).
    Le suivi facultatif compte les changements de règle et les visites par
    personne durant cette fenêtre. Il ne modifie aucun tirage ni aucune décision.
    """
    graines = list(graines)
    valider(graines, scenario, bloc)
    n, m, c = protocole.bar.population, len(graines), COULEURS[scenario]
    if protocole.methode == "table":
        agents = Tables(m, n, c)
    else:
        agents = Reseaux(
            graines,
            n,
            c,
            separe=protocole.methode == "separe",
            inverse=protocole.methode == "inverse",
        )
    debut = max(0, protocole.soirees - 500)
    if suivi is not None:
        changements = np.zeros((m, n), dtype=np.int32)
        passages = np.zeros_like(changements)
    courbe = np.empty((protocole.soirees, m), dtype=np.int32)
    gains = protocole.bar.gains()
    for t, (signal, hasard) in enumerate(tirages(graines, protocole, scenario, bloc)):
        if t == debut and (avant_fin is not None or suivi is not None):
            precedent = agents.valeurs() > 0
            if avant_fin is not None:
                avant_fin.append(precedent)
        q = agents.predire(signal)
        # Un uniforme suffit pour la loi epsilon-greedy à deux actions.
        proba = proba_visite(q, protocole.epsilon(t))
        visites = hasard < proba
        # On compte TOUTES les décisions avant de payer qui que ce soit.
        courbe[t] = visites.sum(axis=1)
        score = gains[courbe[t], None]
        agents.actualiser(visites, score, protocole.alpha)
        if suivi is not None and t >= debut:
            courant = agents.valeurs() > 0
            changements += np.any(courant != precedent, axis=2)
            passages += visites
            precedent = courant
    if suivi is not None:
        suivi.update(changes=changements, visits=passages)

    q = agents.valeurs()
    if not np.isfinite(q).all():
        raise FloatingPointError("Valeur apprise non finie.")
    return q, courbe


def par_lots(graines, protocole, scenario, taille):
    """Assemble les populations dans l'ordre des graines, sans interaction entre lots."""
    graines = list(graines)
    valider(graines, scenario, taille)
    avant = []
    lots = [
        entrainer(graines[i : i + taille], protocole, scenario, avant_fin=avant)
        for i in range(0, len(graines), taille)
    ]
    return (
        np.concatenate([q for q, _ in lots]),
        np.concatenate([h for _, h in lots], axis=1),
        np.concatenate(avant),
    )
