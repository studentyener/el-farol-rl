"""Le bar ignore les couleurs. Il ne voit que les décisions simultanées."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

COULEURS = {"aucun": 1, "public_2": 2, "prive_2": 2, "public_4": 4}


@dataclass(frozen=True)
class Bar:
    population: int = 100
    seuil: int = 60
    regle: str = "ambiance"
    penalite: float = 1.0

    def __post_init__(self):
        if not (
            isinstance(self.seuil, int)
            and isinstance(self.population, int)
            and 1 < self.seuil < self.population
        ):
            raise ValueError("Il faut 1 < seuil < population, en nombres entiers.")
        if self.regle not in ("ambiance", "strict"):
            raise ValueError("Règle inconnue.")
        if (
            isinstance(self.penalite, bool)
            or not isinstance(self.penalite, Real)
            or not isfinite(self.penalite)
            or self.penalite <= 0
        ):
            raise ValueError("La perte de congestion doit être finie et strictement positive.")

    @property
    def cible(self):
        # Arthur emploie la condition stricte n < 60.
        return self.seuil if self.regle == "ambiance" else self.seuil - 1

    def gains(self):
        """Gain si on vient, indexé par l'affluence totale (soi compris)."""
        n = np.arange(self.population + 1)
        if self.regle == "strict":
            return np.where(n < self.seuil, 1.0, -self.penalite)
        return np.where(n <= self.seuil, n / self.seuil, -self.penalite)

    def regler(self, decisions):
        """Interface explicite pour une soirée, utile aussi comme oracle de test."""
        actions = np.asarray(decisions)
        if actions.shape != (self.population,) or not np.isin(actions, [0, 1]).all():
            raise ValueError("Une décision binaire par personne est nécessaire.")
        total = int(actions.sum())
        return total, actions * self.gains()[total]
