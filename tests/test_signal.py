"""Contrôles indépendants de l'expérience sur les couleurs mal lues."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from farol.experience import Protocole, entrainer
from farol.mesures import evaluer
from farol.modele import Bar
from farol.signal import evaluer_signal
from farol.experiments import executer
from reference import reference


def enumerer(bar, pol, e):
    """Calcul direct de tous les mondes possibles dans un bar miniature."""
    n = len(pol)
    gains = np.zeros(n)
    loi = np.zeros(n + 1)
    for c in (0, 1):
        for vu in product((0, 1), repeat=n):
            proba = 0.5
            for couleur in vu:
                proba *= e if couleur != c else 1 - e
            k, u = bar.regler(pol[np.arange(n), list(vu)])
            loi[k] += proba
            gains += u * proba
    return gains, loi


class Signal(unittest.TestCase):
    def test_loi_et_meilleure_reponse(self):
        bar = Bar(4, 2)
        pol = np.array([[0, 1], [1, 0], [1, 1], [0, 0]])
        for e in (0, 0.01, 0.05, 0.25, 0.50):
            s, loi = evaluer_signal(bar, pol, e)
            u, brute = enumerer(bar, pol, e)
            np.testing.assert_allclose(loi, brute, atol=1e-14)
            self.assertAlmostEqual(s["gain_moyen"], u.mean())
            gain = 0
            for i in range(len(pol)):
                for nouvelle in product((0, 1), repeat=2):
                    change = pol.copy()
                    change[i] = nouvelle
                    autre, _ = enumerer(bar, change, e)
                    gain = max(gain, autre[i] - u[i])
            self.assertAlmostEqual(s["gain_deviation_max"], gain)

    def test_deux_bornes(self):
        pol = np.random.default_rng(42).integers(2, size=(100, 2))
        for e in (0, 0.5):
            s, loi = evaluer_signal(Bar(), pol, e)
            ref, autre = evaluer(Bar(), pol, prive=(e == 0.5))
            np.testing.assert_allclose(loi, autre, atol=1e-14)
            for k, v in ref.items():
                self.assertAlmostEqual(s[k], v)

    def test_rotation_et_variance(self):
        pol = np.array([[1, 1]] * 36 + [[1, 0]] * 24 + [[0, 1]] * 24 + [[0, 0]] * 16)
        for e in (0, 0.01, 0.05, 0.10, 0.25, 0.50):
            s, loi = evaluer_signal(Bar(), pol, e)
            self.assertAlmostEqual(s["moyenne"], 60)
            self.assertAlmostEqual(s["dispersion"] ** 2, 48 * e * (1 - e))
            exact = sum((comb(24, j) * e**j * (1 - e) ** (24 - j)) ** 2 for j in range(25))
            self.assertAlmostEqual(loi[60], exact)
            self.assertAlmostEqual(loi[61:].sum(), (1 - exact) / 2)

    def test_effet_invariant_et_permutation(self):
        pol = np.random.default_rng(7).integers(2, size=(100, 2))
        m = evaluer_signal(Bar(), pol, 0)[0]
        for e in (0.01, 0.05, 0.5):
            s, loi = evaluer_signal(Bar(), pol, e)
            t, autre = evaluer_signal(Bar(), pol[::-1, ::-1], e)
            np.testing.assert_allclose(loi, autre, atol=1e-14)
            for k in ("moyenne", "jamais", "toujours", "ecart_frequences"):
                self.assertAlmostEqual(m[k], s[k])
            self.assertAlmostEqual(t["gain_deviation_max"], s["gain_deviation_max"])

    def test_apprentissage_scalaire(self):
        p = Protocole(soirees=201, erreur=0.05)
        for a, b in zip(entrainer([23, 48], p, "public_2"), reference([23, 48], p, "public_2")):
            np.testing.assert_array_equal(a, b)

    def test_taux_invalide(self):
        for e in (-0.01, 0.51, float("nan")):
            with self.assertRaises(ValueError):
                Protocole(erreur=e)
        with self.assertRaises(ValueError):
            entrainer([1], Protocole(erreur=0.10), "public_4")

    def test_etude_complete_minuscule(self):
        with TemporaryDirectory() as dossier, redirect_stdout(StringIO()):
            d = executer(Path(dossier), graines=2, soirees=21, taille=1)
            self.assertEqual(len(d["signal"]), 6)
            self.assertEqual(d["signal"][0]["customers"]["unchanged"], 100)
            for b in d["signal"]:
                self.assertAlmostEqual(sum(b["customers"].values()), 100)
                self.assertAlmostEqual(b["fixe"]["moyenne"], d["signal"][0]["fixe"]["moyenne"])
                for m in ("appris", "fixe"):
                    self.assertAlmostEqual(sum(b[m]["loi"]), 1)
            self.assertAlmostEqual(
                d["signal"][-1]["appris"]["p_cible"],
                d["variantes"]["principal"]["scenarios"]["prive_2"]["p_cible"],
            )
            self.assertTrue((Path(dossier) / "signal/lecture_01.npz").exists())


if __name__ == "__main__":
    unittest.main()
