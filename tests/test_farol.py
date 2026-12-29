"""Lancer à la racine du projet avec python3 -m unittest discover -s tests -v."""

import itertools
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from farol.agents import Reseaux, Tables
from farol.mesures import dissocier
from farol.experience import Protocole, entrainer, tirages
from farol.mesures import evaluer, evaluer_independants, intervalle_apparie
from farol.modele import COULEURS, Bar
from farol.experiments import executer
from reference import reference


class Jeu(unittest.TestCase):
    def test_seuils(self):
        for k, valeur in ((1, 1 / 60), (30, 0.5), (59, 59 / 60), (60, 1), (61, -1), (100, -1)):
            total, gains = Bar().regler([1] * k + [0] * (100 - k))
            self.assertEqual(total, k)
            np.testing.assert_array_equal(gains[:k], valeur)
            np.testing.assert_array_equal(gains[k:], 0)
        np.testing.assert_array_equal(Bar(regle="strict").gains()[59:61], [1, -1])

    def test_tous_libres(self):
        for k in (0, 100):
            self.assertEqual(Bar().regler([int(k == 100)] * 100)[0], k)

    def test_permutation(self):
        bar = Bar()
        for k in (23, 60, 78):
            choix = np.arange(100) < k
            perm = np.random.default_rng(k).permutation(100)
            np.testing.assert_array_equal(bar.regler(choix)[1][perm], bar.regler(choix[perm])[1])

    def test_entrees_invalides(self):
        with self.assertRaises(ValueError):
            Bar(3, 5)
        for x in ([0], [1.1] * 100, [2] * 100):
            with self.assertRaises(ValueError):
                Bar().regler(x)
        with self.assertRaises(ValueError):
            Protocole(alpha=0)
        with self.assertRaises(ValueError):
            entrainer([0, 0], Protocole(), "aucun")

    def test_equilibres_exhaustifs(self):
        for regle in ("strict", "ambiance"):
            bar = Bar(6, 4, regle)
            for x in itertools.product((0, 1), repeat=6):
                gains = bar.regler(x)[1]
                meilleur = 0.0
                for i in range(6):
                    y = list(x)
                    y[i] = 1 - y[i]
                    meilleur = max(meilleur, bar.regler(y)[1][i] - gains[i])
                stats, _ = evaluer(bar, np.array(x)[:, None])
                self.assertAlmostEqual(meilleur, stats["gain_deviation_max"])
                self.assertEqual(meilleur == 0, sum(x) == bar.cible)


class Evaluation(unittest.TestCase):
    def test_moyenne_trompeuse(self):
        pol = np.column_stack((np.arange(100) < 20, np.ones(100)))
        stats, loi = evaluer(Bar(), pol)
        self.assertEqual(stats["moyenne"], 60)
        self.assertEqual(stats["p_cible"], 0)
        self.assertEqual(stats["ecart_absolu"], 40)
        self.assertEqual(loi[100], 0.5)

    def test_binomiale(self):
        stats, loi = evaluer_independants(Bar(), np.full(100, 0.6))
        self.assertAlmostEqual(stats["moyenne"], 60)
        self.assertAlmostEqual(loi[60], comb(100, 60) * (0.6**60) * (0.4**40))
        self.assertAlmostEqual(stats["dispersion"] ** 2, 24)
        self.assertAlmostEqual(sum(loi), 1.0)

    def test_public_prive_memes_politiques(self):
        pol = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
        a, pa = evaluer(Bar(4, 2), pol)
        b, pb = evaluer(Bar(4, 2), pol, prive=True)
        self.assertEqual(a["jamais"], b["jamais"])
        np.testing.assert_allclose(pa, [0, 0, 1, 0, 0])
        np.testing.assert_allclose(pb, [0, 0.25, 0.50, 0.25, 0])

    def test_deviations_privees_par_enumeration(self):
        bar = Bar(4, 2)
        pol = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])

        def gains(matrice):
            return np.mean(
                [
                    bar.regler(matrice[np.arange(4), list(s)])[1]
                    for s in itertools.product((0, 1), repeat=4)
                ],
                axis=0,
            )

        init = gains(pol)
        meilleur = 0
        for i in range(4):
            for regle in itertools.product((0, 1), repeat=2):
                change = pol.copy()
                change[i] = regle
                meilleur = max(meilleur, gains(change)[i] - init[i])
        stats, _ = evaluer(bar, pol, prive=True)
        self.assertAlmostEqual(stats["gain_deviation_max"], meilleur)
        self.assertAlmostEqual(stats["gain_moyen"], init.mean())

    def test_contrefactuel(self):
        q = np.array([[[1, -1], [-1, 1], [1, 1], [-1, -1]]])
        bilan, lignes = dissocier(Bar(4, 2), q, "test")
        self.assertEqual(bilan["profils"], ["1230"])
        self.assertEqual(bilan["cible"]["separe"], 0.5)
        self.assertEqual(bilan["cible"]["commun"], 1.0)
        self.assertEqual(lignes[0]["moyenne"], 2.0)
        self.assertIsNone(bilan["cible"]["bas"])

    def test_contrefactuel_deterministe(self):
        q = np.array([[[1, 1], [1, 1], [-1, -1], [-1, -1]]] * 2)
        bilan, _ = dissocier(Bar(4, 2), q, "test")
        for nom in ("cible", "exces", "gain"):
            self.assertEqual(bilan[nom]["difference"], 0)
        with self.assertRaises(ValueError):
            dissocier(Bar(4, 2), q[..., :1], "test")

    def test_intervalles(self):
        self.assertEqual(intervalle_apparie([3, 3, 3]), (3, 3, 3))
        self.assertEqual(intervalle_apparie([2]), (2, None, None))


class Apprentissage(unittest.TestCase):
    def test_mise_a_jour_locale(self):
        agent = Tables(1, 3, 2)
        agent.predire(np.array([[0, 1, 1]]))
        agent.actualiser(np.array([[0, 1, 0]]), np.array([[0.75]]), 0.2)
        np.testing.assert_allclose(agent.q, [[[0, 0], [0, 0.15], [0, 0]]])

    def test_concordance_reference(self):
        for regle in ("strict", "ambiance"):
            p = Protocole(bar=Bar(11, 6, regle), soirees=155)
            for scen in COULEURS:
                sortie = entrainer([5, 1, 8], p, scen)
                for x, y in zip(sortie, reference([5, 1, 8], p, scen)):
                    np.testing.assert_array_equal(x, y)

    def test_graines_blocs_et_independance(self):
        for methode in ("table", "reseau"):
            p = Protocole(soirees=72, methode=methode)
            for s in ("public_2", "prive_2"):
                q, tr = entrainer([4, 1, 5], p, s, bloc=15)
                autre, seul = entrainer([1], p, s, bloc=23)
                np.testing.assert_allclose(q[1], autre[0], atol=1e-14)
                np.testing.assert_array_equal(tr[:, 1], seul[:, 0])

    def test_tirages_apparies(self):
        p = Protocole(soirees=30)
        lots = [list(tirages([3, 5], p, s)) for s in COULEURS]
        for c in lots[1:]:
            for (_, u), (_, v) in zip(lots[0], c):
                np.testing.assert_array_equal(u, v)
        self.assertEqual(lots[1][0][0].shape, (2, 1))
        self.assertEqual(lots[2][0][0].shape, (2, 100))

    def test_gradient_reseau(self):
        modele = Reseaux([1], 2, 2, largeur=3)
        modele.sortie[0, 0] = [0.2, -0.1, 0.4]
        signal = np.array([[1]])

        def perte():
            return 0.5 * (modele.valeurs()[0, 0, 1] - 0.8) ** 2

        diff = 1e-6
        avant, gradients = [], []
        for param in (modele.entree, modele.sortie):
            avant.append(param.copy())
            grad = np.zeros_like(param)
            for idx in np.ndindex(param.shape):
                debut = param[idx]
                param[idx] = debut + diff
                haut = perte()
                param[idx] = debut - diff
                bas = perte()
                param[idx] = debut
                grad[idx] = (haut - bas) / (2 * diff)
            gradients.append(grad)
        modele.predire(signal)
        modele.actualiser(np.array([[True, False]]), np.array([[0.8]]), 0.05)
        for v, grad, u in zip(avant, gradients, (modele.entree, modele.sortie)):
            np.testing.assert_allclose((v - u) / 0.05, grad, atol=1e-8)

    def test_relecture_sortie(self):
        with TemporaryDirectory() as d, redirect_stdout(StringIO()):
            dossier = Path(d)
            executer(dossier, graines=3, soirees=35, taille=2, complet=False)
            with np.load(dossier / "principal" / "prive_2.npz", allow_pickle=False) as fichier:
                self.assertEqual(fichier["q"].shape, (3, 100, 2))
                self.assertEqual(fichier["affluence"].shape, (35, 3))
            data = json.loads((dossier / "donnees.json").read_text(encoding="utf-8"))
            self.assertEqual((data["graines"], data["soirees"]), (3, 35))
            self.assertEqual(set(data["variantes"]), {"principal"})
            self.assertTrue((dossier / "synthese.csv").is_file())
            with self.assertRaises(FileExistsError):
                executer(dossier, graines=1, soirees=10)


if __name__ == "__main__":
    unittest.main()
