"""Regression tests for the experiment, analysis and data boundaries."""

import csv
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from farol.diagnostics import balanced
from farol.agents import Reseaux
from farol.experience import Protocole, entrainer, par_lots, proba_visite, tirages
from farol.mesures import intervalle_apparie, loi_independante
from farol.modele import Bar
from farol.signal import evaluer_signal
from farol.incentives import conditional_values, value_rules
from farol.experiments import executer
from farol.verifier import check_arrays, mixte, verifier


class Protocol(unittest.TestCase):
    def test_epsilon_and_ties(self):
        q = np.array([-1.0, 0.0, 1.0])
        for epsilon, expected in [(0, [0, 0.5, 1]), (1, [0.5, 0.5, 0.5]), (0.3, [0.15, 0.5, 0.85])]:
            np.testing.assert_array_equal(proba_visite(q, epsilon), expected)
        p = Protocole(soirees=5, exploration=1)
        self.assertEqual([p.epsilon(t) for t in range(5)], [1, 0.5625, 0.25, 0.0625, 0])
        for t in (-1, 5):
            with self.assertRaises(ValueError):
                p.epsilon(t)

    def test_identical_rules_and_endpoint_payoffs(self):
        for e in (0, 0.05, 0.5):
            for go in (False, True):
                pol = np.full((100, 2), go)
                m, law = evaluer_signal(Bar(), pol, e)
                self.assertEqual(law[100 if go else 0], 1)
                self.assertEqual(m["gain_moyen"], -1 if go else 0)
                self.assertAlmostEqual(m["gain_deviation_max"], 1 if go else 1 / 60)
                _, pay = Bar().regler(pol[:, 0])
                np.testing.assert_array_equal(pay, -1 if go else 0)

    def test_bayes_a_clairvoyant_player_would_earn_more(self):
        # Both opponents visit only on perceived green. The third stays home.
        # E[entry | true G] = -5/32, E[entry | true R] = 19/32.
        pol = np.array([[1, 0], [1, 0], [0, 0]])
        v = conditional_values(np.array([1, 2, 0, 0]), 0, 0.25, target=2)
        np.testing.assert_array_equal(v, [1 / 32, 13 / 32])
        _, gain = value_rules(pol, 0.25, target=2)
        self.assertEqual(gain[2], 7 / 32)
        self.assertLess(gain[2], 19 / 64)
        # Reconstruct the private readings from the two independent streams.
        gen = Protocole(soirees=7, erreur=0.25)
        actual = np.stack([s for s, _ in tirages([9], gen, "public_2", bloc=3)])[:, 0]
        display = np.random.default_rng([9, 20]).random((7, 1)) >= 0.5
        errors = np.random.default_rng([9, 40]).random((7, 100)) < 0.25
        np.testing.assert_array_equal(actual, display != errors)

    def test_checkpoint_does_not_change_training(self):
        for learner in ("table", "reseau"):
            p = Protocole(bar=Bar(7, 4), soirees=509, erreur=0.05, methode=learner)
            q, h, old = par_lots([3, 5, 8], p, "public_2", 2)
            a, b = entrainer([3, 5, 8], p, "public_2", bloc=20)
            np.testing.assert_array_equal(h, b)
            np.testing.assert_array_equal(q, a)
            # Replay nine steps with the original 509-night schedule.
            with patch.object(Protocole, "epsilon", p.epsilon):
                short, _ = entrainer([3, 5, 8], replace(p, soirees=9), "public_2")
            np.testing.assert_array_equal(old, short > 0)

    def test_neural_gradient_active_and_inactive_units(self):
        nn = Reseaux([0], 1, 2)
        self.assertEqual(nn.entree.size + nn.sortie.size, 24)
        np.testing.assert_allclose(np.linalg.norm(nn.entree, axis=-1), 1)
        np.testing.assert_array_equal(nn.valeurs(), 0.0)
        nn.entree[0, 0, 0] = [-0.4, 0.3, -0.2, 0.1, 0.7, 0.5, -0.4, 0.2]
        nn.sortie[0, 0] = np.linspace(-0.4, 0.3, 8)
        row = nn.entree[0, 0, 0].copy()
        out = nn.sortie[0, 0].copy()

        def loss(w):
            return 0.5 * (np.dot(np.maximum(0, w[:8]), w[8:]) + 0.65) ** 2

        w = np.r_[row, out]
        eps = 1e-6
        grad = np.array([(loss(w + d) - loss(w - d)) / (2 * eps) for d in eps * np.eye(16)])
        alt = nn.entree[0, 0, 1].copy()
        nn.predire(np.zeros((1, 1), int))
        nn.actualiser(np.ones((1, 1), bool), np.array([[-0.65]]), 0.05)
        actual = np.r_[nn.entree[0, 0, 0], nn.sortie[0, 0]]
        np.testing.assert_allclose((w - actual) / 0.05, grad, atol=1e-9, rtol=0)
        np.testing.assert_array_equal(alt, nn.entree[0, 0, 1])

    def test_invalid_inputs(self):
        for kwargs in (dict(soirees=2.2), dict(erreur=np.nan), dict(exploration=True)):
            with self.assertRaises(ValueError):
                Protocole(**kwargs)
        for seeds in ([1.2], [-1], [True], [], [2, 2]):
            with self.assertRaises(ValueError):
                entrainer(seeds, Protocole(soirees=3), "aucun")
        for data in ([], [1, np.nan], [[1], [2]]):
            with self.assertRaises(ValueError):
                intervalle_apparie(data)
        with self.assertRaises(ValueError):
            loi_independante([1.1])

    def test_corrupted_archive(self):
        q = np.zeros((2, 100, 1))
        h = np.zeros((6, 2), int)
        old = q > 0
        check_arrays(q, h, old, 2, 6, 1)
        for bad, course in [
            (q.repeat(3, axis=2), h),
            (q, np.full_like(h, -1)),
            (q, np.full(h.shape, np.nan)),
        ]:
            with self.assertRaises(ValueError):
                check_arrays(bad, course, old, 2, 6, 1)
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            path = Path(temp)
            executer(path, graines=2, soirees=7, complet=False)
            verifier(path)
            file = path / "essais.csv"
            with file.open() as f:
                rows = list(csv.reader(f))
            rows[2][2] = "-1"  # would otherwise select the last row in NumPy
            with file.open("w", newline="") as f:
                csv.writer(f).writerows(rows)
            with self.assertRaises(ValueError):
                verifier(path)

    def test_balanced_lists_and_mixed_equilibrium(self):
        for m in (0, 1, 24, 40):
            for e in (0.05, 0.5):
                rows = balanced(e, m)
                self.assertEqual(sum(r["people"] for r in rows), 200)
                pol = np.array([[1, 1]] * (60 - m) + [[1, 0], [0, 1]] * m + [[0, 0]] * (40 - m))
                v = evaluer_signal(Bar(), pol, e)[0]
                self.assertEqual(
                    min(r["margin"] for r in rows) >= -1e-12, v["gain_deviation_max"] < 1e-12
                )
        p, pk = mixte()

        # Distribution of opponents from Bernoulli sums instead of binomial coefficients.
        def gain(x):
            return loi_independante([x] * 99) @ Bar().gains()[1:]

        self.assertGreater(gain(p - 1e-6), 0)
        self.assertLess(gain(p + 1e-6), 0)
        self.assertAlmostEqual(pk, loi_independante([p] * 100)[60])
