"""Mechanisms, untrusted results and limits of the information structure."""

import csv
import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from farol.diagnostics import balanced, crossover, directions, majority_limit
from farol.agents import Reseaux, Tables
from farol.experience import Protocole, entrainer, proba_visite
from farol.modele import Bar
from farol.signal import evaluer_signal
from farol.incentives import minimum_losses, value_rules
from farol.experiments import executer
from reference import reference
from farol.robustness import horizon_experiment
from farol.verifier import verifier


class Mechanisms(unittest.TestCase):
    def test_mean_payoff_for_every_overlap(self):
        pay = Bar().gains()
        for e in (0, 0.01, 0.05, 0.10, 0.25, 0.50):
            q = e * (1 - e)
            previous = None
            for m in range(41):
                f = np.array([comb(m, j) * e**j * (1 - e) ** (m - j) for j in range(m + 1)])
                mass = np.convolve(f, f[::-1])
                k = np.arange(60 - m, 61 + m)
                w = mass @ (k * pay[k]) / 100
                mad = mass @ abs(k - 60)
                self.assertAlmostEqual(w, 0.6 * mass[m] - 0.015 * mad + 2 * m * q / 12000)
                if previous is not None:
                    old_w, old_mad, p = previous
                    self.assertAlmostEqual(mad - old_mad, 2 * q * p)
                    if e:
                        self.assertLess(w, old_w)
                    else:
                        self.assertAlmostEqual(w, old_w)
                previous = w, mad, mass[m]

    def test_reordering_keeps_weights_and_minimises_initial_overlap(self):
        for width in (4, 8):
            base = Reseaux([0, 2], 3, 2, width)
            alt = Reseaux([0, 2], 3, 2, width, inverse=True)
            self.assertEqual(alt.entree.size + alt.sortie.size, 6 * 3 * width)
            np.testing.assert_array_equal(base.entree[:, :, 0], alt.entree[:, :, 0])
            np.testing.assert_array_equal(np.sort(base.entree), np.sort(alt.entree))
            np.testing.assert_array_equal(base.valeurs(), alt.valeurs())
            for g, r in alt.entree.reshape(-1, 2, width):
                if width == 4:
                    self.assertAlmostEqual(g @ r, min(g @ order for order in permutations(r)))
                else:
                    self.assertTrue(np.all(np.diff(r[g.argsort()]) <= 0))
        for colors, split in [(4, False), (2, True)]:
            with self.assertRaises(ValueError):
                Reseaux([2], 2, colors, inverse=True, separe=split)

    def test_common_error_crossover_resamples_the_two_endpoints_together(self):
        row = crossover([1, 2, 4], [-3, -6, -12])
        self.assertEqual(row["inside_draws"], 5000)
        for key in ["crossing", "low", "high"]:
            self.assertAlmostEqual(row[key], 0.25)
        self.assertIsNone(crossover([0, 1], [1, 1])["crossing"])
        uncertain = crossover([1, 1], [-3, 1])
        self.assertAlmostEqual(uncertain["crossing"], 0.5)
        self.assertLess(uncertain["inside_draws"], 5000)
        self.assertIsNone(uncertain["low"])
        self.assertIsNone(uncertain["high"])

    def test_majority_threshold_includes_both_sides(self):
        k, bound = majority_limit(100, 50)
        self.assertEqual(k, 67)
        self.assertLessEqual(bound, 0.05)
        self.assertGreater(bound + 100 * comb(100, 66) / 2**100, 0.05)
        self.assertEqual(majority_limit(1, 1)[0], 2)

    def test_directions_keep_ties_and_match_seeds(self):
        fields = evaluer_signal(Bar(), np.zeros((100, 2), dtype=int), 0.05)[0]
        rows = []
        for e in (0, 1, 5, 10, 25, 50):
            for mode in ("appris", "fixe"):
                for i in range(100):
                    d = 1 if i < 67 else -1 if i < 98 else 1e-13
                    x = i + (d if mode == "appris" and e else 0)
                    rows.append(dict(pourcent=e, mode=mode, graine=i, **dict.fromkeys(fields, x)))
        np.random.default_rng(7).shuffle(rows)
        report = directions(rows)
        self.assertEqual(len(report), 50)
        self.assertEqual({(r["up"], r["down"], r["tied"]) for r in report}, {(67, 31, 2)})
        for bad in (rows[:-1], rows + [rows[0]], rows[:-1] + [rows[0]]):
            with self.assertRaises(ValueError):
                directions(bad)

    def test_penalty_changes_only_congested_rewards(self):
        for bad in (0, -0.5, True, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                Bar(penalite=bad)
        for rule in ("ambiance", "strict"):
            bar = Bar(regle=rule, penalite=0.5)
            stop = bar.cible + 1
            np.testing.assert_array_equal(bar.gains()[:stop], Bar(regle=rule).gains()[:stop])
            np.testing.assert_array_equal(bar.gains()[stop:], -0.5)
            config = Protocole(bar=bar, erreur=0.05, soirees=72)
            for x, y in zip(
                entrainer([200, 202], config, "public_2"), reference([200, 202], config, "public_2")
            ):
                np.testing.assert_array_equal(x, y)

    def test_outsider_entry_and_occupancy(self):
        pol = np.array([[1, 1]] * 36 + [[1, 0], [0, 1]] * 24 + [[0, 0]] * 16)
        main, prob = evaluer_signal(Bar(), pol, 0.05)
        half, other = evaluer_signal(Bar(penalite=0.5), pol, 0.05)
        np.testing.assert_array_equal(prob, other)
        self.assertAlmostEqual(main["gain_deviation_max"], 0)
        self.assertGreater(half["gain_deviation_max"], 0)
        # An outsider faces all visitors in the two lists. A change of penalty
        # adds 1/2 times P(K >= 60) to the value of entry.
        values = []
        for cost in (1, 0.5):
            menu = balanced(0.05, 24, cost)
            values.append(next(r["value_of_entry"] for r in menu if r["rule"] == 0))
            value, gain = value_rules(pol, penalty=cost)
            self.assertAlmostEqual(gain[-1], max(0, values[-1]))
            self.assertAlmostEqual(value[-1], 0)
        self.assertAlmostEqual(values[1] - values[0], prob[60:].sum() / 2)

    def test_extra_pair_raises_risk(self):
        for e in (0.0, 0.01, 0.05, 0.10, 0.25, 0.50):
            for m in range(40):
                b = np.array([comb(m, i) * e**i * (1 - e) ** (m - i) for i in range(m + 1)])
                extension = np.convolve(b, [1 - e, e])
                diff = (b @ b - extension @ extension) / 2
                self.assertAlmostEqual(diff, e * (1 - e) * sum(np.diff(np.r_[0, b, 0]) ** 2) / 2)
                self.assertEqual(diff > 0, e > 0)

    def test_common_flip_preserves_public_distribution(self):
        p = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
        # All customers read either the display or the opposite colour together.
        common = np.zeros(5)
        for s in (0, 1):
            for error, weight in [(0, 0.95), (1, 0.05)]:
                common[p[:, s ^ error].sum()] += weight / 2
        np.testing.assert_array_equal(common, [0, 0, 1, 0, 0])
        self.assertGreater(evaluer_signal(Bar(4, 2), p, 0.05)[0]["p_exces"], 0)

    def test_cross_colour_update(self):
        shared = Reseaux([1], 1, 2)
        separate = Reseaux([1], 1, 2, separe=True)
        np.testing.assert_array_equal(shared.entree, separate.entree)
        self.assertEqual(separate.entree.size + separate.sortie.size, 32)
        green, red = shared.entree[0, 0].copy()
        for model in (shared, separate):
            model.predire([[0]])
            model.actualiser(np.ones((1, 1)), np.array([[0.7]]), 0.05)
            self.assertAlmostEqual(model.valeurs()[0, 0, 0], 0.035)
        self.assertAlmostEqual(shared.valeurs()[0, 0, 1], 0.035 * (green @ red))
        self.assertEqual(separate.valeurs()[0, 0, 1], 0)
        previous = separate.valeurs().copy()
        separate.predire([[1]])
        separate.actualiser(np.ones((1, 1)), np.array([[-1]]), 0.05)
        self.assertEqual(separate.valeurs()[0, 0, 0], previous[0, 0, 0])

    def test_late_switch_and_reversal(self):
        # Night 1. Two visitors gain one. Night 2. Three visitors lose one.
        # With alpha=1, both visitors switch twice and end with the initial rule.
        draws = [
            (np.array([[0]]), np.array([[0.1, 0.1, 0.9]])),
            (np.array([[0]]), np.array([[0.1, 0.1, 0.1]])),
        ]
        log = {}
        cfg = Protocole(bar=Bar(3, 2), soirees=2, alpha=1)
        with patch("farol.experience.tirages", return_value=draws):
            q, _ = entrainer([1], cfg, "public_2", suivi=log)
        np.testing.assert_array_equal(log["changes"], [[2, 2, 0]])
        np.testing.assert_array_equal(log["visits"], [[2, 2, 1]])
        self.assertFalse((q > 0).any())
        for method in ("table", "reseau", "separe"):
            params = Protocole(soirees=513, erreur=0.05, methode=method)
            x, history = entrainer([13, 15], params, "public_2", suivi=log)
            y, plain = entrainer([13, 15], params, "public_2", bloc=17)
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(history, plain)
            np.testing.assert_array_equal(log["visits"].sum(1), history[13:].sum(0))

    def test_horizons_use_full_decay_and_common_test_error(self):
        # Compare short runs with a scalar reference for both training conditions.
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            horizon_experiment(out, (7, 23), (0, 6))
            with (out / "horizons.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            for row in rows:
                t, rate, seed = [int(row[k]) for k in ("nights", "training_pct", "seed")]
                cfg = Protocole(soirees=t, erreur=rate / 100)
                self.assertEqual(cfg.epsilon(t - 1), 0)
                q, counts = reference([seed], cfg, "public_2")
                with np.load(out / f"nights_{t}_{rate}.npz") as data:
                    index = (0, 6).index(seed)
                    np.testing.assert_array_equal(q[0], data["q"][index])
                    np.testing.assert_array_equal(counts[:, 0], data["affluence"][:, index])
                stats, _ = evaluer_signal(cfg.bar, q[0] > 0, 0.05)
                self.assertAlmostEqual(float(row["p_exces"]), stats["p_exces"])


class Validation(unittest.TestCase):
    def test_prediction_state_and_indices(self):
        for learner in [Tables(1, 1, 2), Reseaux([1], 1, 2), Reseaux([1], 1, 2, separe=True)]:
            for obs in ([[-1]], [[2]], [[0.5]], [[True]], [[0, 1]]):
                with self.assertRaises(ValueError):
                    learner.predire(obs)
            obs = np.array([[0]])
            estimate = learner.predire(obs)
            obs[0, 0] = 1
            estimate[0, 0] = 4
            learner.actualiser(np.ones((1, 1)), np.ones((1, 1)), 0.05)
            self.assertAlmostEqual(learner.valeurs()[0, 0, 0], 0.05)
            with self.assertRaises(RuntimeError):
                learner.actualiser(np.ones((1, 1)), np.ones((1, 1)), 0.05)
        with self.assertRaises(ValueError):
            proba_visite(np.array([np.nan]), 0.3)
        self.assertEqual(minimum_losses(np.array([1], np.uint8), np.array([0], np.uint8)), 1)

    def test_damaged_measures_and_paths(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp)
            executer(path, graines=2, soirees=12)
            verifier(path)
            for name, field in (
                ("essais", "gain_deviation_max"),
                ("lecture", "dispersion"),
                ("essais", "ecart_frequences"),
                ("synthese", "moyenne"),
                ("synthese_lecture", "p_exces"),
            ):
                file = path / (name + ".csv")
                saved = file.read_bytes()
                with file.open(encoding="utf-8", newline="") as stream:
                    data = list(csv.reader(stream))
                data[1][data[0].index(field)] = "999"
                with file.open("w", encoding="utf-8", newline="") as stream:
                    csv.writer(stream).writerows(data)
                with self.assertRaises(ArithmeticError):
                    verifier(path)
                file.write_bytes(saved)
            file = path / "principal/public_2.npz"
            with np.load(file) as z:
                arrays = dict(z)
            arrays["affluence"][1, 0] += 1
            np.savez(file, **arrays)
            with self.assertRaises(ArithmeticError):
                verifier(path)
