"""Small examples with independently enumerated information sets and actions."""

import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from farol.modele import Bar
from farol.signal import evaluer_signal
from farol.incentives import (
    compare_customers,
    participation_changes,
    read_values,
    value_rules,
)


def expected_values(policy, e):
    """Enumerate both displays and each possible reading vector for four people."""
    n = len(policy)
    values = np.zeros(n)
    for display in (0, 1):
        for reads in itertools.product((0, 1), repeat=n):
            m = sum(s != display for s in reads)
            weight = 0.5 * e**m * (1 - e) ** (n - m)
            decisions = policy[np.arange(n), list(reads)]
            count = int(decisions.sum())
            values += weight * decisions * (count / 2 if count <= 2 else -1)
    return values


class IndividualTests(unittest.TestCase):
    def test_all_four_rules_and_expected_payoffs(self):
        for pol in (
            np.array([[0, 0], [1, 0], [0, 1], [1, 1]]),
            np.array([[0, 1], [0, 1], [1, 0], [0, 0]]),
        ):
            for e in (0, 0.05, 0.25, 0.50):
                v, g = value_rules(pol, e, 2)
                baseline = expected_values(pol, e)
                np.testing.assert_allclose(v, baseline, atol=1e-14)
                for i in range(len(pol)):
                    candidates = []
                    for action in itertools.product((0, 1), repeat=2):
                        variant = pol.copy()
                        variant[i] = action
                        candidates.append(expected_values(variant, e)[i])
                    self.assertAlmostEqual(g[i], max(candidates) - baseline[i])

    def test_full_size_cross_check(self):
        rng = np.random.default_rng(108)
        for e in (0, 0.01, 0.05, 0.10, 0.25, 0.50):
            for prob in (0.4, 0.58, 0.63, 0.85):
                policy = rng.random((100, 2)) < prob
                u, g = value_rules(policy, e)
                result, _ = evaluer_signal(Bar(), policy, e)
                self.assertAlmostEqual(u.mean(), result["gain_moyen"], places=11)
                self.assertAlmostEqual(g.max(), result["gain_deviation_max"], places=11)

    def test_same_menu_after_permutation_and_colour_swap(self):
        rng = np.random.default_rng(109)
        pol = rng.random((100, 2)) < 0.61
        ind = rng.permutation(100)
        for old, new in zip(value_rules(pol), value_rules(pol[ind, ::-1])):
            np.testing.assert_allclose(old[ind], new, atol=1e-14)

    def test_no_loss_if_policy_is_identical(self):
        v = np.array([-0.3, 0.4, 0.0, 1.0])
        comparison = compare_customers(v, v.copy())
        self.assertEqual(comparison["unchanged"], 4)
        self.assertEqual(comparison["pareto"], 0)

    def test_winners_losers_and_bound(self):
        a = np.array([0.50, 0.50, 0.50, 0.0])
        b = np.array([0.90, 0.0, 0.0, 0.80])
        d = compare_customers(a, b)
        self.assertEqual((d["better_off"], d["worse_off"], d["unchanged"]), (2, 2, 0))
        self.assertEqual((d["pareto"], d["fewer_positive"]), (0, 1))
        for perm in itertools.permutations(b):
            diff = compare_customers(a, np.array(perm))
            self.assertGreaterEqual(diff["worse_off"], 1)
            self.assertEqual(diff["fewer_positive"], 1)
        self.assertEqual(compare_customers(a, a + [0.1, 0, 0, 0])["pareto"], 1)

    def test_minimum_losses_against_exhaustive_rematching(self):
        rng = np.random.default_rng(413)
        for _ in range(40):
            a, b = rng.integers(-2, 4, size=(2, 5)) / 5
            oracle = min(
                sum(y - x < -1e-12 for x, y in zip(a, perm)) for perm in itertools.permutations(b)
            )
            self.assertEqual(compare_customers(a, b)["minimum_losers"], oracle)
        a = np.array([0.3, 0.7, 0.9])
        b = np.array([0.2, 0.5, 1.0])
        self.assertEqual(compare_customers(a, b)["minimum_losers"], 1)
        self.assertEqual(compare_customers(a, a - 1e-14)["minimum_losers"], 0)

    def test_net_access_can_hide_turnover(self):
        clear = np.array([[1, 0], [1, 1], [0, 0], [0, 1]], dtype=bool)
        noisy = np.array([[0, 0], [0, 1], [1, 0], [0, 0]], dtype=bool)
        before = np.array([0.5, 0.9, 0.0, -0.2])
        after = np.array([0.0, 0.4, 0.3, 0.0])
        changes = participation_changes(clear, noisy, before, after)
        # One of two people who stop attending avoids a negative reward.
        self.assertEqual(
            changes,
            {"stop_visiting": 2, "start_visiting": 1, "lose_and_stop": 1, "lose_and_continue": 1},
        )

    def test_protect_against_invalid_data(self):
        for pol, e in [
            (np.ones((4, 3)), 0.1),
            (np.full((4, 2), 2), 0.1),
            (np.ones((4, 2)), 0.51),
            (np.ones((4, 2)), float("nan")),
        ]:
            with self.assertRaises(ValueError):
                value_rules(pol, e, target=2)
        with self.assertRaises(ValueError):
            compare_customers(np.zeros(4), np.zeros(3))
        with TemporaryDirectory() as d:
            fn = Path(d) / "data.npz"
            np.savez(fn, q=np.full((100, 100, 2), np.nan))
            with self.assertRaises(ValueError):
                read_values(fn, "q")


if __name__ == "__main__":
    unittest.main()
