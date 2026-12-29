"""Reproduce the tables and figures in Who gets a turn at El Farol?"""

import argparse
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True


def example():
    """Trace the two lists in Figure 1 from one seed without writing any files."""
    import numpy as np

    from farol.experience import Protocole, entrainer
    from farol.signal import evaluer_signal
    from farol.verifier import controler

    config = Protocole()
    values, _ = entrainer([0], config, "public_2")
    policy = values[0] > 0
    codes = policy.astype(int) @ np.array([1, 2])
    print("Seed 0. Attendance on green and red:", *policy.sum(axis=0))
    print("Never / green only / red only / always:", *np.bincount(codes, minlength=4))
    print("People with access:", int(policy.any(axis=1).sum()))
    for error in (0.0, 0.05):
        m, _ = evaluer_signal(config.bar, policy, error)
        controler(policy, error, False, m)
        print(
            f"Test error {error:.0%} | P(K > 60) {m['p_exces']:.2%} | "
            f"max unilateral gain {m['gain_deviation_max']:.6f}"
        )


def study(root, with_figures):
    from farol import diagnostics, experiments, incentives, paper_tables, robustness, verifier

    if with_figures:
        from farol import figures

    experiments.executer(root / "resultats")
    verifier.verifier(root / "resultats")
    experiments.confirmer(root / "confirmation")
    incentives.run(root, root / "incentives")
    diagnostics.mechanism(root)
    robustness.run(root)
    paper_tables.export(root)
    if with_figures:
        figures.export(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"), help="New or empty output folder.")
    parser.add_argument("--example", action="store_true", help="Show the example in Figure 1 only.")
    parser.add_argument("--details", action="store_true", help="Keep the underlying runs and checks.")
    parser.add_argument("--no-figures", action="store_true", help="Skip plots. Only NumPy is needed.")
    args = parser.parse_args()
    if args.example:
        example()
        return

    out = args.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Choose an empty directory or a new path with --out.")

    tests = Path(__file__).resolve().parent / "tests"
    suite = unittest.defaultTestLoader.discover(str(tests))
    if not suite.countTestCases() or not unittest.TextTestRunner(verbosity=0).run(suite).wasSuccessful():
        raise SystemExit("Check the tests before running the simulations.")

    out.mkdir(parents=True, exist_ok=True)
    if args.details:
        study(out, not args.no_figures)
    else:
        with TemporaryDirectory(dir=out) as work:
            root = Path(work)
            study(root, not args.no_figures)
            for name in ("tables", "figures"):
                if (root / name).is_dir():
                    shutil.move(root / name, out / name)

    print(f"Completed all 3,200 training runs. Tables 5 to 9 are in {out / 'tables'}.")


if __name__ == "__main__":
    main()
