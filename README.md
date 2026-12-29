# Who gets a turn at El Farol?

Dogukan YENER, Nicolas AÏT AMROUCHE and Antoine PACCHIONI  
M2 DS2E · Université de Strasbourg · 2026–2027

We compare two groups of 100 customers. One learns with a reliable signal.
The other sometimes misreads it. We then test both groups at the same error
rate and ask who gets to visit the bar and who earns more.

## Run the study

Open a terminal in the folder containing this file. We used Python 3.12.
With uv, one command installs the dependencies in an isolated environment
and runs the study.

    uv run --isolated --no-project --python 3.12 --with-requirements requirements.txt python reproduce.py

Alternatively, in a Python 3.11–3.13 environment, run

    python -m pip install -r requirements.txt
    python reproduce.py

The program runs 55 tests before training. The 3,200 runs use fixed random
seeds. No external data or GPU is needed. To repeat the study, add
`--out second_run` to the command above. The output folder must be new or empty.

## Read the results

- `results/figures/` contains Figures 1–4 under the names
  `clients.png`, `apprentissage.png`, `affluence.png` and `risque.png`, respectively.
- `results/tables/` contains the six CSV files for Tables 5–9.
  Table 8a is `table_8.csv` and Table 8b is `table_8b.csv`.
  Tables 1–4 describe the model and experimental design.

For a quick check, add `--example` to the run command. It prints the counts
in Figure 1 without writing files. Of the 100 customers, 36 visit on either
colour, 24 on green alone, 24 on red alone and 16 on neither.

To keep the underlying data, add `--details --out detailed_run`.
The folders `resultats/` and `confirmation/` hold the main and repeat samples.
The individual comparisons are in `incentives/pairs.csv`. The cost, network
and duration checks are in `robustness/`. Each row in the main comparison
matches the same random seed across training conditions.

## Code

The model and learning rules are in `farol/modele.py` and `farol/agents.py`.
Table 3 lists the main methods. `farol/experiments.py` runs the main study
and its replication. `farol/verifier.py` checks the resulting probabilities
by counting reading errors independently. To run only the tests, use
`python -m unittest discover -s tests -q` in the Python environment.
