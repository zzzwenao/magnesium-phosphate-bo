# Bayesian Optimization for MP5–H₃PO₄–NaOH Ternary Formulation

Code for the closed-loop, data-driven optimization of magnesium-phosphate
formulations for intestinal NH₄⁺ (ammonium) sequestration.

The workflow explores the **MP5–H₃PO₄–NaOH** ternary precursor space to identify
formulations with high NH₄⁺-sequestrating capacity under ionic interference,
using a two-stage recommendation loop.

## Repository structure

```
magnesium-phosphate-bo/
├── iteration1.py        # Round 1 recommender (heuristic prescreening)
├── iteration2.py        # Round 2 recommender (Bayesian optimization)
├── data/
│   ├── iteration1.csv   # Input: measured formulations available before round 1
│   └── iteration2.csv   # Input: measured formulations available before round 2
├── requirements.txt     # Pinned dependencies (tested, Python >= 3.11)
├── LICENSE
└── README.md
```

Running each script writes its recommended batch to
`data/iteration1_selected.csv` and `data/iteration2_selected.csv`, respectively.

## Requirements and Installation

The code is tested with **Python 3.11**. You can use the steps below to install
all requirements and run the code.

1. **Install Miniconda:**
   Download the Miniconda installer and install it following the official
   instructions for your operating system:
   - Windows: https://docs.conda.io/projects/conda/en/stable/user-guide/install/windows.html
   - macOS: https://docs.conda.io/projects/conda/en/stable/user-guide/install/macos.html
   - Linux: https://docs.conda.io/projects/conda/en/stable/user-guide/install/linux.html

2. **Open a terminal:**
   Windows, macOS, and Linux each provide their own terminal application; use
   whichever you prefer.

3. **Download this repository and enter the directory:**
   Use the Download button on this page (or `git clone`) to obtain the
   repository, then enter it:

   ```bash
   cd magnesium-phosphate-bo/
   ```

4. **Create an environment and install dependencies:**

   ```bash
   conda create -n mpbo python=3.11 -y
   conda activate mpbo
   pip install -r requirements.txt
   ```

   (Or, without conda: `python -m venv venv` → activate it → `pip install -r requirements.txt`.)

5. **Finished:**
   You are now ready to run the code.

(Typical install time: < 5 min)

## Usage

Make sure the input data files are in `data/` (`iteration1.csv`, `iteration2.csv`;
see the Data dictionary below), then run each round:

- **Round 1 — heuristic prescreening** (Expected Improvement + hard neighborhood masking):
  ```bash
  python iteration1.py     # -> writes data/iteration1_selected.csv
  ```
- **Round 2 — Bayesian optimization** (Expected Improvement + local penalization):
  ```bash
  python iteration2.py     # -> writes data/iteration2_selected.csv
  ```

Each script trains a Gaussian-process surrogate on the available measurements,
scores all candidate formulations on an integer ternary grid, and greedily
selects a batch of `BATCH_SIZE` (default 10) formulations to synthesize and
measure next.

**Expected output.** Each script saves ten new formulations in its
`data/iteration*_selected.csv` file. The `order` column records the selection
sequence. The first selection in round 1 appears in the log as follows.

```
Selected 1/10: MP5=24%, H3PO4=20%, NaOH=56% (EI=0.124711)
```

In the final console summary, `Recommended next experiment` identifies the
formulation with the highest registered target, including the training data.
In round 1 it shows 20/20/60, an initial formulation. Use the selected CSV
files to identify the new recommendations.

(Typical run time: < 5 s per script.)

## Method overview

The precursor formulation is a ternary mixture of **MP5** (Mg₃(PO₄)₂·5H₂O),
**H₃PO₄**, and **NaOH**, with the total molar amount of Mg/P/Na fixed at 10 mmol.
On an integer mole-fraction grid this gives 5151 candidate formulations. Starting
from an initial set of 21 evenly distributed formulations, formulations are
recommended over two successive rounds:

| Script          | Round | Strategy in the manuscript | Batch selection mechanism                        |
| --------------- | ----- | -------------------------- | ------------------------------------------------ |
| `iteration1.py` | 1     | Heuristic prescreening     | Expected Improvement + hard neighborhood masking |
| `iteration2.py` | 2     | Bayesian optimization      | Expected Improvement + local penalization        |

Both scripts share the same surrogate model:

- **Model:** Gaussian-process regression (`scikit-learn`), kernel
  `ConstantKernel × Matérn(ν=1.5) + WhiteKernel`, with `normalize_y=True`.
- **Acquisition:** Expected Improvement (`bayesian-optimization`).
- **Batch diversity:** `iteration1.py` masks a Chebyshev neighborhood around each
  chosen point (`HARD_MASK_RADIUS`); `iteration2.py` applies a local-penalization
  factor (fixed Lipschitz estimate) to discourage near-duplicate selections.

For exact reproduction, both scripts use the maximum of `gp.y_train_` as the
EI reference value. The second script uses this value for `M_fixed` as well.
With `normalize_y=True` in scikit-learn 1.7.2, the training targets in
`gp.y_train_` are standardized, while `gp.predict` returns predictions on the
original response scale.

## Data dictionary

Each input row contains a composition and its round-specific modeling target.

- `data/iteration1.csv` includes only the 12 initial formulations that yielded
  a precipitate. The target is the sum of the two measured capacities (N + Nᵢ).
- `data/iteration2.csv` contains all 21 initial formulations and the ten selected
  in round 1. The target is Nᵢ alone. The nine initial formulations that yielded
  no precipitate were assigned zero for modeling. These nine zeros are imputed.

N denotes NH₄⁺ sequestration capacity in 10 mM NH₄Cl alone. Nᵢ denotes
capacity under ionic interference in 10 mM NH₄Cl with 100 mM KCl and 100 mM
NaCl. Both capacities are expressed in mmol/g.

| Column  | Description                                                                                                      |
| ------- | ---------------------------------------------------------------------------------------------------------------- |
| `MP5`   | MP5 (Mg₃(PO₄)₂·5H₂O) content in the precursor, mole fraction (%)                                                 |
| `H3PO4` | H₃PO₄ content in the precursor, mole fraction (%)                                                                |
| `NaOH`  | NaOH content in the precursor, mole fraction (%)                                                                 |
| `liqN`  | Modeling target (mmol/g) for the current round, N + Nᵢ in round 1 and Nᵢ in round 2 |

Notes:

- The `MP5` column corresponds to the
  **Mg axis** of the ternary diagram in the manuscript, where it is written as
  "Mg (MP5)" (MP5 = Mg₃(PO₄)₂·5H₂O is the Mg²⁺-contributing precursor).

Output files (`data/*_selected.csv`) contain the recommended next batch:

| Column      | Description                                                              |
| ----------- | ------------------------------------------------------------------------ |
| `order`     | Selection order within the batch                                         |
| `MP5`       | Recommended MP5 mole fraction (%)                                        |
| `H3PO4`     | Recommended H₃PO₄ mole fraction (%)                                      |
| `NaOH`      | Recommended NaOH mole fraction (%)                                       |
| `pred_liqN` | Surrogate (GP) predicted `liqN` for the recommended formulation (mmol/g) |
| `EI`        | Expected Improvement acquisition score for the formulation               |

