import numpy as np
import pandas as pd
import warnings
from bayes_opt import BayesianOptimization
from bayes_opt import acquisition
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm

warnings.filterwarnings("ignore")

# ================== CONFIGURATION ==================
BATCH_SIZE = 10
RANDOM_SEED = 42
DATASET_PATH = './data/iteration1.csv'
OUTPUT_PATH = './data/iteration1_selected.csv'   # Selected batch is saved here
FEATURE_COLS = ['MP5', 'H3PO4', 'NaOH']
TARGET_COLS = ['liqN']
EI_XI = 0.5              # Exploration strength for Expected Improvement
GP_MATERN_NU = 1.5       # Smoothness parameter for Matern kernel
HARD_MASK_RADIUS = 4     # Hard neighborhood mask radius (Chebyshev on MP5/H3PO4)

# ================== PIPELINE FUNCTIONS ==================

def load_data(dataset_path):
    np.random.seed(RANDOM_SEED)
    dataset = pd.read_csv(dataset_path)
    data_matrix = dataset[FEATURE_COLS].copy()
    measured_response = pd.to_numeric(dataset[TARGET_COLS[0]], errors='coerce')
    measured_response = pd.Series(measured_response, name=TARGET_COLS[0])
    print(f"Loaded dataset from {dataset_path}")
    print(f"Training data: {len(data_matrix)} experiments")
    print(f"Features: {FEATURE_COLS}")
    print(f"Target range: {np.nanmin(measured_response):.4f} - {np.nanmax(measured_response):.4f}")
    virtual_space = generate_integer_grid()
    print(f"Virtual space candidates: {len(virtual_space)}")
    return dataset, data_matrix, measured_response, virtual_space


def train_surrogate(data_matrix, measured_response):
    scaler = StandardScaler()
    X_numeric = data_matrix.apply(pd.to_numeric, errors='coerce')
    X_scaled = scaler.fit_transform(X_numeric.values)
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(nu=GP_MATERN_NU) + WhiteKernel(noise_level=1.0)
    gp = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=10,
        random_state=RANDOM_SEED
    )
    gp.fit(X_scaled, measured_response.values)
    print("Surrogate GP trained on dataset.")
    return gp, scaler


def make_objective(gp, scaler):
    def objective(MP5, H3PO4, NaOH):
        mp5_i = float(round(MP5))
        h3_i = float(round(H3PO4))
        naoh_i = float(round(100.0 - mp5_i - h3_i))
        x = np.array([[mp5_i, h3_i, naoh_i]])
        x_scaled = scaler.transform(x)
        return float(gp.predict(x_scaled)[0])
    return objective


def warm_start(optimizer, data_matrix, measured_response):
    for (_, row), yval in zip(data_matrix.iterrows(), measured_response.values):
        params = {FEATURE_COLS[0]: float(row[FEATURE_COLS[0]]),
                  FEATURE_COLS[1]: float(row[FEATURE_COLS[1]]),
                  FEATURE_COLS[2]: float(row[FEATURE_COLS[2]])}
        optimizer.register(params=params, target=float(yval))


def save_selected_batch(selected, gp, scaler, output_path):
    """Save the selected batch (composition + predicted target + EI) to CSV."""
    rows = []
    for order, (comp, idx, ei) in enumerate(selected, start=1):
        mp5_i, h3_i, naoh_i = comp
        x_scaled = scaler.transform(np.array([[mp5_i, h3_i, naoh_i]]))
        pred = float(gp.predict(x_scaled)[0])
        rows.append({
            'order': order,
            FEATURE_COLS[0]: mp5_i,
            FEATURE_COLS[1]: h3_i,
            FEATURE_COLS[2]: naoh_i,
            f'pred_{TARGET_COLS[0]}': pred,
            'EI': ei,
        })
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Selected batch saved to {output_path} ({len(df)} candidates).")
    return output_path

# ================== GRID GENERATION AND EVALUATION ==================

def generate_integer_grid():
    """Generate all integer combinations with MP5+H3PO4+NaOH=100, each in [0,100]."""
    rows = []
    for mp5 in range(0, 101):
        for h3 in range(0, 101):
            naoh = 100 - mp5 - h3
            if naoh < 0:
                continue
            rows.append([mp5, h3, naoh])
    df = pd.DataFrame(rows, columns=FEATURE_COLS)
    return df.drop_duplicates().sort_values(by=FEATURE_COLS).reset_index(drop=True)


def prune_vs_duplicates(virtual_space_df, dataset_df):
    existing = set(tuple(x) for x in dataset_df[FEATURE_COLS].values)
    mask = virtual_space_df.apply(
        lambda r: (r[FEATURE_COLS[0]], r[FEATURE_COLS[1]], r[FEATURE_COLS[2]]) in existing, axis=1)
    return virtual_space_df.loc[~mask].reset_index(drop=True)


def evaluate_ei_on_grid(gp, scaler, grid_df, xi=EI_XI):
    """Compute Expected Improvement on the integer grid."""
    X = grid_df[FEATURE_COLS].values.astype(float)
    X_scaled = scaler.transform(X)
    mu, sigma = gp.predict(X_scaled, return_std=True)
    mu = mu.astype(float)
    sigma = sigma.astype(float)
    f_best = float(np.max(gp.y_train_))
    with np.errstate(divide='ignore', invalid='ignore'):
        imp = mu - f_best - xi
        Z = imp / sigma
        ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
        ei[sigma == 0.0] = 0.0
    best_idx = int(np.nanargmax(ei)) if len(ei) else -1
    return ei, best_idx


def _mask_neighborhood(df, center_mp5, center_h3, radius):
    """Remove rows within Chebyshev distance <= radius around (MP5,H3PO4)."""
    m = df[FEATURE_COLS[0]].sub(center_mp5).abs() <= radius
    h = df[FEATURE_COLS[1]].sub(center_h3).abs() <= radius
    mask = m & h
    removed = int(mask.sum())
    return df.loc[~mask].reset_index(drop=True), removed


def human_loop_grid(optimizer, virtual_space, gp, scaler, batch_size=BATCH_SIZE, objective_fn=None):
    """Greedy batch selection with EI and hard neighborhood masking."""
    vs = virtual_space.copy()
    selected = []
    for b in range(batch_size):
        if len(vs) == 0:
            break
        xi = optimizer.acquisition_function.xi if hasattr(optimizer.acquisition_function, 'xi') else EI_XI
        ei_vals, idx = evaluate_ei_on_grid(gp, scaler, vs, xi=xi)
        comp = vs.loc[idx, FEATURE_COLS].values.astype(float)
        mp5_i, h3_i, naoh_i = comp
        print(f"Selected {b+1}/{batch_size}: MP5={mp5_i:.0f}%, H3PO4={h3_i:.0f}%, NaOH={naoh_i:.0f}% (EI={ei_vals[idx]:.6f})")
        if objective_fn is not None:
            strength = float(objective_fn(mp5_i, h3_i, naoh_i))
        else:
            x = np.array([[mp5_i, h3_i, naoh_i]])
            x_scaled = scaler.transform(x)
            strength = float(gp.predict(x_scaled)[0])
        optimizer.register(params={'MP5': mp5_i, 'H3PO4': h3_i, 'NaOH': naoh_i}, target=strength)
        selected.append(([mp5_i, h3_i, naoh_i], int(idx), float(ei_vals[idx])))
        vs, removed = _mask_neighborhood(vs, mp5_i, h3_i, HARD_MASK_RADIUS)
        if removed > 0:
            print(f"Masked {removed} neighbors within radius {HARD_MASK_RADIUS} around ({mp5_i:.0f},{h3_i:.0f}).")
    return selected


def run_bo():
    dataset, data_matrix, measured_response, virtual_space = load_data(DATASET_PATH)
    gp, scaler = train_surrogate(data_matrix, measured_response)
    pbounds = {c: (float(virtual_space[c].min()), float(virtual_space[c].max())) for c in FEATURE_COLS}
    objective = make_objective(gp, scaler)
    acq_fn = acquisition.ExpectedImprovement(xi=EI_XI)
    optimizer = BayesianOptimization(
        f=objective,
        pbounds=pbounds,
        acquisition_function=acq_fn,
        random_state=RANDOM_SEED,
        verbose=2,
    )
    warm_start(optimizer, data_matrix, measured_response)
    print("Starting Bayesian Optimization (grid-evaluation mode)...")
    virtual_space = prune_vs_duplicates(virtual_space, pd.concat([data_matrix, measured_response.rename(TARGET_COLS[0])], axis=1))
    selected = human_loop_grid(optimizer, virtual_space, gp, scaler, batch_size=BATCH_SIZE, objective_fn=objective)
    save_selected_batch(selected, gp, scaler, OUTPUT_PATH)
    best = optimizer.max
    best_params = best['params']
    best_target = best['target']
    print("\nOptimization completed!")
    print(f"Best predicted target ({TARGET_COLS[0]}): {best_target:.4f}")
    print(f"Recommended next experiment: MP5={best_params['MP5']:.2f}%, H3PO4={best_params['H3PO4']:.2f}%, NaOH={best_params['NaOH']:.2f}%)")
    print(f"Sum check: {best_params['MP5'] + best_params['H3PO4'] + best_params['NaOH']:.2f}%")
    return optimizer, pbounds


if __name__ == '__main__':
    optimizer, pbounds = run_bo()
