import numpy as np
import pandas as pd
import warnings
from bayes_opt import BayesianOptimization
from bayes_opt import acquisition
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
from scipy.special import erfc
from scipy.stats import norm

warnings.filterwarnings("ignore")

# ================== CONFIGURATION ==================
BATCH_SIZE = 10
RANDOM_SEED = 42
DATASET_PATH = './data/iteration2.csv'
OUTPUT_PATH = './data/iteration2_selected.csv'   # Selected batch is saved here
FEATURE_COLS = ['MP5', 'H3PO4', 'NaOH']
TARGET_COLS = ['liqN']
EI_XI = 0.05             # Exploration strength for Expected Improvement
GP_MATERN_NU = 1.5       # Smoothness parameter for Matern kernel
SMALL_SIGMA = 1e-12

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

# ================== LOCAL PENALIZATION (fixed M) ==================

def estimate_gp_mean_lipschitz_on_grid(gp, scaler, grid_df):
    """Estimate Lipschitz constant L of GP posterior mean over scaled-X grid."""
    X = grid_df[FEATURE_COLS].values.astype(float)
    X_scaled = scaler.transform(X)
    mu = gp.predict(X_scaled).astype(float)

    def key(arr):
        return (int(arr[0]), int(arr[1]), int(arr[2]))
    idx_map = {key(row): i for i, row in enumerate(X)}

    def neighbor_index(i, d_mp5, d_h3):
        mp5, h3, _ = X[i]
        mp5n, h3n = mp5 + d_mp5, h3 + d_h3
        naohn = 100.0 - mp5n - h3n
        return idx_map.get((int(mp5n), int(h3n), int(naohn)), None)

    L = 0.0
    for i in range(len(X)):
        for dmp5, dh3 in ((1, 0), (0, 1)):
            j = neighbor_index(i, dmp5, dh3)
            if j is None:
                continue
            dx = X_scaled[j] - X_scaled[i]
            dist = float(np.linalg.norm(dx))
            if dist <= 0:
                continue
            slope = abs(mu[j] - mu[i]) / dist
            if slope > L:
                L = float(slope)
    if not np.isfinite(L) or L <= 0:
        print("Lipschitz constant L is NaN or <= 0. Using heuristic fallback.")
        try:
            k = gp.kernel_.k1.k2  # Matern part
            sigma_f = float(np.sqrt(gp.kernel_.k1.constant_value))
            ls = np.atleast_1d(k.length_scale)
            L = float(np.sqrt(3.0) * sigma_f / max(1e-9, float(np.min(ls))))
        except Exception:
            L = 1.0
    return L


def _vector_local_penalizer_phi_for_selected(gp, X_scaled, xj_scaled, M_fixed, L):
    """Compute phi(x; x_j) with fixed M = best observed target (absolute units)."""
    mu_j, sigma_j = gp.predict(xj_scaled.reshape(1, -1), return_std=True)
    mu_j = float(mu_j[0])
    sigma_j = float(max(SMALL_SIGMA, float(sigma_j[0])))
    d = np.linalg.norm(X_scaled - xj_scaled.reshape(1, -1), axis=1)
    arg = (L * d - (M_fixed - mu_j)) / (np.sqrt(2.0) * sigma_j)
    phi = 0.5 * erfc(-arg)
    return phi.astype(float)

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


def human_loop_grid(optimizer, virtual_space, gp, scaler, batch_size=BATCH_SIZE, objective_fn=None):
    """Greedy batch selection with EI and fixed-M local penalizer."""
    vs = virtual_space.copy()
    selected = []
    batch_selected_points = []

    L_est = estimate_gp_mean_lipschitz_on_grid(gp, scaler, vs)
    M_fixed = float(np.max(gp.y_train_))  # best observed target as global upper bound
    print(f"Estimated Lipschitz L (scaled space): {L_est:.4f}; Fixed upper bound M = {M_fixed:.4f}")

    for b in range(batch_size):
        if len(vs) == 0:
            break
        xi = optimizer.acquisition_function.xi if hasattr(optimizer.acquisition_function, 'xi') else EI_XI

        # Base EI on current candidate set
        X = vs[FEATURE_COLS].values.astype(float)
        X_scaled = scaler.transform(X)
        mu_grid, sigma_grid = gp.predict(X_scaled, return_std=True)
        mu_grid = mu_grid.astype(float)
        sigma_grid = sigma_grid.astype(float)
        f_best = float(np.max(gp.y_train_))
        with np.errstate(divide='ignore', invalid='ignore'):
            imp = mu_grid - f_best - xi
            Z = imp / sigma_grid
            ei_vals = imp * norm.cdf(Z) + sigma_grid * norm.pdf(Z)
            ei_vals[sigma_grid == 0.0] = 0.0

        if len(batch_selected_points) > 0 and np.isfinite(L_est) and L_est > 0:
            penalties = np.ones(len(X), dtype=float)
            for x_sel in batch_selected_points:
                xj_scaled = scaler.transform(np.asarray(x_sel, dtype=float).reshape(1, -1))[0]
                phi = _vector_local_penalizer_phi_for_selected(gp, X_scaled, xj_scaled, M_fixed, L_est)
                penalties *= phi
            ei_penalized = ei_vals * penalties
            idx = int(np.nanargmax(ei_penalized))
            score_to_show = float(ei_penalized[idx])
        else:
            idx = int(np.nanargmax(ei_vals)) if len(ei_vals) else -1
            score_to_show = float(ei_vals[idx]) if idx >= 0 else 0.0

        if idx < 0:
            break
        comp = vs.loc[idx, FEATURE_COLS].values.astype(float)
        mp5_i, h3_i, naoh_i = comp
        print(f"Selected {b+1}/{batch_size}: MP5={mp5_i:.0f}%, H3PO4={h3_i:.0f}%, NaOH={naoh_i:.0f}% (score={score_to_show:.6f})")

        if objective_fn is not None:
            strength = float(objective_fn(mp5_i, h3_i, naoh_i))
        else:
            x = np.array([[mp5_i, h3_i, naoh_i]])
            x_scaled = scaler.transform(x)
            strength = float(gp.predict(x_scaled)[0])
        optimizer.register(params={'MP5': mp5_i, 'H3PO4': h3_i, 'NaOH': naoh_i}, target=strength)
        selected.append(([mp5_i, h3_i, naoh_i], int(idx), float(ei_vals[idx])))

        batch_selected_points.append(np.array([mp5_i, h3_i, naoh_i], dtype=float))
        vs = vs.drop(index=vs.index[idx]).reset_index(drop=True)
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
