"""Predict HPLC retention factor (k) from molecular structure and method conditions.

Put this script beside mcmrt_cleaned.csv and report_cleaned.csv.
Install: python -m pip install numpy pandas scikit-learn rdkit optuna joblib threadpoolctl
Train:   python hplc_mlp.py
Test:    python hplc_mlp.py --test  (only if the group selects the MLP)
"""
import argparse
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

FOLDER = Path(__file__).resolve().parent
CHECKPOINT = FOLDER / "hplc_mlp.joblib"
SEED = 42

# Describe columns by physical properties so the model can accept new method IDs.
# hsm_H and hsm_S* describe column chemistry. t0_min is the method's dead time.
# rt_min and k_reported would reveal the target, so they are excluded.
CONDITIONS = [
    "length_mm", "id_mm", "particle_um", "hsm_H", "hsm_S*", "hsm_A", "hsm_B",
    "temperature_c", "ph", "flow_ml_min", "t0_min", "org_meoh", "org_acn",
    "add_formic_acid_mM", "add_nh4_formate_mM", "add_nh4_acetate_mM",
    "phi_start", "phi_end", "gradient_start_min", "gradient_time_min",
    "gradient_slope_per_min",
]
FIELDS = ["method_id", "mol_key", "name", "smiles", "split", "k"] + CONDITIONS
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024,
                                                       includeChirality=True)


def features(rows, medians, scaler):
    """Join a 1,024-bit Morgan fingerprint to the scaled HPLC conditions."""
    # Fingerprint each distinct SMILES once within this batch.
    codes, structures = pd.factorize(rows["smiles"])
    fingerprints = np.zeros((len(structures), 1024), dtype=np.uint8)
    valid = np.zeros(len(structures), dtype=bool)
    for i, smiles in enumerate(structures):
        molecule = Chem.MolFromSmiles(smiles.strip())
        if molecule is not None and molecule.GetNumAtoms() > 0:
            fingerprints[i] = FINGERPRINT.GetFingerprintAsNumPy(molecule)
            valid[i] = True

    keep = (codes >= 0)
    keep[keep] = valid[codes[keep]]
    keep &= np.isfinite(rows["k"])
    if not keep.all():
        print(f"Skipped {len(rows) - keep.sum()} rows with missing targets or invalid structures.")
    rows = rows.loc[keep]
    if rows.empty:
        return rows, None
    conditions = scaler.transform(rows[CONDITIONS].fillna(medians))
    x = np.column_stack((fingerprints[codes[keep]], conditions)).astype("float32")
    return rows, x


def new_model(width, learning_rate):
    # Two fully connected hidden layers, followed by a single regression output.
    return MLPRegressor(hidden_layer_sizes=(width, width // 2), activation="relu",
                        solver="adam", learning_rate_init=learning_rate,
                        batch_size=128, random_state=SEED)


def summarize(rows, label):
    measured, predicted = rows["k"], rows["predicted_k"]
    rmse = np.sqrt(mean_squared_error(measured, predicted))
    print(f"{label} ({len(rows):,} rows): RMSE={rmse:.3f}, "
          f"MAE={mean_absolute_error(measured, predicted):.3f}, "
          f"R²={r2_score(measured, predicted):.3f}")


def predictions(rows, model, x):
    result = rows[["mol_key", "name", "smiles", "method_id", "k"]].copy()
    result["predicted_k"] = model.predict(x)
    return result


def compare_pair(results, key_a, key_b):
    """Rank shared methods for two mol_key values from a predictions CSV."""
    if key_a == key_b:
        raise ValueError("Choose two distinct molecules.")
    pair = results[results["mol_key"].isin([key_a, key_b])]
    wide = pair.pivot_table(index="method_id", columns="mol_key",
                            values=["predicted_k", "k"], aggfunc="mean")
    gaps = pd.DataFrame(index=wide.index)
    for field, label in [("predicted_k", "predicted_gap"), ("k", "measured_gap")]:
        values = wide.reindex(columns=[(field, key_a), (field, key_b)])
        gaps[label] = (values.iloc[:, 0] - values.iloc[:, 1]).abs()
    return gaps.dropna().sort_values("predicted_gap", ascending=False)


def train():
    data = pd.read_csv(FOLDER / "mcmrt_cleaned.csv", usecols=FIELDS)
    train_rows = data[data["split"] == "train"]
    val_rows = data[data["split"] == "val"]
    # Keep MCMRT's preassigned 'test' rows unused. RepoRT is the external test.
    medians = train_rows[CONDITIONS].median().fillna(0)
    scaler = StandardScaler().fit(train_rows[CONDITIONS].fillna(medians))
    train_rows, x_train = features(train_rows, medians, scaler)
    val_rows, x_val = features(val_rows, medians, scaler)
    y_train = train_rows["k"].to_numpy(dtype="float32")

    def objective(trial):
        # These modest widths suit a dataset with a few hundred distinct molecules.
        # The range of step sizes lets Adam learn faster or more conservatively.
        width = trial.suggest_categorical("width", [64, 128])
        lr = trial.suggest_float("learning_rate", 0.0003, 0.003, log=True)
        model = new_model(width, lr)
        best_rmse = np.inf
        for epoch in range(1, 41):
            model.partial_fit(x_train, y_train)  # One full pass over the training rows.
            rmse = np.sqrt(mean_squared_error(val_rows["k"], model.predict(x_val)))
            if rmse < best_rmse:
                best_rmse = rmse
                trial.set_user_attr("best_epoch", epoch)
        return best_rmse

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=3))
    study.optimize(objective, n_trials=8)
    best = study.best_trial
    print("Selected settings:", best.params, "epochs:", best.user_attrs["best_epoch"])

    # Recreate the selected fit with the same seed and number of epochs.
    model = new_model(**best.params)
    for _ in range(best.user_attrs["best_epoch"]):
        model.partial_fit(x_train, y_train)
    joblib.dump((model, medians, scaler), CHECKPOINT)
    study.trials_dataframe().to_csv(FOLDER / "mlp_trials.csv", index=False)
    results = predictions(val_rows, model, x_val)
    results.to_csv(FOLDER / "mlp_validation_predictions.csv", index=False)
    summarize(results, "MCMRT validation")

    # Check the project goal on every validation pair with at least two shared methods.
    # A tie counts as correct if the selected method has the largest measured gap.
    correct = total = 0
    for a, b in combinations(results["mol_key"].unique(), 2):
        gaps = compare_pair(results, a, b)
        if len(gaps) >= 2:
            total += 1
            correct += int(np.isclose(gaps["measured_gap"].iloc[0],
                                      gaps["measured_gap"].max(), rtol=0, atol=1e-9))
    if total:
        print(f"Best method selected for {correct}/{total} validation pairs ({correct / total:.1%}).")


def test():
    model, medians, scaler = joblib.load(CHECKPOINT)
    parts = []
    # Every RepoRT row belongs to the external test, regardless of its old split label.
    # Process in batches so the full fingerprint matrix need not fit in memory.
    for batch in pd.read_csv(FOLDER / "report_cleaned.csv", usecols=FIELDS, chunksize=4096):
        rows, x = features(batch, medians, scaler)
        if len(rows):
            parts.append(predictions(rows, model, x))
    results = pd.concat(parts, ignore_index=True)
    results.to_csv(FOLDER / "mlp_test_predictions.csv", index=False)
    summarize(results, "RepoRT test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument(
        "--test",
        action="store_true",
        help="Evaluate the saved MLP on RepoRT",
    )
    run_mode.add_argument(
        "--test-after-training",
        action="store_true",
        help="Train on MCMRT, then evaluate on RepoRT",
    )
    args = parser.parse_args()

    with threadpool_limits(limits=1):
        if args.test:
            test()
        else:
            train()
            if args.test_after_training:
                test()