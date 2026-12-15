from itertools import combinations
import copy
import json
import random
from rdkit import Chem
from rdkit.Chem import Descriptors
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import NNConv
from torch_geometric.utils import to_dense_batch
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFECV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    Matern, WhiteKernel, ConstantKernel
)


SEED = 42
patience = 50
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
Imputer = SimpleImputer(strategy="median")
Imputer.set_output(transform="pandas")
scaler = StandardScaler()
rfr = RandomForestRegressor(n_estimators=15)
pls = PLSRegression(n_components=20)
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42)

rfecv = RFECV(
    estimator=rfr,
    step=1,
    cv=cv,
    scoring="neg_mean_squared_error")

desc = [
    "ph", "hsm_H", "hsm_S*", "hsm_A", "hsm_B",
    "hsm_C (pH 2.8)", "hsm_C (pH 7.0)", "hsm_EB retention factor",
    "tanaka_kPB", "tanaka_αCH2", "tanaka_αT/O", "tanaka_αC/P",
    "tanaka_αB/P", "tanaka_αB/P.1", "gradient_steepness_t0"
]

if torch.mps.is_available():
    torch.mps.manual_seed(SEED)

device = torch.device("mps" if torch.mps.is_available() else "cpu")
print("Device:", device)

report = pd.read_csv("report_cleaned.csv", dtype={"method_id": str})
report = report[report["k"].notna() & (report["k"] > 0)].reset_index(drop=True)
report = report[report["smiles"].astype(str).str.strip() != ""]
report = report[~report["method_id"].isin(["RepoRT_0008"])]
report = report[report["k"] >= 0.1]


def flatten_eluent(s):
    out = {}
    if pd.isna(s):
        return out
    d = json.loads(s) if isinstance(s, str) else s
    for side, comp in d.items():
        for key, val in comp.items():
            out[f"{side}_{key}"] = val
    return out


first = report.drop_duplicates("method_id").set_index("method_id")
eluent_ds = first["eluents"].apply(flatten_eluent).apply(pd.Series)
mix = [c for c in eluent_ds.columns if not c.endswith("pH")]
eluent_ds[mix] = eluent_ds[mix].fillna(0.0)
cond_ds = pd.concat([first[desc], eluent_ds], axis=1)

by_dataset = {ds_id: g.copy() for ds_id, g in report.groupby("method_id")}

summary = (
    report.groupby("method_id")
    .agg(n_rows=("method_id", "size"),
         column=("column_name", "first"),
         n_columns=("column_name", "nunique"))
    .sort_values("n_rows", ascending=False)
)

SMRT_ID = summary.index[0]
smrt_df = by_dataset[SMRT_ID]
summary_no_smrt = summary.drop(index=SMRT_ID)


def get_descriptor_matrix(frame):
    records = []
    valid_indices = []

    for idx, smiles in zip(frame.index, frame["smiles"]):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        records.append(Descriptors.CalcMolDescriptors(mol))
        valid_indices.append(idx)

    valid_frame = frame.loc[valid_indices].copy()
    Features = pd.DataFrame(records, index=valid_indices)
    Features = Features.replace([np.inf, -np.inf], np.nan)
    return valid_frame, Features


def one_hot_with_other(value, choices):
    result = [0.0] * (len(choices) + 1)
    if value in choices:
        idx = choices.index(value) if isinstance(choices, list) else list(choices).index(value)
        result[idx] = 1.0
    else:
        result[-1] = 1.0
    return result


ATOM_TYPES = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P"]
EN = {
    "C": 2.55, "N": 3.04, "O": 3.44, "S": 2.58,
    "F": 3.98, "Cl": 3.16, "Br": 2.96, "I": 2.66, "P": 2.19
}
DEGREES = [0, 1, 2, 3, 4, 5]
FORMAL_CHARGES = [-2, -1, 0, 1, 2]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
NUM_HYDROGENS = [0, 1, 2, 3, 4]


def atom_features(atom):
    features = []
    features += one_hot_with_other(atom.GetSymbol(), ATOM_TYPES)
    features.append(EN.get(atom.GetSymbol(), 0.0) / 4.0)
    features += one_hot_with_other(atom.GetDegree(), DEGREES)
    features += one_hot_with_other(atom.GetFormalCharge(), FORMAL_CHARGES)
    features += one_hot_with_other(atom.GetHybridization(), HYBRIDIZATIONS)
    features.append(float(atom.GetIsAromatic()))
    features.append(float(atom.IsInRing()))
    features += one_hot_with_other(atom.GetTotalNumHs(), NUM_HYDROGENS)
    return features


BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
BOND_STEREO = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
]


def bond_features(bond):
    features = []
    features += one_hot_with_other(bond.GetBondType(), BOND_TYPES)
    features.append(float(bond.GetIsConjugated()))
    features.append(float(bond.IsInRing()))
    features += one_hot_with_other(bond.GetStereo(), BOND_STEREO)
    return features


NODE_DIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
EDGE_DIM = len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


def smiles_to_graph(smiles, target, Train, cond):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Normalize to (1, F) so PyG stacks across graphs into (batch_size, F)
    U = torch.tensor(np.asarray(Train, dtype=np.float32)).reshape(1, -1)
    cond = torch.tensor(np.asarray(cond, dtype=np.float32)).reshape(1, -1)

    x = torch.tensor(
        [atom_features(atom) for atom in mol.GetAtoms()],
        dtype=torch.float32
    )

    edge_indices = []
    edge_attributes = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        features = bond_features(bond)
        edge_indices.extend([[i, j], [j, i]])
        edge_attributes.extend([features, features])

    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attributes, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, EDGE_DIM), dtype=torch.float32)

    y = torch.tensor([target], dtype=torch.float32)

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        u=U,
        cond=cond
    )


train_idx, test_idx = train_test_split(
    summary_no_smrt.index,
    test_size=0.20,
    random_state=SEED
)

train_ids_all = list(train_idx) + [SMRT_ID]
cond_imp, cond_scaler = SimpleImputer(strategy="median"), StandardScaler()
cond_scaler.fit(cond_imp.fit_transform(cond_ds.loc[train_ids_all]))
cond_lookup = pd.DataFrame(
    cond_scaler.transform(cond_imp.transform(cond_ds)), index=cond_ds.index
).clip(-5, 5)

keep = [c for c in mix if (eluent_ds.loc[train_ids_all, c] > 0).sum() >= 10]
eluent_ds = eluent_ds[keep + [c for c in eluent_ds.columns if c.endswith("pH")]]

train_df = report[report["method_id"].isin(train_idx)]
val_df = report[report["method_id"].isin(test_idx)]
train_df = pd.concat([train_df, smrt_df], axis=0, ignore_index=True)

train_pre, X_train = get_descriptor_matrix(train_df)
val_pre, X_val = get_descriptor_matrix(val_df)

cond_train = cond_lookup.loc[train_pre["method_id"]].to_numpy()
cond_val = cond_lookup.loc[val_pre["method_id"]].to_numpy()
COND_DIM = cond_train.shape[1]

y_train = np.log(train_pre["k"].to_numpy())
y_val = np.log(val_pre["k"].to_numpy())

X_train = Imputer.fit_transform(X_train)
X_val = Imputer.transform(X_val)

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

X_train_pls = pls.fit_transform(X_train_scaled, y_train)[0]
X_val_pls = pls.transform(X_val_scaled)

X_train_final = rfecv.fit_transform(X_train_pls, y_train)
X_val_final = rfecv.transform(X_val_pls)

train_graphs = []
val_graphs = []

for i, (Smiles, target) in enumerate(zip(train_pre["smiles"], y_train)):
    graph = smiles_to_graph(Smiles, target, X_train_final[i], cond_train[i])
    if graph is not None:
        train_graphs.append(graph)

for i, (Smiles, target) in enumerate(zip(val_pre["smiles"], y_val)):
    graph = smiles_to_graph(Smiles, target, X_val_final[i], cond_val[i])
    if graph is not None:
        val_graphs.append(graph)

train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=32, shuffle=False)

print("Training:", len(train_graphs))
print("Validation:", len(val_graphs))


class GlobalGraphTransformerModel(nn.Module):
    def __init__(self, node_dim, edge_dim, global_dim=X_train_final.shape[1],
                 cond_dim=COND_DIM, hidden_dim=64, num_heads=8,
                 num_transformer_layers=3, dropout=0.1):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        edge_nn = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, node_dim * hidden_dim)
        )
        self.local_conv = NNConv(node_dim, hidden_dim, nn=edge_nn, aggr="add")

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="relu"
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_transformer_layers,
            enable_nested_tensor=False
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim + global_dim + cond_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, data):
        x = torch.relu(self.local_conv(data.x, data.edge_index, data.edge_attr))
        dense_x, mask = to_dense_batch(x, data.batch)
        dense_x = self.transformer(dense_x, src_key_padding_mask=~mask)
        dense_x = dense_x.masked_fill(~mask.unsqueeze(-1), 0.0)
        graph_embeddings = dense_x.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        combined = torch.cat([graph_embeddings, data.u, data.cond], dim=1)
        return self.regressor(combined).view(-1)


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    n_samples = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        predictions = model(batch)
        targets = batch.y.view(-1)
        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        n_samples += batch_size

    return total_loss / n_samples


@torch.no_grad()
def evaluate(model, loader, criterion=None):
    model.eval()
    predictions = []
    targets = []

    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)
        target = batch.y.view(-1)
        predictions.append(pred.cpu().numpy())
        targets.append(target.cpu().numpy())

    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)

    return {
        "rmse": np.sqrt(mean_squared_error(targets, predictions)),
        "mae": mean_absolute_error(targets, predictions),
        "r2": r2_score(targets, predictions),
        "predictions": predictions,
        "targets": targets
    }


def train_model(model, train_loader, val_loader, max_epochs=400, learning_rate=1e-4):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    history = {"train_loss": [], "val_rmse": []}
    best_rmse = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(max_epochs):
        print(f"epoch {epoch + 1}")
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_results = evaluate(model, val_loader)
        val_rmse = val_results["rmse"]

        history["train_loss"].append(train_loss)
        history["val_rmse"].append(val_rmse)

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    return model, history


HIDDEN_DIM = 64
transformer_model = GlobalGraphTransformerModel(
    node_dim=NODE_DIM,
    edge_dim=EDGE_DIM,
    hidden_dim=HIDDEN_DIM,
    num_heads=8,
    num_transformer_layers=3
)

print("Graph Transformer parameters:", sum(p.numel() for p in transformer_model.parameters()))
print("\nTraining global graph Transformer:")
transformer_model, transformer_history = train_model(transformer_model, train_loader, val_loader)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
histories = {"Global graph Transformer": transformer_history}

for name, history in histories.items():
    axes[0].plot(range(1, len(history["train_loss"]) + 1), history["train_loss"], label=name)
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Training MSE")
axes[0].set_title("Training Loss")
axes[0].legend()

for name, history in histories.items():
    axes[1].plot(range(1, len(history["val_rmse"]) + 1), history["val_rmse"], label=name)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Validation RMSE")
axes[1].set_title("Validation Performance")
axes[1].legend()

for ax in axes:
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()

global_graph_transformer_results = evaluate(transformer_model, val_loader)

results_df = pd.DataFrame({
    "Model": ["Global graph Transformer"],
    "RMSE": [global_graph_transformer_results["rmse"]],
    "MAE": [global_graph_transformer_results["mae"]],
    "R2": [global_graph_transformer_results["r2"]]
})
print(results_df.round(3))

plt.figure(figsize=(6, 6))
plt.scatter(
    global_graph_transformer_results["targets"],
    global_graph_transformer_results["predictions"],
    alpha=0.7,
    label="Global Graph Transformer"
)
all_targets = global_graph_transformer_results["targets"]
lower = min(all_targets.min(), global_graph_transformer_results["predictions"].min())
upper = max(all_targets.max(), global_graph_transformer_results["predictions"].max())
plt.plot([lower, upper], [lower, upper], "k--", label="Perfect prediction")
plt.xlabel("Measured Retention Factor")
plt.ylabel("Predicted Retention Factor")
plt.title("Retention Factor (Log(K)")
plt.legend()
plt.tight_layout()
plt.show()

# %%
cond_l = pd.DataFrame(
    cond_scaler.transform(cond_imp.transform(cond_ds)),
    index=cond_ds.index,
    columns=cond_ds.columns
)


def get_rmse(model, graphs):
    loader = DataLoader(graphs, batch_size=32, shuffle=False)
    return evaluate(model, loader)["rmse"]


def condition_importance(model, graphs, val_pre, cond_lookup):
    baseline = get_rmse(model, graphs)
    importance = {}
    rng = np.random.default_rng(42)

    method_ids = val_pre["method_id"].to_numpy()
    unique_methods = np.unique(method_ids)

    for j, name in enumerate(cond_ds.columns):
        permuted_graphs = copy.deepcopy(graphs)
        shuffled = rng.permutation(unique_methods)
        mapping = dict(zip(unique_methods, shuffled))

        for i, graph in enumerate(permuted_graphs):
            donor = mapping[method_ids[i]]
            graph.cond = graph.cond.clone()
            graph.cond[0, j] = float(cond_lookup.loc[donor, name])

        importance[name] = get_rmse(model, permuted_graphs) - baseline

    return pd.Series(importance).sort_values(ascending=False)


condition_imp = condition_importance(transformer_model, val_graphs, val_pre, cond_l)
condition_imp.plot(kind="bar", figsize=(12, 5), title="Chromatographic Condition Importance")
plt.ylabel("Increase in RMSE")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# %%
SMILES_DB_PATH = "mcmrt_cleaned.csv"
SMILES_COL = "smiles"
PAIR_MODE = "combinations"
MAX_PAIRS = 5  # Increase or set to None once smoke test passes
DEDUPLICATE_SMILES = True
HIST_OUTPUT_PATH = "retention_time_differences_hist.png"

K_MIN = 0.5
K_MAX = 20.0

N_INITIAL = 20
N_ITERATIONS = 40
POOL_SIZE = 1500

RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)


def load_and_parse_smiles(filepath, smiles_col="smiles", deduplicate=True):
    df = pd.read_csv(filepath)
    col_map = {c.lower(): c for c in df.columns}
    resolved_col = smiles_col if smiles_col in df.columns else col_map.get(smiles_col.lower())
    if resolved_col is None:
        raise ValueError(
            f"Could not find column '{smiles_col}' in {filepath}. "
            f"Available columns: {list(df.columns)}"
        )

    rt_candidates = ["retention_time", "rt", "rt_min", "rt_sec", "k", "log_k"]
    rt_col = next((c for c in rt_candidates if c in df.columns), None)
    if rt_col is None:
        rt_col = next((col_map[c] for c in rt_candidates if c in col_map), None)

    parsed_rows = []
    seen_canonical = set()

    for idx, row in df.iterrows():
        raw_smi = row[resolved_col]
        if pd.isna(raw_smi):
            continue

        smi_str = str(raw_smi).strip()
        if not smi_str:
            continue

        mol = Chem.MolFromSmiles(smi_str)
        if mol is None:
            print(f"Skipping invalid SMILES at row {idx}: {smi_str}")
            continue

        canon_smi = Chem.MolToSmiles(mol, canonical=True)
        if deduplicate:
            if canon_smi in seen_canonical:
                continue
            seen_canonical.add(canon_smi)

        rt_val = pd.to_numeric(row[rt_col], errors="coerce") if rt_col is not None else np.nan
        parsed_rows.append({
            "smiles": canon_smi,
            "rt_value": float(rt_val) if pd.notna(rt_val) else np.nan,
            "rt_col": rt_col
        })

    parsed_df = pd.DataFrame(parsed_rows)
    if len(parsed_df) < 2:
        raise ValueError(f"Need at least 2 valid SMILES in {filepath}, found {len(parsed_df)}.")

    print(f"Loaded {len(parsed_df)} valid SMILES from {filepath}")
    return parsed_df, rt_col


def make_smiles_pairs(parsed_df, mode="combinations", max_pairs=None, random_state=42):
    local_rng = np.random.default_rng(random_state)
    records = parsed_df.to_dict("records")

    if mode == "sequential":
        pairs = [(records[i], records[i + 1]) for i in range(0, len(records) - 1, 2)]
    elif mode == "combinations":
        pairs = list(combinations(records, 2))
        if max_pairs is not None and len(pairs) > max_pairs:
            chosen = local_rng.choice(len(pairs), size=max_pairs, replace=False)
            pairs = [pairs[i] for i in np.sort(chosen)]
    elif mode == "random":
        all_pairs = list(combinations(records, 2))
        n_take = len(all_pairs) if max_pairs is None else min(max_pairs, len(all_pairs))
        chosen = local_rng.choice(len(all_pairs), size=n_take, replace=False)
        pairs = [all_pairs[i] for i in chosen]
    else:
        raise ValueError(f"Unknown PAIR_MODE '{mode}'. Use 'combinations', 'sequential', or 'random'.")

    if max_pairs is not None and mode == "sequential":
        pairs = pairs[:max_pairs]

    return pairs


gradient_feature = "gradient_steepness_t0"
column_desc_cols = [c for c in desc if c != gradient_feature]

column_table = (
    report.dropna(subset=["column_name"])
    .groupby("column_name")[column_desc_cols]
    .median(numeric_only=True)
)
if len(column_table) == 0:
    raise ValueError("No candidate columns were found.")

gradient_reference = pd.to_numeric(report[gradient_feature], errors="coerce").median()

for feature in ["A_h2o", "B_h2o"]:
    if feature not in cond_ds.columns:
        raise ValueError(f"Missing {feature} in cond_ds.")

organic_solvents = [s for s in ["acn", "meoh"] if f"B_{s}" in cond_ds.columns]
if not organic_solvents:
    raise ValueError("Neither B_acn nor B_meoh was found in cond_ds.")

pH_cols = [c for c in cond_ds.columns if c.lower().endswith("_ph") and c not in desc]
pH_values = []
for c in pH_cols:
    if c in eluent_ds.columns:
        pH_values.extend(pd.to_numeric(eluent_ds[c], errors="coerce").dropna().tolist())

if len(pH_values) > 0:
    pH_min = float(np.min(pH_values))
    pH_max = float(np.max(pH_values))
    optimize_pH = pH_max > pH_min
else:
    optimize_pH = False
    pH_min = None
    pH_max = None

solvent_fraction_cols = [c for c in cond_ds.columns if c in ["A_h2o", "B_acn", "B_meoh"]]
observed_max = pd.to_numeric(eluent_ds[solvent_fraction_cols].stack(), errors="coerce").max()
fraction_scale = 100.0 if observed_max > 1.5 else 1.0

print("Candidate columns:", len(column_table))
print("Organic solvents:", organic_solvents)
print("Optimize pH:", optimize_pH)
print("Solvent fraction scale:", fraction_scale)


def build_condition(column_name, solvent, organic_fraction, pH=None):
    raw = pd.Series(np.nan, index=cond_ds.columns, dtype=float)
    column_row = column_table.loc[column_name]

    for c in column_desc_cols:
        raw[c] = column_row[c]

    if gradient_feature in raw.index:
        raw[gradient_feature] = gradient_reference

    for c in cond_ds.columns:
        if c.startswith(("A_", "B_")):
            raw[c] = 0.0

    raw["A_h2o"] = fraction_scale
    raw["B_h2o"] = (1.0 - organic_fraction) * fraction_scale
    raw[f"B_{solvent}"] = organic_fraction * fraction_scale

    if len(pH_cols) > 0:
        if pH is not None:
            for c in pH_cols:
                raw[c] = pH
        else:
            for c in pH_cols:
                if c in eluent_ds.columns:
                    raw[c] = pd.to_numeric(eluent_ds[c], errors="coerce").median()

    raw_df = pd.DataFrame([raw], columns=cond_ds.columns)
    transformed = cond_scaler.transform(cond_imp.transform(raw_df))
    return np.clip(transformed[0], -5, 5)


def prepare_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    descriptors = Descriptors.CalcMolDescriptors(mol)
    feature_names = Imputer.feature_names_in_

    X = pd.DataFrame([descriptors]).reindex(columns=feature_names)
    X = X.replace([np.inf, -np.inf], np.nan)
    X_imputed = Imputer.transform(X)
    X_scaled = scaler.transform(X_imputed)
    X_pls = pls.transform(X_scaled)
    return rfecv.transform(X_pls)


transformer_model.eval()


@torch.no_grad()
def predict_logk(smiles, U, condition):
    graph = smiles_to_graph(smiles, 0.0, U, condition)
    if graph is None:
        raise ValueError("Could not generate molecular graph.")

    loader = DataLoader([graph], batch_size=1)
    batch = next(iter(loader)).to(device)
    return float(transformer_model(batch).item())


def evaluate_condition(smiles_a, U_a, smiles_b, U_b, column_name, solvent, organic_fraction, pH):
    condition = build_condition(column_name, solvent, organic_fraction, pH)

    pred_A = predict_logk(smiles_a, U_a, condition)
    pred_B = predict_logk(smiles_b, U_b, condition)

    log_alpha = abs(pred_A - pred_B)
    alpha = np.exp(log_alpha)
    k_A = np.exp(pred_A)
    k_B = np.exp(pred_B)
    feasible = (K_MIN <= k_A <= K_MAX) and (K_MIN <= k_B <= K_MAX)

    if feasible:
        objective = log_alpha
    else:
        log_min = np.log(K_MIN)
        log_max = np.log(K_MAX)
        violation = (
            max(log_min - pred_A, 0) ** 2
            + max(pred_A - log_max, 0) ** 2
            + max(log_min - pred_B, 0) ** 2
            + max(pred_B - log_max, 0) ** 2
        )
        objective = -10.0 - violation

    return {
        "column": column_name,
        "solvent": solvent,
        "organic_fraction": organic_fraction,
        "pH": pH,
        "predicted_k_A": k_A,
        "predicted_k_B": k_B,
        "selectivity": alpha,
        "log_selectivity": log_alpha,
        "feasible": feasible,
        "objective": objective
    }


def generate_candidate_pool(n_candidates):
    candidates = []
    column_names = column_table.index.tolist()

    for _ in range(n_candidates):
        column_name = rng.choice(column_names)
        solvent = rng.choice(organic_solvents)
        organic_fraction = rng.uniform(0.05, 0.95)
        pH = rng.uniform(pH_min, pH_max) if optimize_pH else None
        condition = build_condition(column_name, solvent, organic_fraction, pH)
        candidates.append({
            "column": column_name,
            "solvent": solvent,
            "organic_fraction": organic_fraction,
            "pH": pH,
            "condition": condition
        })

    return candidates


def run_gp_for_pair(smiles_a, U_a, smiles_b, U_b, candidate_pool, X_pool, pair_rng):
    kernel = (
        ConstantKernel(1.0)
        * Matern(length_scale=1.0, nu=2.5)
        + WhiteKernel(noise_level=1e-4)
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=1,
        random_state=RANDOM_SEED,
        alpha=1e-6
    )

    observations = []
    X_observed = []
    y_observed = []
    remaining = np.ones(len(candidate_pool), dtype=bool)

    def evaluate_candidate(index):
        candidate = candidate_pool[index]
        result = evaluate_condition(
            smiles_a, U_a, smiles_b, U_b,
            candidate["column"],
            candidate["solvent"],
            candidate["organic_fraction"],
            candidate["pH"]
        )
        X_observed.append(X_pool[index])
        y_observed.append(result["objective"])
        observations.append(result)
        remaining[index] = False

    initial_indices = pair_rng.choice(
        len(candidate_pool),
        size=min(N_INITIAL, len(candidate_pool)),
        replace=False
    )
    for index in initial_indices:
        evaluate_candidate(index)

    for _ in range(N_ITERATIONS):
        gp.fit(np.asarray(X_observed), np.asarray(y_observed))
        remaining_indices = np.where(remaining)[0]
        if len(remaining_indices) == 0:
            break

        X_remaining = X_pool[remaining_indices]
        mean, std = gp.predict(X_remaining, return_std=True)

        best_observed = max(y_observed)
        exploration = 0.01
        improvement = mean - best_observed - exploration

        z = np.zeros_like(improvement)
        nonzero = std > 1e-10
        z[nonzero] = improvement[nonzero] / std[nonzero]

        expected_improvement = np.zeros_like(mean)
        expected_improvement[nonzero] = (
            improvement[nonzero] * norm.cdf(z[nonzero])
            + std[nonzero] * norm.pdf(z[nonzero])
        )

        best_index = remaining_indices[np.argmax(expected_improvement)]
        evaluate_candidate(best_index)

    pair_df = pd.DataFrame(observations)
    pair_df["smiles_A"] = smiles_a
    pair_df["smiles_B"] = smiles_b
    pair_df = pair_df.sort_values(
        ["feasible", "objective"],
        ascending=[False, False]
    ).reset_index(drop=True)

    return pair_df


smiles_df, rt_col = load_and_parse_smiles(
    SMILES_DB_PATH,
    smiles_col=SMILES_COL,
    deduplicate=DEDUPLICATE_SMILES
)
smiles_pairs = make_smiles_pairs(
    smiles_df,
    mode=PAIR_MODE,
    max_pairs=MAX_PAIRS,
    random_state=RANDOM_SEED
)
print(f"Created {len(smiles_pairs)} SMILES pairs using mode='{PAIR_MODE}'.")

unique_valid_smiles = smiles_df["smiles"].unique()
mol_features_cache = {smi: prepare_molecule(smi) for smi in unique_valid_smiles}

candidate_pool = generate_candidate_pool(POOL_SIZE)
X_pool = np.vstack([candidate["condition"] for candidate in candidate_pool])

all_pair_results = []
best_pair_summaries = []
rt_diffs = []
rt_diff_label = None

ref_column = column_table.index[0]
ref_solvent = organic_solvents[0]
ref_pH = float(np.median(pH_values)) if len(pH_values) > 0 else None
ref_condition = build_condition(ref_column, ref_solvent, 0.5, ref_pH)

for pair_idx, (rec_a, rec_b) in enumerate(smiles_pairs, start=1):
    smi_a, smi_b = rec_a["smiles"], rec_b["smiles"]
    U_a, U_b = mol_features_cache[smi_a], mol_features_cache[smi_b]

    pair_df = run_gp_for_pair(smi_a, U_a, smi_b, U_b, candidate_pool, X_pool, rng)
    pair_df["pair_id"] = pair_idx
    all_pair_results.append(pair_df)

    best_row = pair_df.iloc[0].to_dict()
    best_pair_summaries.append(best_row)

    if pd.notna(rec_a["rt_value"]) and pd.notna(rec_b["rt_value"]):
        rt_diffs.append(abs(rec_a["rt_value"] - rec_b["rt_value"]))
        rt_diff_label = f"|Δ {rt_col}| (from {SMILES_DB_PATH})"
    else:
        logk_a = predict_logk(smi_a, U_a, ref_condition)
        logk_b = predict_logk(smi_b, U_b, ref_condition)
        rt_diffs.append(abs(np.exp(logk_a) - np.exp(logk_b)))
        rt_diff_label = "|Δ Predicted k| (at reference condition)"

    print(
        f"Pair {pair_idx}/{len(smiles_pairs)}: {smi_a} vs {smi_b} | "
        f"Best Alpha: {best_row['selectivity']:.3f} | "
        f"Column: {best_row['column']} | Feasible: {best_row['feasible']}"
    )

best_results_df = pd.DataFrame(best_pair_summaries).sort_values(
    ["feasible", "objective"],
    ascending=[False, False]
).reset_index(drop=True)

full_results_df = pd.concat(all_pair_results, ignore_index=True)

print("\nTOP 10 PAIRS & CONDITIONS")
print(
    best_results_df[
        [
            "pair_id", "smiles_A", "smiles_B", "column", "solvent",
            "organic_fraction", "pH", "predicted_k_A", "predicted_k_B",
            "selectivity", "feasible"
        ]
    ].head(10).to_string(index=False)
)

best_results_df.to_csv("bayesian_optimization_best_pairs.csv", index=False)
full_results_df.to_csv("bayesian_optimization_all_evaluations.csv", index=False)

rt_diffs = np.asarray(rt_diffs, dtype=float)
rt_diffs = rt_diffs[np.isfinite(rt_diffs)]

plt.figure(figsize=(8, 5))
plt.hist(rt_diffs, bins=20, edgecolor="black", alpha=0.8)
plt.axvline(np.median(rt_diffs), color="red", linestyle="--", label=f"Median: {np.median(rt_diffs):.3f}")
plt.xlabel(rt_diff_label or "Retention Time Difference")
plt.ylabel("Number of SMILES Pairs")
plt.title("Histogram of Retention Time Differences Across SMILES Pairs")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(HIST_OUTPUT_PATH, dpi=300)
plt.show()
print(f"Saved histogram to {HIST_OUTPUT_PATH}")

# %%
# ============================================
# PREDICT RETENTION FACTORS ON A NEW DATASET
# ============================================

NEW_DATASET_PATH = "mcmrt_cleaned.csv"
OUTPUT_PATH = "new_dataset_predictions.csv"

new_df = pd.read_csv(NEW_DATASET_PATH, dtype={"method_id": str})
print("Loaded dataset:", len(new_df))

first_new = new_df.drop_duplicates("method_id").set_index("method_id")
new_desc = first_new[desc].copy()
new_eluent = first_new["eluents"].apply(flatten_eluent).apply(pd.Series)

training_eluent_cols = [c for c in cond_ds.columns if c not in desc]
new_eluent_cols = list(new_eluent.columns)
unsupported_eluent_features = sorted(set(new_eluent_cols) - set(training_eluent_cols))

if unsupported_eluent_features:
    examples = new_eluent[unsupported_eluent_features].notna().sum()
    detail = ", ".join(f"{name} ({int(examples[name])} methods)" for name in unsupported_eluent_features)
    raise ValueError(
        "\nThe new dataset contains mobile-phase features that were not "
        "present when this model was trained:\n"
        f"  {detail}\n\n"
        "These features cannot simply be added at prediction time: the "
        "trained neural network has no learned weights for them. In "
        "particular, ammonium formate (nh4form_mM) is chemically distinct "
        "from formic acid (formic_mM), so it must not be substituted for "
        "formic acid or pH. Retrain the model using training examples that "
        "contain these additives/solvent compositions before predicting "
        "this dataset."
    )

new_cond_raw = pd.concat([new_desc, new_eluent], axis=1).reindex(columns=cond_ds.columns)

for c in new_cond_raw.columns:
    if c.startswith(("A_", "B_")) and (
        c.lower().endswith("_mM".lower())
        or c.lower().endswith(("_h2o", "_meoh", "_acn"))
    ):
        new_cond_raw[c] = new_cond_raw[c].fillna(0.0)

pH_feature_cols = [c for c in new_cond_raw.columns if c.lower().endswith("_ph") and c not in desc]
for c in pH_feature_cols:
    if new_cond_raw[c].isna().any():
        print(
            f"WARNING: {int(new_cond_raw[c].isna().sum())} methods have no "
            f"{c} value. The training-set median will be imputed; this is "
            "not a measured pH."
        )

new_cond_scaled = np.clip(cond_scaler.transform(cond_imp.transform(new_cond_raw)), -5, 5)
new_cond_lookup = pd.DataFrame(new_cond_scaled, index=new_cond_raw.index, columns=cond_ds.columns)

new_pre, X_new = get_descriptor_matrix(new_df)
X_new = X_new.reindex(columns=Imputer.feature_names_in_).replace([np.inf, -np.inf], np.nan)
X_new = Imputer.transform(X_new)
X_new = scaler.transform(X_new)
X_new_pls = pls.transform(X_new)
X_new_final = rfecv.transform(X_new_pls)

new_conditions = new_cond_lookup.loc[new_pre["method_id"]].to_numpy()

new_graphs = []
for i, smiles in enumerate(new_pre["smiles"]):
    graph = smiles_to_graph(smiles, 0.0, X_new_final[i], new_conditions[i])
    if graph is not None:
        new_graphs.append(graph)

print("Valid molecular graphs:", len(new_graphs))

new_loader = DataLoader(new_graphs, batch_size=32, shuffle=False)
transformer_model.eval()
predictions_log = []

with torch.no_grad():
    for batch in new_loader:
        batch = batch.to(device)
        predictions = transformer_model(batch)
        predictions_log.extend(predictions.cpu().numpy())

predictions_log = np.asarray(predictions_log)
predictions_k = np.exp(predictions_log)

results = new_pre.copy()
results["predicted_log_k"] = predictions_log
results["predicted_k"] = predictions_k

if "k" in results.columns:
    results["experimental_k"] = results["k"]

results.to_csv(OUTPUT_PATH, index=False)
print("\nSaved predictions to:", OUTPUT_PATH)

if "k" in results.columns:
    valid = (
        results["k"].notna()
        & np.isfinite(results["k"])
        & (results["k"] > 0)
        & np.isfinite(results["predicted_k"])
    )

    actual_k = results.loc[valid, "k"].to_numpy()
    predicted_k = results.loc[valid, "predicted_k"].to_numpy()

    r2 = r2_score(actual_k, predicted_k)
    mae = mean_absolute_error(actual_k, predicted_k)
    rmse = np.sqrt(mean_squared_error(actual_k, predicted_k))

    print("\nRETENTION FACTOR PERFORMANCE")
    print("Evaluated molecules:", len(actual_k))
    print(f"R²:   {r2:.4f}")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    actual_log = np.log(actual_k)
    predicted_log = np.log(predicted_k)

    r2_log = round(r2_score(actual_log, predicted_log), 4)
    mae_log = round(mean_absolute_error(actual_log, predicted_log), 4)
    rmse_log = round(np.sqrt(mean_squared_error(actual_log, predicted_log)), 4)

    print("\nLOG RETENTION FACTOR PERFORMANCE")
    print("R²:", r2_log)
    print("MAE:", mae_log)
    print("RMSE:", rmse_log)

    plt.figure(figsize=(7, 7))
    plt.scatter(actual_log, predicted_log, alpha=0.6)
    lower = min(actual_log.min(), predicted_log.min())
    upper = max(actual_log.max(), predicted_log.max())
    plt.plot([lower, upper], [lower, upper], "k--", label="Perfect prediction")
    plt.xlabel("Experimental Retention Factor")
    plt.ylabel("Predicted Retention Factor")
    plt.title(
        f"Test Predictions (log(k)\n"
        f"R² = {r2_log:.3f} | "
        f"MAE = {mae_log:.3f} | "
        f"RMSE = {rmse_log:.3f}"
    )
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
else:
    print(
        "\nNo experimental k column found. "
        "Predictions were generated, but performance "
        "metrics cannot be calculated."
    )