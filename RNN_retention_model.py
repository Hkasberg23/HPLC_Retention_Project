# Configuration
TRAIN_FILE = "mcmrt_cleaned.csv"
TEST_FILE  = "report_cleaned.csv"
OUT_PREFIX = "rnn"

SEED          = 0
N_TRIALS      = 30
TUNE_EPOCHS   = 60
FINAL_EPOCHS  = 400
PATIENCE      = 40
MOLS_PER_BATCH = 32
MAX_TEST_PAIRS = 20000

# Imports
import json, random, re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
import optuna
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def set_seed(seed):

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

set_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE)

# Load data
def load_table(path):

    p = Path(path)
    if not p.exists():
        for alt in (p.with_suffix(".xlsx"), Path(str(p) + ".xlsx"), p.with_suffix(".csv")):
            if alt.exists():
                p = alt; break
    df = pd.read_excel(p) if p.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(p, low_memory=False)
    df = df[df["smiles"].notna() & np.isfinite(pd.to_numeric(df["k"], errors="coerce"))].copy()
    print(f"loaded {p.name}: {len(df):,} rows, {df['smiles'].nunique():,} structures, "
          f"{df['method_id'].nunique()} setups")
    return df

mcmrt = load_table(TRAIN_FILE)

is_val = mcmrt["split"].astype(str).str.lower() != "train"

train_df, val_df = mcmrt[~is_val].copy(), mcmrt[is_val].copy()
print(f"train {len(train_df):,} rows ({len(train_df) / len(mcmrt):.0%}) / "
      f"val {len(val_df):,} rows ({len(val_df) / len(mcmrt):.0%})")

# SMILES tokenizer
SMILES_TOKEN = re.compile(r"(\[[^\]]+\]|Br|Cl|%\d{2}|.)")

def tokenize(smiles):
    return SMILES_TOKEN.findall(str(smiles))

PAD, UNK = 0, 1
vocab = {"<pad>": PAD, "<unk>": UNK}
for s in train_df["smiles"].unique():
    for tok in tokenize(s):
        vocab.setdefault(tok, len(vocab))
print("vocabulary size:", len(vocab))

def encode(smiles):
    return torch.tensor([vocab.get(t, UNK) for t in tokenize(smiles)], dtype=torch.long)

# Setup descriptors
USP_CLASSES = ["L1", "L7", "L11", "L43", "other"]
BASE_COND = ["ph", "temperature_c", "phi_start", "phi_end", "gradient_time_min",
             "gradient_slope_per_min", "gradient_steepness_t0", "t0_min", "flow_ml_min"]

def condition_frame(df, columns=None):

    if columns is None:
        columns = [c for c in df.columns if c.startswith(("hsm_", "tanaka_", "org_", "add_"))] + \
                  [c for c in BASE_COND if c in df.columns]
    X = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
                      for c in columns}, index=df.index).astype(float)
    usp = df["usp_code"].where(df["usp_code"].isin(USP_CLASSES[:-1]), "other") if "usp_code" in df.columns \
          else pd.Series("other", index=df.index)
    for u in USP_CLASSES:
        X[f"usp_{u}"] = (usp == u).astype(float)
    return X, columns

Xtr_raw, COND_COLS = condition_frame(train_df)
cond_mu = Xtr_raw.mean()
cond_sd = Xtr_raw.std().replace(0, 1).fillna(1)

def condition_tensor(df):
    X, _ = condition_frame(df, COND_COLS)
    X = ((X - cond_mu) / cond_sd).fillna(0.0)
    return torch.tensor(X.to_numpy(dtype=np.float32))

N_COND = Xtr_raw.shape[1]
print("setup descriptors:", N_COND)

# Target transform
def k_to_y(k):  return np.log1p(np.clip(np.asarray(k, dtype=float), 0, None))
def y_to_k(y):  return np.expm1(np.asarray(y, dtype=float))

# Data containers
class RetentionData:

    def __init__(self, df):
        uniq = list(pd.unique(df["smiles"]))
        pos = {s: i for i, s in enumerate(uniq)}
        self.tokens = [encode(s) for s in uniq]
        self.mol_idx = torch.tensor([pos[s] for s in df["smiles"]], dtype=torch.long)
        self.cond = condition_tensor(df)
        self.y = torch.tensor(k_to_y(df["k"]), dtype=torch.float32)
        self.rows_of = [[] for _ in uniq]
        for r, m in enumerate(self.mol_idx.tolist()):
            self.rows_of[m].append(r)
    def __len__(self): return len(self.y)

def pad(tokens):
    lengths = torch.tensor([len(t) for t in tokens])
    return pad_sequence(tokens, batch_first=True, padding_value=PAD), lengths

train_ds, val_ds = RetentionData(train_df), RetentionData(val_df)

# RNN model
class SmilesRNN(nn.Module):
    def __init__(self, vocab_size, n_cond, cell="gru", embed_dim=32, hidden=64, layers=1,
                 head=64, dropout=0.2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        rnn_cls = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn_cls(embed_dim, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * hidden + n_cond, head), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(head, 1))

    def encode(self, tokens, lengths):

        x = self.drop(self.embed(tokens))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=tokens.size(1))
        mask = (tokens != PAD).unsqueeze(-1).float()
        return (out * mask).sum(1) / mask.sum(1).clamp(min=1)

    def predict_rows(self, mol_vectors, cond):

        return self.head(torch.cat([self.drop(mol_vectors), cond], dim=1)).squeeze(-1)

def n_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

@torch.no_grad()
def predict(model, ds, chunk=512):

    model.eval()
    order = np.argsort([len(t) for t in ds.tokens])
    vecs = None
    for i in range(0, len(order), chunk):
        idx = order[i:i + chunk]
        tok, lens = pad([ds.tokens[j] for j in idx])
        v = model.encode(tok.to(DEVICE), lens).cpu()
        if vecs is None:
            vecs = torch.zeros(len(ds.tokens), v.size(1))
        vecs[torch.as_tensor(idx)] = v
    out = []
    for i in range(0, len(ds), 8192):
        rows = slice(i, i + 8192)
        out.append(model.predict_rows(vecs[ds.mol_idx[rows]].to(DEVICE), ds.cond[rows].to(DEVICE)).cpu())
    return torch.cat(out).numpy()

def rmse(y, p): return float(np.sqrt(mean_squared_error(y, p)))

def fit(params, max_epochs, trial=None, verbose=False):

    set_seed(SEED)
    model = SmilesRNN(len(vocab), N_COND, cell=params["cell"], embed_dim=params["embed_dim"],
                      hidden=params["hidden"], layers=params["layers"], head=params["head"],
                      dropout=params["dropout"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    loss_fn = nn.MSELoss()
    y_val = val_ds.y.numpy()
    n_mol = len(train_ds.tokens)
    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(max_epochs):
        model.train()
        total = 0.0
        perm = np.random.permutation(n_mol)
        for i in range(0, n_mol, MOLS_PER_BATCH):
            mols = perm[i:i + MOLS_PER_BATCH]
            tok, lens = pad([train_ds.tokens[m] for m in mols])

            rows = torch.tensor([r for m in mols for r in train_ds.rows_of[m]])
            local = torch.tensor([j for j, m in enumerate(mols) for _ in train_ds.rows_of[m]])
            opt.zero_grad()
            vecs = model.encode(tok.to(DEVICE), lens)
            pred = model.predict_rows(vecs[local.to(DEVICE)], train_ds.cond[rows].to(DEVICE))
            loss = loss_fn(pred, train_ds.y[rows].to(DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * len(rows)
        val_rmse = rmse(y_val, predict(model, val_ds))
        history.append((float(np.sqrt(total / len(train_ds))), val_rmse))
        sched.step(val_rmse)
        if val_rmse < best - 1e-4:
            best, wait = val_rmse, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if verbose and epoch % 20 == 0:
            print(f"epoch {epoch:3d}  train RMSE {history[-1][0]:.3f}  val RMSE {val_rmse:.3f}")
        if trial is not None:
            trial.report(val_rmse, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if wait >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, best, history

# Hyperparameter search
def objective(trial):
    params = {
        "cell":         trial.suggest_categorical("cell", ["gru", "lstm"]),
        "embed_dim":    trial.suggest_categorical("embed_dim", [16, 32, 64]),
        "hidden":       trial.suggest_categorical("hidden", [32, 64, 128]),
        "layers":       trial.suggest_int("layers", 1, 2),
        "head":         trial.suggest_categorical("head", [32, 64, 128]),
        "dropout":      trial.suggest_float("dropout", 0.0, 0.5),
        "lr":           trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
    }
    _, best, _ = fit(params, TUNE_EPOCHS, trial=trial)
    return best

study = optuna.create_study(direction="minimize",
                            sampler=optuna.samplers.TPESampler(seed=SEED),
                            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=15))
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

best_params = study.best_params
print("best validation RMSE during tuning:", round(study.best_value, 4))
print("best hyperparameters:", best_params)
trials_table = study.trials_dataframe().sort_values("value")
trials_table.to_csv(f"{OUT_PREFIX}_optuna_trials.csv", index=False)

# Final training
model, best_val, history = fit(best_params, FINAL_EPOCHS, verbose=True)
print(f"stopped after {len(history)} epochs; best val RMSE {best_val:.4f}; "
      f"{n_parameters(model):,} trainable parameters for {len(train_ds):,} training rows "
      f"({train_df['smiles'].nunique()} molecules)")
torch.save({"state_dict": model.state_dict(), "params": best_params, "vocab": vocab,
            "cond_cols": COND_COLS, "cond_mu": cond_mu.to_dict(), "cond_sd": cond_sd.to_dict()},
           f"{OUT_PREFIX}_model.pt")

# Learning curve
h = np.array(history)
plt.figure(figsize=(5, 3.5))
plt.plot(h[:, 0], label="train"); plt.plot(h[:, 1], label="validation")
plt.xlabel("epoch"); plt.ylabel("RMSE in log(1 + k)"); plt.title("RNN learning curve"); plt.legend()
plt.tight_layout(); plt.savefig(f"{OUT_PREFIX}_learning_curve.png", dpi=200); plt.show()

# Evaluation
def regression_metrics(k_true, k_pred):
    yt, yp = k_to_y(k_true), k_to_y(k_pred)
    return {"RMSE_log1pk": rmse(yt, yp), "MAE_log1pk": float(mean_absolute_error(yt, yp)),
            "R2_log1pk": float(r2_score(yt, yp)), "MAE_k": float(mean_absolute_error(k_true, k_pred))}

def column_selection(pred_df, max_pairs=None, seed=SEED):

    counts = pred_df.groupby("smiles")["method_id"].nunique()
    sub = pred_df[pred_df["smiles"].isin(counts[counts >= 2].index)]
    if sub.empty:
        return {"n_pairs": 0}
    T = sub.pivot_table(index="smiles", columns="method_id", values="k_true").to_numpy()
    P = sub.pivot_table(index="smiles", columns="method_id", values="k_pred").to_numpy()
    n = len(T)
    rng = np.random.RandomState(seed)
    if max_pairs is None or n * (n - 1) // 2 <= max_pairs:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        pairs = set()
        for _ in range(50 * max_pairs):
            if len(pairs) >= max_pairs: break
            i, j = rng.randint(n), rng.randint(n)

            if i < j and np.sum(~np.isnan(T[i]) & ~np.isnan(T[j])) >= 2:
                pairs.add((i, j))
        pairs = sorted(pairs)
    top1 = top3 = captured = chance = used = 0
    for i, j in pairs:
        shared = ~np.isnan(T[i]) & ~np.isnan(T[j])
        if shared.sum() < 2:
            continue
        gap_true = np.abs(T[i, shared] - T[j, shared])
        gap_pred = np.abs(P[i, shared] - P[j, shared])
        if gap_true.max() <= 0:
            continue
        choice = int(np.argmax(gap_pred))
        top1 += int(gap_true[choice] == gap_true.max())
        top3 += int(gap_true.max() in gap_true[np.argsort(gap_pred)[-3:]])
        captured += gap_true[choice] / gap_true.max()
        chance += 1.0 / shared.sum()
        used += 1
    if used == 0:
        return {"n_pairs": 0}
    return {"n_pairs": used, "top1_accuracy": top1 / used, "top3_accuracy": top3 / used,
            "gap_captured": captured / used, "random_top1": chance / used}

test_df = load_table(TEST_FILE)
test_ds = RetentionData(test_df)
unk_rate = np.mean([(t == UNK).any().item() for t in test_ds.tokens])
print(f"test structures containing a token never seen in training: {100 * unk_rate:.1f} %")

results, preds = {}, {}
for name, df, ds in [("train", train_df, train_ds), ("val", val_df, val_ds), ("test", test_df, test_ds)]:
    out = df[["method_id", "smiles"] + [c for c in ("column_name", "compound_id") if c in df.columns]].copy()
    out["k_true"] = df["k"].to_numpy(dtype=float)
    out["k_pred"] = y_to_k(predict(model, ds))
    out.to_csv(f"{OUT_PREFIX}_predictions_{name}.csv", index=False)
    preds[name] = out
    results[name] = {**regression_metrics(out["k_true"], out["k_pred"]),
                     **column_selection(out, max_pairs=MAX_TEST_PAIRS)}

metrics_table = pd.DataFrame(results).T
metrics_table.to_csv(f"{OUT_PREFIX}_metrics.csv")
json.dump({"best_params": best_params, "n_parameters": n_parameters(model), "metrics": results},
          open(f"{OUT_PREFIX}_summary.json", "w"), indent=1)

# Measured vs predicted
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
lim = max(k_to_y(p["k_true"]).max() for p in preds.values()) * 1.05
for ax, (name, p) in zip(axes, preds.items()):
    if len(p) > 20000:
        p = p.sample(20000, random_state=SEED)
    ax.scatter(k_to_y(p["k_true"]), k_to_y(p["k_pred"]), s=5, alpha=0.3)
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    r = results[name]
    ax.set_title(f"{name}:  RMSE {r['RMSE_log1pk']:.2f},  R$^2$ {r['R2_log1pk']:.2f}")
    ax.set_xlabel("measured log(1 + k)")
axes[0].set_ylabel("predicted log(1 + k)")
fig.suptitle("RNN: measured vs predicted retention factor")
plt.tight_layout(); plt.savefig(f"{OUT_PREFIX}_parity.png", dpi=200); plt.show()

# Test error by setup
per_setup = (preds["test"].groupby("method_id")
             .apply(lambda g: pd.Series({"n": len(g), "MAE_k": mean_absolute_error(g["k_true"], g["k_pred"])}))
             .sort_values("MAE_k"))
per_setup.to_csv(f"{OUT_PREFIX}_test_error_by_setup.csv")

row = {"model": "RNN (bidirectional " + best_params["cell"].upper() + ")", "parameters": n_parameters(model)}
for split in ("val", "test"):
    for key in ("RMSE_log1pk", "MAE_log1pk", "R2_log1pk", "MAE_k", "top1_accuracy", "top3_accuracy",
                "gap_captured", "random_top1", "n_pairs"):
        row[f"{split}_{key}"] = results[split].get(key, np.nan)
pd.DataFrame([row]).to_csv(f"{OUT_PREFIX}_summary_table.csv", index=False)

print("RNN summary")
print(f"  model: bidirectional {best_params['cell'].upper()}, {n_parameters(model):,} parameters, "
      f"{len(history)} epochs, Optuna {N_TRIALS} trials")
print("  hyperparameters:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in best_params.items()})
for split in ("train", "val", "test"):
    r = results[split]
    print(f"  {split:5s}: RMSE {r['RMSE_log1pk']:.3f}  MAE {r['MAE_log1pk']:.3f}  R2 {r['R2_log1pk']:.3f}  "
          f"(log(1+k) units) | column choice correct {r.get('top1_accuracy', float('nan')):.1%} "
          f"of {r.get('n_pairs', 0):,} pairs (random {r.get('random_top1', float('nan')):.1%})")
