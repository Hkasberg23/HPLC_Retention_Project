"""RetentionDataModel: turns the MCMRT and RepoRT retention-time datasets into one
consistent, model-ready structure for downstream models. It makes no predictions.

Self-contained: this file needs only numpy, pandas and openpyxl, so it can be imported as a
module or pasted straight into a notebook cell. (smiles_graph.py is used for the optional SMILES
check if it can be found; otherwise that check is skipped and logged.)

What it does
------------
1. Loads the raw sources
   * MCMRT (ScienceDB 10.57760/sciencedb.15823): 30 workbooks "Dataset NN.xlsx", each with an
     "RT" sheet (compounds, SMILES, k, RT) and an "LC setups" sheet (column, eluents, gradient).
   * RepoRT (github.com/michaelwitting/RepoRT): per dataset NNNN the files
     NNNN_rtdata_canonical_success.tsv, NNNN_metadata.tsv, NNNN_gradient.tsv, NNNN_info.tsv,
     plus resources/hsm_database and resources/tanaka_database for column chemistry.
2. Harmonises every chromatographic method into one schema (column, eluents, additives in mM,
   pH, temperature, flow, gradient program, dead time t0).
3. Computes the retention factor k = (RT - t0) / t0 for every measurement (t0 from the source,
   or from column geometry when missing).
4. Attaches column descriptors (HSM: H, S*, A, B, C(2.8), C(7.0), k_EB; Tanaka: kPB, aCH2, aT/O,
   aC/P, aB/P 2.7 / 7.6; USP class) and gradient summaries (start/end % organic, gradient
   time, slope, steepness relative to t0).
5. Cleans: method type filter, implausible RT, conflicting duplicates, METLIN SMRT
   non-retained cluster, optional SMILES/formula validation.
6. Assigns reproducible splits (by molecule constitution; optional held-out methods).
7. Serves the data to other models: flat tables, per-column fine-tuning sets, CSV export, and an
   optional PyTorch Dataset with a pluggable SMILES featuriser.

Usage
-----
    dm = RetentionDataModel(mcmrt_dir="data/mcmrt_raw", report_dir="data/report")
    dm.build()                                   # load -> harmonise -> clean -> split
    print(dm.summary())

    pre = dm.pretraining_set()                   # MCMRT records (SMILES, RT, t0, k, conditions)
    ft = dm.finetuning_set()                     # all RepoRT records
    beh = dm.finetuning_set(column="Waters ACQUITY UPLC BEH C18")
    per_col = dm.by_column(min_records=500)      # {column name: DataFrame}
    X, mask = dm.condition_matrix(beh)           # numeric column + mobile-phase features
    dm.save("data/organized")                    # records / methods / columns / compounds CSVs
    ds = dm.torch_dataset(beh, featurizer=my_smiles_to_tensor, target="k")   # optional

Relative data paths are looked up in the current folder, the folder of this file, and an
"hplc_retention" subfolder of either, so running from the project's parent folder works too.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

try:
    ROOT = Path(__file__).resolve().parent
except NameError:          # pasted into a notebook cell
    ROOT = Path.cwd()


def _find_path(p) -> Path:
    """Resolve a relative data path against the usual places; first existing one wins."""
    p = Path(p)
    if p.is_absolute():
        return p
    for base in (Path.cwd(), ROOT, Path.cwd() / "hplc_retention", ROOT / "hplc_retention"):
        if (base / p).exists():
            return base / p
    return Path.cwd() / p


# =============================================================================
# Chromatography helpers (units, pH, column databases, gradient programs)
# =============================================================================
ORGANICS = ["meoh", "acn", "iproh", "acetone"]
NONPOLAR = ["hex", "chcl3", "ch2cl2", "hept"]          # normal-phase solvents
SOLVENTS = ["h2o"] + ORGANICS + NONPOLAR

# additive -> (molar mass g/mol, density g/mL of the neat reagent or None for solids,
#              mass fraction of active compound in the commercial reagent)
ADDITIVES = {
    "formic": (46.03, 1.22, 0.98), "acetic": (60.05, 1.049, 1.0),
    "trifluoroacetic": (114.02, 1.489, 1.0), "phosphor": (98.0, 1.685, 0.85),
    "heptafluorobutyric": (214.04, 1.645, 1.0), "medronic": (176.0, None, 1.0),
    "nh4ac": (77.08, None, 1.0), "nh4form": (63.06, None, 1.0), "nh4carb": (96.09, None, 1.0),
    "nh4bicarb": (79.06, None, 1.0), "nh4f": (37.04, None, 1.0),
    "nh4oh": (17.03, 0.90, 0.28),                       # 28 % ammonia solution
    "trieth": (101.19, 0.726, 1.0), "triprop": (143.27, 0.753, 1.0),
    "tribut": (185.36, 0.778, 1.0), "nndimethylhex": (129.24, 0.744, 1.0),
}
ADDITIVE_GROUPS = {
    "formic_acid": ["formic"], "acetic_acid": ["acetic"],
    "strong_acid": ["trifluoroacetic", "phosphor", "heptafluorobutyric", "medronic"],
    "nh4_formate": ["nh4form"], "nh4_acetate": ["nh4ac"], "nh4_carbonate": ["nh4carb", "nh4bicarb"],
    "nh4_fluoride": ["nh4f"], "ammonia": ["nh4oh"],
    "alkylamine": ["trieth", "triprop", "tribut", "nndimethylhex"],
}
HSM_KEYS = ["H", "S*", "A", "B", "C (pH 2.8)", "C (pH 7.0)", "EB retention factor"]
TANAKA_KEYS = ["kPB", "αCH2", "αT/O", "αC/P", "αB/P", "αB/P.1"]

# vendor / RepoRT names -> closest HSM/Tanaka entry (same bonded phase, other hardware/particle)
COLUMN_ALIASES = {
    "Waters ACQUITY Premier HSS T3": "Waters ACQUITY UPLC HSS T3",
    "Waters ACQUITY Premier BEH C18": "Waters ACQUITY UPLC BEH C18",
    "Waters XSelect HSS T3 XP": "Waters ACQUITY UPLC HSS T3",
    "Waters XSelect HSS T3": "Waters ACQUITY UPLC HSS T3",
    "Waters CORTECS UPLC C18": "Waters CORTECS C18",
    "Agilent ZORBAX RRHD Eclipse Plus C18": "Agilent ZORBAX Eclipse Plus C18",
    "GL Sciences Inertsil ODS-4": "GL Science Inertsil ODS-4",
    "Thermo Scientific Acclaim RSLC 120 C18": "Thermo Scientific Acclaim 120 C18",
}

# MCMRT column labels -> standard vendor names used by RepoRT and the HSM/Tanaka databases
MCMRT_COLUMNS = {
    "ACQUITY PRIMER HSS T3": ("Waters ACQUITY Premier HSS T3", "L1"),
    "Acclaim RSLC 120 C18": ("Thermo Scientific Acclaim RSLC 120 C18", "L1"),
    "Thermo Hypersil GOLD": ("Thermo Scientific Hypersil GOLD", "L1"),
    "ACQUITY BEH C18": ("Waters ACQUITY UPLC BEH C18", "L1"),
    "ACQUITY UPLC HSS T3": ("Waters ACQUITY UPLC HSS T3", "L1"),
    "Acclaim 120 C18": ("Thermo Scientific Acclaim 120 C18", "L1"),
}


def _num(v):
    v = pd.to_numeric(v, errors="coerce")
    return float(v) if v is not None and np.isfinite(v) else None


def additive_mM(name: str, value, unit) -> float:
    """Convert an additive amount to mM. % is v/v for liquids and w/v for solids."""
    v = _num(value)
    if v is None or v <= 0:
        return 0.0
    u = unit.strip() if isinstance(unit, str) else ""
    mm, dens, frac = ADDITIVES.get(name, (100.0, None, 1.0))
    if u in ("mM", ""):
        if u == "" and v < 1.0 and name in ("formic", "acetic", "trifluoroacetic", "phosphor",
                                            "heptafluorobutyric", "nh4oh"):
            u = "%"          # unit missing, value clearly a percentage (e.g. 0.1)
        else:
            return v
    if u in ("µM", "uM"):
        return v / 1000.0
    if u == "M":
        return v * 1000.0
    if u == "%":
        return v * 10.0 * (dens if dens else 1.0) * frac / mm * 1000.0
    return v


_PKA = {"formic": 3.75, "acetic": 4.76, "trifluoroacetic": 0.23, "phosphor": 2.15,
        "heptafluorobutyric": 0.4, "medronic": 1.6, "hf": 3.17, "nh4": 9.25, "amine": 10.7, "co2": 6.35}


def estimate_ph(add_mM: dict) -> float:
    """Aqueous pH from a charge balance over the additives (activities ignored)."""
    c = {k: add_mM.get(k, 0.0) / 1000.0 for k in ADDITIVES}
    acids = {"formic": c["formic"] + c["nh4form"], "acetic": c["acetic"] + c["nh4ac"],
             "trifluoroacetic": c["trifluoroacetic"], "phosphor": c["phosphor"],
             "heptafluorobutyric": c["heptafluorobutyric"], "medronic": c["medronic"],
             "hf": c["nh4f"], "co2": c["nh4bicarb"] + c["nh4carb"]}
    nh3 = c["nh4form"] + c["nh4ac"] + c["nh4oh"] + c["nh4bicarb"] + 2 * c["nh4carb"] + c["nh4f"]
    amine = c["trieth"] + c["triprop"] + c["tribut"] + c["nndimethylhex"]
    if sum(acids.values()) + nh3 + amine == 0:
        return 7.0

    def balance(ph):
        h = 10.0 ** -ph
        pos = h + nh3 * h / (h + 10 ** -_PKA["nh4"]) + amine * h / (h + 10 ** -_PKA["amine"])
        neg = 1e-14 / h + sum(tot * 10 ** -_PKA[k] / (10 ** -_PKA[k] + h) for k, tot in acids.items())
        return pos - neg

    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if balance(mid) > 0 else (lo, mid)
    return round(0.5 * (lo + hi), 2)


def geometric_t0(length_mm, id_mm, flow_ml_min, porosity=0.637):
    """Dead time from column geometry, t0 = eps * pi r^2 L / F (RepoRT uses eps ~= 2/pi)."""
    L, d, F = _num(length_mm), _num(id_mm), _num(flow_ml_min)
    if not (L and d and F and L > 0 and d > 0 and F > 0):
        return None
    return porosity * math.pi * (d / 2) ** 2 * L / 1000.0 / F


def eluent_organic(el: dict) -> tuple[float, dict]:
    """Organic volume fraction of one eluent and its organic composition."""
    vols = {s: float(el.get(s, 0.0) or 0.0) for s in SOLVENTS}
    tot = sum(vols.values())
    if tot <= 0:
        return 0.0, {}
    org = {s: vols[s] / tot for s in ORGANICS if vols[s] > 0}
    return sum(org.values()), org


def phi_profile(method: dict):
    """(t_min, phi, flow) of the pump program; phi = organic volume fraction."""
    g = np.asarray(method["gradient"], dtype=float)
    pct = np.nan_to_num(g[:, 1:5])
    s = pct.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    org = np.array([eluent_organic(method["eluents"].get(ch, {}))[0] for ch in "ABCD"])
    return g[:, 0], (pct / s) @ org, g[:, 5]


def elution_program(method: dict):
    """Pump program up to the end of the final strong-solvent hold (re-equilibration removed)."""
    t, phi, flow = phi_profile(method)
    o = np.argsort(t, kind="stable")
    t, phi, flow = t[o], phi[o], flow[o]
    flow = np.where(np.isfinite(flow) & (flow > 0), flow, np.nan)
    if np.isnan(flow).all():
        flow[:] = float(method.get("flow_ml_min") or 0.3)
    flow = pd.Series(flow).ffill().bfill().to_numpy()
    cut = len(t)
    for i in range(int(np.argmax(phi)) + 1, len(t)):
        if phi[i] < phi[i - 1] - 0.005:
            cut = i
            break
    return t[:cut], phi[:cut], flow[:cut]


def organic_mix(method: dict) -> dict:
    """Time-averaged composition of the organic part of the mobile phase."""
    w = np.nan_to_num(np.asarray(method["gradient"], dtype=float)[:, 1:5]).mean(0)
    mix = {s: 0.0 for s in ORGANICS}
    for ch, wc in zip("ABCD", w):
        for s, f in eluent_organic(method["eluents"].get(ch, {}))[1].items():
            mix[s] += wc * f
    tot = sum(mix.values())
    return {s: (v / tot if tot > 0 else 0.0) for s, v in mix.items()}


def mobile_phase_additives(method: dict) -> dict:
    """Usage-weighted additive concentrations (mM) over the eluents of the program."""
    w = np.nan_to_num(np.asarray(method["gradient"], dtype=float)[:, 1:5]).mean(0)
    w = w / w.sum() if w.sum() > 0 else np.array([1.0, 0, 0, 0])
    out = {k: 0.0 for k in ADDITIVES}
    for ch, wc in zip("ABCD", w):
        el = method["eluents"].get(ch, {})
        for k in ADDITIVES:
            out[k] += wc * float(el.get(f"{k}_mM", 0.0) or 0.0)
    return out


def aqueous_ph(method: dict) -> tuple[float, str]:
    """pH of the most aqueous eluent: stated value if present, else estimated from additives."""
    els = [e for e in (method["eluents"].get(ch) for ch in "ABCD") if e]
    if not els:
        return 7.0, "default"
    best = max(els, key=lambda e: float(e.get("h2o", 0.0) or 0.0))
    ph = _num(best.get("pH"))
    if ph is not None and 0 < ph < 14:
        return ph, "stated"
    return estimate_ph({k: float(best.get(f"{k}_mM", 0.0) or 0.0) for k in ADDITIVES}), "estimated"


class ColumnDB:
    """HSM and Tanaka column-chemistry databases shipped with RepoRT (resources/)."""

    def __init__(self, resources_dir: Path):
        def load(p):
            if not p.exists():
                return pd.DataFrame()
            d = pd.read_csv(p, sep="\t", encoding="utf-8").dropna(subset=["name_normalized"])
            d["name_normalized"] = d["name_normalized"].astype(str).str.strip()
            return d.drop_duplicates("name_normalized").set_index("name_normalized")
        self.hsm = load(resources_dir / "hsm_database" / "hsm_database.tsv")
        self.tan = load(resources_dir / "tanaka_database" / "tanaka_database.tsv")
        self._lh = {k.lower(): k for k in self.hsm.index}
        self._lt = {k.lower(): k for k in self.tan.index}

    def lookup(self, name):
        """(hsm dict | None, tanaka dict | None, usp code | None, matched database name)."""
        if not isinstance(name, str) or not name.strip() or name.strip().lower() == "nan":
            return None, None, None, None
        h_row = t_row = matched = None
        for c in (name.strip(), COLUMN_ALIASES.get(name.strip(), "")):
            if not c:
                continue
            if h_row is None and c.lower() in self._lh:
                h_row = self.hsm.loc[self._lh[c.lower()]]
                matched = matched or self._lh[c.lower()]
            if t_row is None and c.lower() in self._lt:
                t_row = self.tan.loc[self._lt[c.lower()]]
                matched = matched or self._lt[c.lower()]
        h = None if h_row is None else {k: _num(h_row.get(k)) for k in HSM_KEYS}
        t = None if t_row is None else {k: _num(t_row.get(k)) for k in TANAKA_KEYS}
        h = None if h is not None and all(v is None for v in h.values()) else h
        t = None if t is not None and all(v is None for v in t.values()) else t
        usp = next((r.get("usp code").strip() for r in (h_row, t_row)
                    if r is not None and isinstance(r.get("usp code"), str) and r.get("usp code").strip()), None)
        return h, t, usp, matched


# =============================================================================
# Data model
# =============================================================================
@dataclass
class DataConfig:
    """Processing rules. Defaults reproduce the choices documented in README.md."""
    method_types: tuple = ("RP",)            # RepoRT info.tsv method.type values to keep
    exclude_nonpolar_solvents: bool = True   # drop normal-phase eluents (hexane, CHCl3, ...)
    min_rt_over_t0: float = 0.5              # drop RT < 0.5 * t0 (bad t0 or bad entry)
    duplicate_rel_tol: float = 0.05          # same structure twice in one method: average if the
    duplicate_abs_tol_min: float = 0.1       #   spread <= max(5 %, 0.1 min), else drop all copies
    drop_smrt_nonretained: bool = True       # METLIN SMRT (RepoRT 0186) RT < 5 min cluster
    validate_smiles: bool = True             # parse SMILES and compare with the source formula
    test_fraction: float = 0.10              # molecule-level split fractions
    val_fraction: float = 0.10
    exact_split: bool = False                # True: hit the fractions in ROWS as exactly as possible,
                                             #   separately for MCMRT and RepoRT (molecules still never
                                             #   straddle splits; MCMRT's labels carry over to RepoRT)
    heldout_method_fraction: float = 0.10    # whole RepoRT datasets held out (0 = none)
    never_hold_out: tuple = ("RepoRT_0186",)


@dataclass
class _Built:
    methods: dict = field(default_factory=dict)
    records: pd.DataFrame | None = None
    log: list = field(default_factory=list)


class RetentionDataModel:
    def __init__(self, mcmrt_dir="data/mcmrt_raw", report_dir="data/report", config: DataConfig | None = None,
                 verbose: bool = True):
        self.mcmrt_dir = _find_path(mcmrt_dir)
        self.report_dir = _find_path(report_dir)
        self.cfg = config or DataConfig()
        self.verbose = verbose
        self.columns_db = ColumnDB(self.report_dir / "resources")
        self._b = _Built()

    def _log(self, msg: str):
        self._b.log.append(msg)
        if self.verbose:
            print(msg, flush=True)

    def _step(self, msg: str):
        if self.verbose:
            print(f"-> {msg}", flush=True)

    def __repr__(self):
        if self._b.records is None:
            return (f"RetentionDataModel (not built yet; call .build())\n  MCMRT:  {self.mcmrt_dir}\n"
                    f"  RepoRT: {self.report_dir}")
        r = self._b.records
        return (f"RetentionDataModel: {len(r)} records, {r['smiles'].nunique()} structures, "
                f"{len(self._b.methods)} methods, {r['column_name'].nunique()} columns\n"
                f"  splits: " + ", ".join(f"{k}={v}" for k, v in r["split"].value_counts().items()))

    # ================================================================== pipeline
    def build(self) -> "RetentionDataModel":
        """Load both sources, harmonise, clean, validate, split. Returns self."""
        self._b = _Built()
        has_m = self.mcmrt_dir.exists() and any(self.mcmrt_dir.glob("Dataset *.xlsx"))
        has_r = (self.report_dir / "processed_data").exists()
        if not has_m and not has_r:
            raise FileNotFoundError(
                f"no data found.\n  MCMRT looked in:  {self.mcmrt_dir}\n  RepoRT looked in: {self.report_dir}\n"
                "Pass the folders explicitly, e.g. RetentionDataModel(r'C:/.../hplc_retention/data/mcmrt_raw', "
                "r'C:/.../hplc_retention/data/report'), or run download_data.py first.")
        self._step(f"loading MCMRT from {self.mcmrt_dir}")
        m1, r1 = self._load_mcmrt() if has_m else ([], pd.DataFrame())
        self._step(f"loading RepoRT from {self.report_dir} (about 30 s)")
        m2, r2 = self._load_report() if has_r else ([], pd.DataFrame())
        self._b.methods = {m["method_id"]: m for m in m1 + m2}
        rec = pd.concat([r1, r2], ignore_index=True)
        self._step("cleaning")
        rec = self._clean(rec)
        if self.cfg.validate_smiles:
            self._step("validating SMILES against source formulas (about 30 s)")
            rec = self._validate_smiles(rec)
        self._step("assigning splits")
        rec = self._split(rec)
        self._b.methods = {k: v for k, v in self._b.methods.items() if k in set(rec["method_id"])}
        self._step("attaching column, mobile-phase and gradient descriptors")
        self._b.records = self._attach_conditions(rec)
        if self.verbose:
            print("done:", repr(self), flush=True)
        return self

    # ------------------------------------------------------------------ MCMRT
    @staticmethod
    def _parse_eluent(text: str) -> dict:
        t = " ".join(str(text).split())
        el: dict = {}
        m = re.match(r"(?i)water/(methanol|acetonitrile)\s*=\s*(\d+)\s*:\s*(\d+)", t)
        if m:
            org = "meoh" if m.group(1).lower() == "methanol" else "acn"
            el["h2o"], el[org] = float(m.group(2)), float(m.group(3))
        elif re.match(r"(?i)water", t):
            el["h2o"] = 100.0
        elif re.match(r"(?i)methanol", t):
            el["meoh"] = 100.0
        elif re.match(r"(?i)acetonitrile", t):
            el["acn"] = 100.0
        else:
            raise ValueError(f"unrecognised eluent: {t}")
        for pat, name, unit in [(r"([\d.]+)\s*%\s*formic acid", "formic", "%"),
                                (r"([\d.]+)\s*%\s*acetic acid", "acetic", "%"),
                                (r"([\d.]+)\s*mM\s*ammonium formate", "nh4form", "mM"),
                                (r"([\d.]+)\s*mM\s*ammonium acetate", "nh4ac", "mM")]:
            m = re.search(pat, t, flags=re.I)
            if m:
                el[f"{name}_mM"] = additive_mM(name, float(m.group(1)), unit)
        return el

    def _load_mcmrt(self):
        import openpyxl
        methods, rows = [], []
        for p in sorted(self.mcmrt_dir.glob("Dataset *.xlsx")):
            nn = p.stem.split()[-1]
            mid = f"MCMRT_{nn}"
            wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
            setup = [[("" if v is None else str(v).strip()) for v in r]
                     for r in wb["LC setups"].iter_rows(values_only=True)]
            kv = {" ".join(r[0].split()): r[1] for r in setup if r and r[0]}
            grad = [[float(r[1]), 100.0 - float(r[3]), float(r[3]), 0.0, 0.0, float(r[2])]
                    for r in setup if r and not r[0] and r[1] and re.match(r"^[\d.]+$", r[1])]
            label = " ".join(kv["Analytical column"].replace("with VanGuard", "").split())
            col_name, usp = MCMRT_COLUMNS.get(label, (label, ""))
            dims = [float(x) for x in re.findall(r"[\d.]+", kv["Column dimensions"].split(",")[0])]
            particle = re.findall(r"([\d.]+)\s*[μµu]m", kv["Column dimensions"])
            methods.append({
                "method_id": mid, "source": "MCMRT", "dataset_id": nn, "method_type": "RP",
                "column_name": col_name, "column_label": kv["Analytical column"].replace("\n", " "),
                "usp_code": usp, "length_mm": max(dims), "id_mm": min(dims),
                "particle_um": float(particle[0]) if particle else None,
                "temperature_c": float(kv["Column temperature (°C)"]),
                "t0_min": float(kv["Dead time (min)"]), "t0_source": "measured",
                "eluents": {"A": self._parse_eluent(kv["Mobile phase A"]),
                            "B": self._parse_eluent(kv["Mobile phase B"])},
                "gradient": grad, "flow_ml_min": grad[0][5], "instrument": "MCMRT",
            })
            for r in wb["RT"].iter_rows(min_row=2, values_only=True):
                if r[0] is None or r[6] is None or r[9] is None:
                    continue
                rows.append({"source": "MCMRT", "method_id": mid,
                             "compound_id": f"MCMRT_{int(float(r[0])):03d}",
                             "name": str(r[1]).strip(), "formula": str(r[3]).strip(),
                             "smiles": str(r[6]).replace("\xa0", "").strip(),
                             "inchi": str(r[7] or "").strip(), "rt_min": float(r[9]),
                             "k_reported": pd.to_numeric(r[8], errors="coerce")})
        df = pd.DataFrame(rows)
        self._log(f"MCMRT: {len(methods)} methods, {len(df)} records")
        return methods, df

    # ------------------------------------------------------------------ RepoRT
    @staticmethod
    def _report_eluents(md: pd.Series) -> dict:
        els = {}
        for ch in "ABCD":
            el = {}
            for s in SOLVENTS:
                v = _num(md.get(f"eluent.{ch}.{s}"))
                if v and v > 0:
                    el[s] = v
            for a in ADDITIVES:
                mm = additive_mM(a, md.get(f"eluent.{ch}.{a}"), md.get(f"eluent.{ch}.{a}.unit"))
                if mm > 0:
                    el[f"{a}_mM"] = mm
            ph = _num(md.get(f"eluent.{ch}.pH"))
            if ph and 0 < ph < 14:
                el["pH"] = ph
            if el:
                els[ch] = el
        return els

    @staticmethod
    def _report_gradient(path: Path, md: pd.Series, rt_max: float):
        fl0 = _num(md.get("column.flowrate"))
        if path.exists():
            g = pd.read_csv(path, sep="\t", encoding="utf-8")
            cols = {c.split(" ")[0].strip().lower(): c for c in g.columns}
            if "t" in cols and len(g):
                out = []
                for _, r in g.iterrows():
                    t = _num(r[cols["t"]])
                    if t is None:
                        continue
                    pct = [(_num(r[cols[ch]]) or 0.0) if ch in cols else 0.0 for ch in "abcd"]
                    fl = _num(r[cols["flow"]]) if "flow" in cols else None
                    out.append([t] + pct + [fl if fl and fl > 0 else (fl0 or np.nan)])
                if out and sum(out[0][1:5]) > 0:
                    if len(out) == 1:   # one row = isocratic
                        out.append([max(rt_max * 2, out[0][0] + 1)] + out[0][1:])
                    return out, "table"
        start = [_num(md.get(f"gradient.start.{c}")) or 0.0 for c in "ABCD"]
        end = [_num(md.get(f"gradient.end.{c}")) or 0.0 for c in "ABCD"]
        if sum(start) > 0 and np.allclose(start, end) and fl0:
            return [[0.0] + start + [fl0], [max(rt_max * 2, 1.0)] + start + [fl0]], "isocratic"
        return None, "missing"

    def _load_report(self):
        P = self.report_dir / "processed_data"
        methods, frames, skipped = [], [], {}
        for d in sorted(p for p in P.iterdir() if p.is_dir()):
            i = d.name
            f_rt, f_md, f_in = (d / f"{i}_rtdata_canonical_success.tsv", d / f"{i}_metadata.tsv",
                                d / f"{i}_info.tsv")
            if not (f_rt.exists() and f_md.exists() and f_in.exists()):
                skipped.setdefault("missing files", []).append(i)
                continue
            info = pd.read_csv(f_in, sep="\t", encoding="utf-8", dtype=str).iloc[0]
            mtype = str(info.get("method.type", "")).strip()
            if mtype not in self.cfg.method_types:
                skipped.setdefault(f"method type {mtype or 'blank'}", []).append(i)
                continue
            md = pd.read_csv(f_md, sep="\t", encoding="utf-8").iloc[0]
            rt = pd.read_csv(f_rt, sep="\t", encoding="utf-8", dtype={"id": str})
            rt["rt"] = pd.to_numeric(rt["rt"], errors="coerce")
            rt = rt[np.isfinite(rt["rt"]) & (rt["rt"] > 0)]
            if rt.empty:
                skipped.setdefault("no valid RT", []).append(i)
                continue
            els = self._report_eluents(md)
            if self.cfg.exclude_nonpolar_solvents and any(el.get(s, 0) > 0 for el in els.values()
                                                          for s in NONPOLAR):
                skipped.setdefault("normal-phase solvent", []).append(i)
                continue
            grad, gsrc = self._report_gradient(d / f"{i}_gradient.tsv", md, float(rt["rt"].max()))
            if grad is None:
                skipped.setdefault("no gradient program", []).append(i)
                continue
            flow0 = grad[0][5] if np.isfinite(grad[0][5]) else _num(md.get("column.flowrate"))
            L, dia = _num(md.get("column.length")), _num(md.get("column.id"))
            t0, t0_src = _num(md.get("column.t0")), "report"
            if not (t0 and t0 > 0):
                t0, t0_src = geometric_t0(L, dia, flow0), "geometric"
            if not t0:
                skipped.setdefault("no t0 (and no geometry)", []).append(i)
                continue
            name, usp = md.get("column.name"), md.get("column.usp.code")
            methods.append({
                "method_id": f"RepoRT_{i}", "source": "RepoRT", "dataset_id": i, "method_type": mtype,
                "column_name": str(name).strip() if pd.notna(name) else "",
                "usp_code": str(usp).strip() if pd.notna(usp) else "",
                "length_mm": L, "id_mm": dia, "particle_um": _num(md.get("column.particle.size")),
                "temperature_c": _num(md.get("column.temperature")),
                "t0_min": float(t0), "t0_source": t0_src, "eluents": els, "gradient": grad,
                "gradient_source": gsrc, "flow_ml_min": flow0, "instrument": f"RepoRT_{i}",
                "dataset_name": str(info.get("name", "")),
            })
            frames.append(pd.DataFrame({
                "source": "RepoRT", "method_id": f"RepoRT_{i}", "compound_id": rt["id"],
                "name": rt["name"].astype(str), "formula": rt["formula"].astype(str),
                "smiles": rt["smiles.std"].astype(str), "inchi": rt["inchi.std"].astype(str),
                "rt_min": rt["rt"].astype(float), "k_reported": np.nan}))
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        self._log(f"RepoRT: {len(methods)} methods kept, {len(df)} records")
        for why, ids in skipped.items():
            self._log(f"  skipped {len(ids)} datasets: {why}")
        return methods, df

    # ------------------------------------------------------------------ cleaning
    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        c, n0 = self.cfg, len(df)
        df = df[df["smiles"].str.len() > 0].copy()
        df["t0_min"] = df["method_id"].map(lambda m: self._b.methods[m]["t0_min"])
        g = df.groupby(["method_id", "smiles"])["rt_min"]
        spread = g.transform("max") - g.transform("min")
        tol = np.maximum(c.duplicate_rel_tol * g.transform("median"), c.duplicate_abs_tol_min)
        bad = spread > tol
        df = df[~bad]
        agg = {k: "first" for k in df.columns if k not in ("rt_min", "method_id", "smiles")}
        agg["rt_min"] = "mean"
        df = df.groupby(["method_id", "smiles"], as_index=False).agg(agg)
        self._log(f"duplicates: {int(bad.sum())} conflicting rows dropped, rest averaged -> {len(df)} rows")
        if c.drop_smrt_nonretained:
            smrt = (df["method_id"] == "RepoRT_0186") & (df["rt_min"] < 5.0)
            df = df[~smrt]
            self._log(f"dropped {int(smrt.sum())} METLIN SMRT records with RT < 5 min")
        low = df["rt_min"] < c.min_rt_over_t0 * df["t0_min"]
        df = df[~low].copy()
        self._log(f"dropped {int(low.sum())} records with RT < {c.min_rt_over_t0} * t0")
        df["k"] = (df["rt_min"] - df["t0_min"]) / df["t0_min"]     # retention factor
        self._log(f"cleaning: {n0} -> {len(df)} records")
        return df

    @staticmethod
    def _import_smiles_graph():
        try:
            import smiles_graph
            return smiles_graph
        except ImportError:
            for base in (ROOT, Path.cwd(), Path.cwd() / "hplc_retention", ROOT / "hplc_retention"):
                if (base / "smiles_graph.py").exists():
                    sys.path.insert(0, str(base))
                    import smiles_graph
                    return smiles_graph
        return None

    def _validate_smiles(self, df: pd.DataFrame) -> pd.DataFrame:
        sg = self._import_smiles_graph()
        if sg is None:
            self._log("SMILES validation skipped: smiles_graph.py not found")
            return df

        def counts(f):
            f = re.sub(r"(\s+\d*[+-]|[+-]\d*)$", "", str(f).strip()).replace(" ", "")
            out = {}
            for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
                out[el] = out.get(el, 0) + (int(n) if n else 1)
            return out

        ref = df.drop_duplicates("smiles").set_index("smiles")["formula"]
        bad = set()
        for s, f in ref.items():
            try:
                forms = (counts(sg.formula(s)), counts(sg.formula(s, neutralize=False)))
            except Exception:  # noqa: BLE001 - unparsable SMILES
                bad.add(s)
                continue
            if "." not in s and isinstance(f, str) and counts(f) not in forms:
                bad.add(s)
        n = len(df)
        df = df[~df["smiles"].isin(bad)]
        self._log(f"SMILES validation: {len(bad)} structures failed parsing/formula check, "
                  f"{n - len(df)} records dropped")
        return df

    # ------------------------------------------------------------------ splits
    @staticmethod
    def mol_key(inchi, smiles) -> str:
        """Constitution key (InChI formula + connectivity + H layers): stereoisomers share it."""
        if isinstance(inchi, str) and inchi.startswith("InChI="):
            parts = inchi.strip().split("/")
            return "/".join([parts[1]] + [p for p in parts[2:] if p[:1] in ("c", "h")])
        return "SMILES:" + smiles

    @staticmethod
    def _h(s: str) -> float:
        return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF

    def _split(self, df: pd.DataFrame) -> pd.DataFrame:
        c = self.cfg
        df = df.copy()
        df["mol_key"] = [self.mol_key(i, s) for i, s in zip(df["inchi"], df["smiles"])]
        rep = sorted(m for m, v in self._b.methods.items() if v["source"] == "RepoRT")
        held = [m for m in rep if m not in c.never_hold_out and self._h("method:" + m) < c.heldout_method_fraction]
        if c.exact_split:
            df["split"] = self._exact_labels(df, df["method_id"].isin(held))
        else:
            u = df["mol_key"].map(self._h)
            df["split"] = np.where(u < c.test_fraction, "test",
                                   np.where(u < c.test_fraction + c.val_fraction, "val", "train"))
        df.loc[df["method_id"].isin(held), "split"] = "test_method"
        for src, g in df.groupby("source"):
            fr = g["split"].value_counts(normalize=True)
            self._log(f"{src} split: " + ", ".join(f"{k}={v:.2%}" for k, v in fr.items()))
        self._log(f"held-out methods: {len(held)}; split sizes: "
                  + ", ".join(f"{k}={v}" for k, v in df["split"].value_counts().items()))
        return df

    def _exact_labels(self, df: pd.DataFrame, held: pd.Series) -> pd.Series:
        """Molecule-level split that matches test/val fractions in rows as closely as possible.

        For each source (MCMRT first) and each of test, val: the row target is round(fraction * n).
        A subset-sum search over molecule sizes (rows per molecule) finds the reachable total
        closest to the target; molecules of each needed size are then taken in a fixed hash order.
        Molecules already labelled by an earlier source keep that label, so no molecule leaks
        between pretraining and fine-tuning splits. Rows of held-out methods are not counted.
        """
        c = self.cfg
        label: dict[str, str] = {}
        for src in ["MCMRT", "RepoRT"]:
            sub = df[(df["source"] == src) & ~held]
            if sub.empty:
                continue
            counts = sub["mol_key"].value_counts()
            n = int(counts.sum())
            need = {"test": round(c.test_fraction * n), "val": round(c.val_fraction * n)}
            for k, cnt in counts.items():            # molecules fixed by an earlier source
                if label.get(k) in need:
                    need[label[k]] -= cnt
            pool: dict[int, list] = {}               # size -> unlabelled molecules, hash order
            for k in sorted((k for k in counts.index if k not in label), key=self._h):
                pool.setdefault(int(counts[k]), []).append(k)
            for s in ("test", "val"):
                for size, take in self._subset_sum(pool, max(need[s], 0)).items():
                    for k in pool[size][:take]:
                        label[k] = s
                    pool[size] = pool[size][take:]
            for ks in pool.values():
                for k in ks:
                    label[k] = "train"
        return df["mol_key"].map(label).fillna("train")

    @staticmethod
    def _subset_sum(pool: dict, target: int) -> dict:
        """How many molecules of each size to take so the row total is closest to target."""
        if target <= 0:
            return {}
        items = []                                   # binary splitting of bounded multiplicities
        for size, ks in pool.items():
            m, p = len(ks), 1
            while m > 0:
                q = min(p, m)
                items.append((size, q))
                m -= q
                p *= 2
        limit = target + max(pool, default=0)        # allow landing just above the target
        mask = (1 << (limit + 1)) - 1
        reach = [1]                                  # reach[i]: sums possible with items[:i]
        for size, q in items:
            r = reach[-1]
            reach.append((r | (r << (size * q))) & mask)
        final = reach[-1]
        best = min((t for t in range(limit + 1) if final >> t & 1),
                   key=lambda t: (abs(t - target), t > target))
        take: dict[int, int] = {}
        for i in range(len(items), 0, -1):           # walk back through the items
            if not (reach[i - 1] >> best & 1):
                size, q = items[i - 1]
                take[size] = take.get(size, 0) + q
                best -= size * q
        return take

    # ------------------------------------------------------------------ descriptors
    @staticmethod
    def gradient_summary(m: dict) -> dict:
        t, phi, _ = elution_program(m)
        p0, p1 = float(phi[0]), float(phi.max())
        i_end = int(np.argmax(phi))
        i_start = int(np.max(np.flatnonzero(np.isclose(phi[: i_end + 1], p0))))
        tg = float(t[i_end] - t[i_start])
        slope = (p1 - p0) / tg if tg > 0 else 0.0
        return {"phi_start": p0, "phi_end": p1, "gradient_start_min": float(t[i_start]),
                "gradient_time_min": tg, "gradient_slope_per_min": slope,
                "gradient_steepness_t0": slope * m["t0_min"], "run_end_min": float(t[-1]),
                "isocratic": bool(np.allclose(phi, p0))}

    def method_row(self, m: dict) -> dict:
        h, t, usp_db, matched = self.columns_db.lookup(m.get("column_name"))
        ph, ph_src = aqueous_ph(m)
        mix = organic_mix(m)
        add = mobile_phase_additives(m)
        row = {"method_id": m["method_id"], "source": m["source"], "dataset_id": m.get("dataset_id"),
               "column_name": m.get("column_name"), "column_db_match": matched,
               "usp_code": m.get("usp_code") or usp_db or "", "length_mm": m.get("length_mm"),
               "id_mm": m.get("id_mm"), "particle_um": m.get("particle_um"),
               "temperature_c": m.get("temperature_c"), "flow_ml_min": m.get("flow_ml_min"),
               "t0_min": m["t0_min"], "t0_source": m["t0_source"], "ph": ph, "ph_source": ph_src,
               "has_hsm": h is not None, "has_tanaka": t is not None}
        row.update({f"hsm_{k}": (h or {}).get(k) for k in HSM_KEYS})
        row.update({f"tanaka_{k}": (t or {}).get(k) for k in TANAKA_KEYS})
        row.update({f"org_{s}": mix[s] for s in ORGANICS})
        row.update({f"add_{g}_mM": sum(add[a] for a in members) for g, members in ADDITIVE_GROUPS.items()})
        row.update(self.gradient_summary(m))
        row["gradient_program"] = json.dumps(m["gradient"])
        row["eluents"] = json.dumps(m["eluents"])
        return row

    def _attach_conditions(self, rec: pd.DataFrame) -> pd.DataFrame:
        mt = pd.DataFrame([self.method_row(m) for m in self._b.methods.values()])
        self._methods_table = mt
        keep = [c for c in mt.columns if c not in ("source", "t0_min")]
        return rec.merge(mt[keep], on="method_id", how="left")

    # ================================================================== accessors
    def _need(self):
        if self._b.records is None:
            raise RuntimeError("call build() first")

    @property
    def records(self) -> pd.DataFrame:
        """One row per (compound, method): identifiers, rt_min, t0_min, k, conditions, split."""
        self._need()
        return self._b.records

    @property
    def methods(self) -> dict:
        """Harmonised method descriptions (dicts), keyed by method_id."""
        self._need()
        return self._b.methods

    def methods_table(self) -> pd.DataFrame:
        self._need()
        return self._methods_table

    def columns_table(self) -> pd.DataFrame:
        """One row per distinct column with its chemistry descriptors and data counts."""
        mt = self.methods_table()
        chem = ["usp_code", "column_db_match", "has_hsm", "has_tanaka"] + \
               [c for c in mt.columns if c.startswith(("hsm_", "tanaka_"))]
        cols = mt.groupby("column_name")[chem].first()
        cnt = self.records.groupby("column_name").agg(n_records=("rt_min", "size"),
                                                      n_methods=("method_id", "nunique"),
                                                      n_compounds=("smiles", "nunique"))
        return cols.join(cnt).sort_values("n_records", ascending=False).reset_index()

    def compounds_table(self) -> pd.DataFrame:
        r = self.records
        return (r.groupby("smiles").agg(mol_key=("mol_key", "first"), name=("name", "first"),
                                        formula=("formula", "first"), inchi=("inchi", "first"),
                                        n_records=("rt_min", "size"), n_methods=("method_id", "nunique"),
                                        n_columns=("column_name", "nunique"), split=("split", "first"))
                .reset_index())

    def pretraining_set(self, splits=None) -> pd.DataFrame:
        """MCMRT records (343 compounds x 30 methods): the general-retention pretraining set."""
        r = self.records[self.records["source"] == "MCMRT"]
        return r[r["split"].isin(splits)] if splits else r

    def finetuning_set(self, column=None, method_ids=None, splits=None) -> pd.DataFrame:
        """RepoRT records, optionally restricted to one column (name or list) or method ids."""
        r = self.records[self.records["source"] == "RepoRT"]
        if column is not None:
            r = r[r["column_name"].isin([column] if isinstance(column, str) else column)]
        if method_ids is not None:
            r = r[r["method_id"].isin(method_ids)]
        return r[r["split"].isin(splits)] if splits else r

    def by_column(self, min_records: int = 0, source=None) -> dict:
        """{column name: records} for column-specific fine-tuning."""
        r = self.records if source is None else self.records[self.records["source"] == source]
        return {c: g for c, g in r.groupby("column_name") if len(g) >= min_records and c}

    def condition_matrix(self, df: pd.DataFrame, standardize_with: pd.DataFrame | None = None):
        """Numeric column + mobile-phase + gradient features for each row of df.

        Returns (X DataFrame, mask DataFrame of observed values). Missing column chemistry is
        NaN in X and False in mask; pass standardize_with=<training rows> to z-score with the
        training statistics and fill missing values with 0 (= training mean)."""
        num = [c for c in df.columns if c.startswith(("hsm_", "tanaka_", "org_", "add_"))] + \
              ["ph", "temperature_c", "phi_start", "phi_end", "gradient_time_min",
               "gradient_slope_per_min", "gradient_steepness_t0", "t0_min", "flow_ml_min"]
        X = df[num].apply(pd.to_numeric, errors="coerce").astype(float)
        usp = df["usp_code"].where(df["usp_code"].isin(["L1", "L7", "L11", "L43"]), "other")
        dummies = pd.DataFrame({f"usp_{u}": (usp == u).astype(float) for u in ["L1", "L7", "L11", "L43", "other"]},
                               index=df.index)
        X = pd.concat([X, dummies], axis=1)
        mask = X.notna()
        if standardize_with is not None:
            ref, _ = self.condition_matrix(standardize_with)
            mu, sd = ref.mean(), ref.std().replace(0, 1).fillna(1)
            X = ((X - mu) / sd).fillna(0.0)
        return X, mask

    def summary(self) -> str:
        r = self.records
        lines = list(self._b.log)
        lines.append(f"total: {len(r)} records, {r['smiles'].nunique()} structures, {len(self.methods)} methods, "
                     f"{r['column_name'].nunique()} columns")
        lines.append("by source: " + ", ".join(f"{k}={v}" for k, v in r["source"].value_counts().items()))
        return "\n".join(lines)

    # ================================================================== export
    def save(self, out_dir="data/organized"):
        """Write records.csv, methods.csv, methods.json, columns.csv, compounds.csv, processing_log.txt.
        A relative out_dir is created under the current folder."""
        out = Path(out_dir) if Path(out_dir).is_absolute() else Path.cwd() / out_dir
        out.mkdir(parents=True, exist_ok=True)
        self.records.to_csv(out / "records.csv", index=False)
        self.methods_table().to_csv(out / "methods.csv", index=False)
        (out / "methods.json").write_text(json.dumps(self.methods, indent=1), encoding="utf-8")
        self.columns_table().to_csv(out / "columns.csv", index=False)
        self.compounds_table().to_csv(out / "compounds.csv", index=False)
        (out / "processing_log.txt").write_text(self.summary(), encoding="utf-8")
        return out

    def torch_dataset(self, df: pd.DataFrame, featurizer, target: str = "k", log_target: bool = True,
                      standardize_with: pd.DataFrame | None = None):
        """PyTorch Dataset yielding (molecule_features, condition_vector, target).

        featurizer: callable SMILES -> tensor/graph (e.g. an RDKit fingerprint function);
        applied once per unique SMILES and cached. target: 'k' or 'rt_min'. log_target applies
        log10(k + 1e-3) or ln(rt)."""
        import torch
        from torch.utils.data import Dataset

        X, _ = self.condition_matrix(df, standardize_with if standardize_with is not None else df)
        cond_t = torch.tensor(X.to_numpy(dtype=np.float32))
        y = df[target].to_numpy(dtype=np.float64)
        if log_target:
            y = np.log10(np.clip(y, 0, None) + 1e-3) if target == "k" else np.log(y)
        y_t = torch.tensor(y, dtype=torch.float32)
        cache = {s: featurizer(s) for s in df["smiles"].unique()}
        smiles = df["smiles"].tolist()

        class _DS(Dataset):
            def __len__(self):
                return len(smiles)

            def __getitem__(self, i):
                return cache[smiles[i]], cond_t[i], y_t[i]

        ds = _DS()
        ds.condition_columns = list(X.columns)
        return ds


if "ipykernel" in sys.modules:
    print("RetentionDataModel is defined (nothing has been processed yet).\n"
          "Next, run in a new cell:\n"
          "    dm = RetentionDataModel()\n"
          "    dm.build()          # about 1 minute; prints progress\n"
          "    print(dm.summary())")

if __name__ == "__main__" and "ipykernel" not in sys.modules:
    import argparse
    ap = argparse.ArgumentParser(description="Build the harmonised retention dataset.")
    ap.add_argument("--mcmrt-dir", default="data/mcmrt_raw")
    ap.add_argument("--report-dir", default="data/report")
    ap.add_argument("--out", default="data/organized")
    ap.add_argument("--no-validate", action="store_true", help="skip SMILES/formula validation")
    a = ap.parse_args()
    dm = RetentionDataModel(a.mcmrt_dir, a.report_dir, DataConfig(validate_smiles=not a.no_validate)).build()
    print(dm.summary())
    print("wrote", dm.save(a.out))
