"""Dependency-free SMILES -> molecular graph featurizer.

RDKit is the usual tool for this, but on the development machine its native DLLs are
blocked by Windows Application Control, so this module parses SMILES directly. It is
deliberately self-contained (standard library + NumPy) so that a trained model can be
used anywhere with exactly the same features.

What it does
------------
* Parses OpenSMILES: organic-subset and bracket atoms, isotopes, charges, explicit H,
  chirality marks (ignored), branches, ring closures (incl. %nn), bond symbols, '.'.
* Keeps the largest fragment (salt / counter-ion stripping).
* Folds explicit hydrogen atoms ([H], [2H]) into their neighbour's H count.
* Kekulizes aromatic (lower-case) input, then re-perceives aromaticity on the Kekule
  graph with a Hueckel 4n+2 rule over the smallest rings through each ring bond,
  iterating so fused systems (naphthalene, indole, purines) are recognised. Aromatic
  and Kekule spellings of a molecule therefore give the same graph.
* Emits atom features (40-d), bond features (7-d) and a 16-d molecule descriptor
  vector (size, H-bonding, ionisable-group counts that interact with mobile-phase pH).

The aromaticity model follows RDKit's default closely for drug-like / metabolite
chemistry (carbonyl carbons in rings contribute 0 pi electrons, pyrrole-type N/O/S
contribute 2), but it is not a byte-for-byte reimplementation.
"""
from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------- tables
MASS = {
    "H": 1.008, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998,
    "Na": 22.99, "Mg": 24.305, "Al": 26.982, "Si": 28.085, "P": 30.974, "S": 32.06,
    "Cl": 35.45, "K": 39.098, "Ca": 40.078, "Fe": 55.845, "Co": 58.933, "Cu": 63.546,
    "Zn": 65.38, "Ga": 69.723, "Ge": 72.63, "As": 74.922, "Se": 78.971, "Br": 79.904,
    "Sn": 118.71, "Sb": 121.76, "Te": 127.6, "I": 126.904, "Pt": 195.08, "Hg": 200.59,
    "Gd": 157.25, "Li": 6.94, "Bi": 208.98, "Ag": 107.87, "Au": 196.97, "Ti": 47.867,
    "Mn": 54.938, "Ni": 58.693, "Cr": 51.996, "Pb": 207.2, "Ba": 137.33, "Sr": 87.62,
    "Cd": 112.41, "Tl": 204.38, "*": 0.0,
}
ORGANIC_VALENCE = {"B": (3,), "C": (4,), "N": (3, 5), "O": (2,), "P": (3, 5), "S": (2, 4, 6),
                   "F": (1,), "Cl": (1,), "Br": (1,), "I": (1,), "*": (0,)}
AROMATIC_SYMBOLS = {"b": "B", "c": "C", "n": "N", "o": "O", "p": "P", "s": "S",
                    "se": "Se", "as": "As", "te": "Te"}
ELEMENTS_FEAT = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "Se"]
HETERO_LONE_PAIR = {"N", "O", "S", "Se", "P", "Te", "As"}

_TOKEN = re.compile(
    r"(\[[^\]]+\]|Br|Cl|%\d{2}|[BCNOPSFI]|[bcnops]|\*|[=#$:/\\\-]|[().]|\d)")
_BRACKET = re.compile(
    r"^\[(?P<iso>\d+)?(?P<sym>se|as|te|[bcnops]|\*|[A-Z][a-z]?)"
    r"(?P<chi>@(?:@|TH[12]|AL[12]|SP[123]|TB\d{1,2}|OH\d{1,2})?)?"
    r"(?P<h>H\d*)?(?P<chg>[+-]+\d*)?(?::\d+)?\]$")


class SmilesError(ValueError):
    pass


@dataclass
class Atom:
    sym: str
    aromatic: bool = False
    charge: int = 0
    hcount: int | None = None   # None -> implicit (organic subset)
    isotope: int = 0
    bracket: bool = False
    nbrs: list = field(default_factory=list)


# --------------------------------------------------------------------------- parsing
def _parse(smiles: str):
    s = smiles.strip().replace("\xa0", "").split()[0] if smiles.strip() else ""
    if not s:
        raise SmilesError("empty SMILES")
    pos = 0
    atoms: list[Atom] = []
    bonds: dict[tuple[int, int], str | None] = {}
    prev = None
    stack: list[int | None] = []
    pending = None
    rings: dict[str, tuple[int, str | None]] = {}

    def add_bond(a, b, sym):
        if a == b or (min(a, b), max(a, b)) in bonds:
            raise SmilesError("duplicate bond")
        bonds[(min(a, b), max(a, b))] = sym
        atoms[a].nbrs.append(b)
        atoms[b].nbrs.append(a)

    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m:
            raise SmilesError(f"bad character at {pos}: {s[pos:pos + 10]!r}")
        tok = m.group(0)
        pos = m.end()
        if tok[0] == "[":
            bm = _BRACKET.match(tok)
            if not bm:
                raise SmilesError(f"bad bracket atom {tok}")
            sym = bm.group("sym")
            arom = sym in AROMATIC_SYMBOLS
            if arom:
                sym = AROMATIC_SYMBOLS[sym]
            h = bm.group("h")
            hc = 0 if not h else (int(h[1:]) if len(h) > 1 else 1)
            chg = bm.group("chg") or ""
            if chg:
                sign = 1 if chg[0] == "+" else -1
                digits = chg.lstrip("+-")
                charge = sign * (int(digits) if digits else len(chg))
            else:
                charge = 0
            atom = Atom(sym, arom, charge, hc, int(bm.group("iso") or 0), True)
        elif tok in ("Br", "Cl") or tok in "BCNOPSFI*":
            atom = Atom(tok)
        elif tok in "bcnops":
            atom = Atom(AROMATIC_SYMBOLS[tok], True)
        else:
            atom = None
        if atom is not None:
            atoms.append(atom)
            idx = len(atoms) - 1
            if prev is not None:
                add_bond(prev, idx, pending)
            pending = None
            prev = idx
            continue
        if tok in "-=#$:/\\":
            pending = tok
        elif tok == "(":
            stack.append(prev)
        elif tok == ")":
            if not stack:
                raise SmilesError("unbalanced ')'")
            prev = stack.pop()
        elif tok == ".":
            prev = None
            pending = None
        else:  # ring closure digit or %nn
            key = tok[1:] if tok[0] == "%" else tok
            if prev is None:
                raise SmilesError("ring closure without atom")
            if key in rings:
                j, b0 = rings.pop(key)
                add_bond(j, prev, pending or b0)
            else:
                rings[key] = (prev, pending)
            pending = None
    if rings:
        raise SmilesError("unclosed ring")
    if stack:
        raise SmilesError("unbalanced '('")
    return atoms, bonds


def _bond_order(sym, a: Atom, b: Atom) -> float:
    if sym is None:
        return 1.5 if (a.aromatic and b.aromatic) else 1.0
    return {"-": 1.0, "/": 1.0, "\\": 1.0, "=": 2.0, "#": 3.0, "$": 4.0, ":": 1.5}[sym]


# --------------------------------------------------------------------------- graph
class MolGraph:
    """Heavy-atom graph with Kekule bond orders, H counts and perceived aromaticity.

    neutralize=True (default) protonates/deprotonates ionised acids and amines the way
    RDKit's Uncharger does, so 'CC(=O)[O-]' and 'CC(=O)O' give the same graph. Charges
    that cannot be removed (quaternary N, nitro / N-oxide pairs) are kept.
    """

    def __init__(self, smiles: str, neutralize: bool = True):
        atoms, bonds = _parse(smiles)
        order = {k: _bond_order(v, atoms[k[0]], atoms[k[1]]) for k, v in bonds.items()}
        atoms, order = _largest_fragment(atoms, order)
        atoms, order = _fold_hydrogens(atoms, order)
        if not atoms:
            raise SmilesError("no heavy atoms")
        self.sym = [a.sym for a in atoms]
        self.charge = [a.charge for a in atoms]
        self.n = len(atoms)
        self.adj = [[] for _ in range(self.n)]
        for (i, j) in order:
            self.adj[i].append(j)
            self.adj[j].append(i)
        self.ring_bonds = _ring_bonds(self.n, self.adj, order)
        # aromatic input bonds that are not in a ring are single (e.g. biphenyl link)
        for k, v in order.items():
            if v == 1.5 and k not in self.ring_bonds:
                order[k] = 1.0
        self.hcount = _hydrogens(atoms, order, self.adj)
        if neutralize:
            _neutralize(atoms, self.adj, self.hcount)
            self.charge = [a.charge for a in atoms]
        if any(v == 1.5 for v in order.values()):
            order = _kekulize(atoms, order, self.adj, self.hcount)
        self.order = order  # Kekule orders 1, 2, 3 (4 rare)
        self.rings = _smallest_rings(self.n, self.adj, self.ring_bonds)
        self.arom_atom, self.arom_bond = _perceive_aromaticity(self)
        self.in_ring = [False] * self.n
        for (i, j) in self.ring_bonds:
            self.in_ring[i] = self.in_ring[j] = True

    def bond(self, i, j):
        return self.order[(min(i, j), max(i, j))]

    def is_aromatic_bond(self, i, j):
        return (min(i, j), max(i, j)) in self.arom_bond


def _largest_fragment(atoms, order):
    n = len(atoms)
    comp = [-1] * n
    c = 0
    for s in range(n):
        if comp[s] >= 0:
            continue
        comp[s] = c
        dq = deque([s])
        while dq:
            u = dq.popleft()
            for v in atoms[u].nbrs:
                if comp[v] < 0:
                    comp[v] = c
                    dq.append(v)
        c += 1
    if c == 1:
        return atoms, order
    heavy = [0] * c
    for i, a in enumerate(atoms):
        if a.sym != "H":
            heavy[comp[i]] += 1
    best = max(range(c), key=lambda k: (heavy[k], -k))
    keep = [i for i in range(n) if comp[i] == best]
    return _subset(atoms, order, keep)


def _subset(atoms, order, keep):
    remap = {old: new for new, old in enumerate(keep)}
    new_atoms = []
    for old in keep:
        a = atoms[old]
        new_atoms.append(Atom(a.sym, a.aromatic, a.charge, a.hcount, a.isotope, a.bracket,
                              [remap[x] for x in a.nbrs if x in remap]))
    new_order = {}
    for (i, j), v in order.items():
        if i in remap and j in remap:
            a, b = remap[i], remap[j]
            new_order[(min(a, b), max(a, b))] = v
    return new_atoms, new_order


def _fold_hydrogens(atoms, order):
    """Remove explicit hydrogen atoms. A bracket heavy atom gets its H count raised; an
    organic-subset atom needs nothing, because the implicit-H rule refills its valence."""
    hs = [i for i, a in enumerate(atoms) if a.sym == "H"]
    if not hs:
        return atoms, order
    for h in hs:
        for nb in atoms[h].nbrs:
            a = atoms[nb]
            if a.sym != "H" and a.bracket:
                a.hcount = (a.hcount or 0) + 1
    keep = [i for i, a in enumerate(atoms) if a.sym != "H"]
    if not keep:  # molecular hydrogen etc.
        return [], {}
    return _subset(atoms, order, keep)


def _ring_bonds(n, adj, order):
    """Bonds that lie on a cycle (= non-bridges), via Tarjan's bridge finding."""
    disc = [-1] * n
    low = [0] * n
    bridges = set()
    t = 0
    for root in range(n):
        if disc[root] >= 0:
            continue
        stack = [(root, -1, iter(adj[root]))]
        disc[root] = low[root] = t
        t += 1
        while stack:
            u, parent, it = stack[-1]
            advanced = False
            for v in it:
                if v == parent:
                    continue
                if disc[v] < 0:
                    disc[v] = low[v] = t
                    t += 1
                    stack.append((v, u, iter(adj[v])))
                    advanced = True
                    break
                low[u] = min(low[u], disc[v])
            if not advanced:
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    low[p] = min(low[p], low[u])
                    if low[u] > disc[p]:
                        bridges.add((min(p, u), max(p, u)))
    return {k for k in order if k not in bridges}


def _hydrogens(atoms, order, adj):
    hc = []
    for i, a in enumerate(atoms):
        if a.bracket and a.hcount is not None and a.hcount >= 0:
            hc.append(a.hcount)
            continue
        vals = ORGANIC_VALENCE.get(a.sym)
        if vals is None:
            hc.append(0)
            continue
        if a.aromatic:
            if a.sym in ("C", "B"):
                s = sum(1.0 if order[(min(i, j), max(i, j))] == 1.5 else order[(min(i, j), max(i, j))]
                        for j in adj[i])
                h = vals[0] - 1 - int(round(s))
                hc.append(max(0, h))
            else:
                hc.append(0)
            continue
        s = sum(order[(min(i, j), max(i, j))] for j in adj[i])
        s = int(round(s))
        h = 0
        for v in vals:
            if v >= s:
                h = v - s
                break
        hc.append(h)
    return hc


def _neutralize(atoms, adj, hcount):
    """In-place uncharging of acids/bases (mirrors rdMolStandardize.Uncharger)."""
    def has_charged_nbr(i, sign):
        return any(atoms[j].charge * sign > 0 for j in adj[i])

    # protonated amines / iminium etc.: N+ (or P+) carrying H and no anionic neighbour
    for i, a in enumerate(atoms):
        if a.charge == 1 and a.sym in ("N", "P") and hcount[i] > 0 and not has_charged_nbr(i, -1):
            a.charge = 0
            hcount[i] -= 1
    # permanent cations (quaternary N+, no H, not part of an N+/O- pair) keep a counter-anion
    n_perm = sum(1 for i, a in enumerate(atoms)
                 if a.charge > 0 and hcount[i] == 0 and not has_charged_nbr(i, -1))
    anions = [i for i, a in enumerate(atoms)
              if a.charge == -1 and a.sym in ("O", "S", "N", "Se") and not has_charged_nbr(i, +1)]
    for i in anions[n_perm:]:
        atoms[i].charge = 0
        hcount[i] += 1


def _needs_pi(i, atoms, order, adj, hcount):
    """Does aromatic atom i need a double bond in the Kekule structure?"""
    a = atoms[i]
    if not a.aromatic:
        return False
    exo_double = any(order[(min(i, j), max(i, j))] >= 2 for j in adj[i])
    if exo_double:
        return False
    deg = len(adj[i]) + hcount[i]
    sym, q = a.sym, a.charge
    if sym in ("C", "Si"):
        return q == 0 and deg == 3   # carbocation / carbanion ring atoms keep no double bond
    if sym in ("N", "P", "As"):
        if q == 0:
            return deg == 2
        if q == 1:
            return deg == 3
        return False
    if sym in ("O", "S", "Se", "Te"):
        return q == 1 and deg == 2
    if sym == "B":
        return q == -1 and deg == 3
    return False


def _kekulize(atoms, order, adj, hcount):
    arom_edges = [k for k, v in order.items() if v == 1.5]
    need = {i for i in range(len(atoms)) if _needs_pi(i, atoms, order, adj, hcount)}
    nbr = {i: [] for i in need}
    for (i, j) in arom_edges:
        if i in need and j in need:
            nbr[i].append(j)
            nbr[j].append(i)
    match: dict[int, int] = {}
    nodes = sorted(need, key=lambda x: len(nbr[x]))
    budget = [20000]  # backtracking steps; odd/invalid input falls back to greedy below

    def solve():
        budget[0] -= 1
        if budget[0] < 0:
            return False
        free = [u for u in nodes if u not in match]
        if not free:
            return True
        # most constrained unmatched atom first
        u = min(free, key=lambda x: sum(1 for v in nbr[x] if v not in match))
        for v in nbr[u]:
            if v in match:
                continue
            match[u] = v
            match[v] = u
            if solve():
                return True
            del match[u]
            del match[v]
        return False

    ok = solve()
    new = dict(order)
    for k in arom_edges:
        new[k] = 1.0
    if ok:
        for u, v in match.items():
            if u < v:
                new[(u, v)] = 2.0
        # atoms that wanted pi but could not get one: fall back silently (rare, odd input)
    else:
        # greedy partial matching keeps the graph usable for odd SMILES
        match.clear()
        for u in nodes:
            if u in match:
                continue
            for v in nbr[u]:
                if v not in match:
                    match[u] = v
                    match[v] = u
                    break
        for u, v in match.items():
            if u < v:
                new[(u, v)] = 2.0
    return new


def _smallest_rings(n, adj, ring_bonds, max_size=24):
    """Set of smallest cycles through each ring bond (superset of an SSSR)."""
    rings = set()
    ring_adj = [[] for _ in range(n)]
    for (i, j) in ring_bonds:
        ring_adj[i].append(j)
        ring_adj[j].append(i)
    for (u, v) in ring_bonds:
        # BFS from u to v without using edge u-v
        prev = {u: None}
        dq = deque([u])
        found = False
        while dq and not found:
            x = dq.popleft()
            for y in ring_adj[x]:
                if (x == u and y == v) or (x == v and y == u):
                    continue
                if y in prev:
                    continue
                prev[y] = x
                if y == v:
                    found = True
                    break
                dq.append(y)
        if not found:
            continue
        path = []
        x = v
        while x is not None:
            path.append(x)
            x = prev[x]
        if len(path) <= max_size:
            rings.add(tuple(path))
    # canonical dedupe by atom set
    out, seen = [], set()
    for r in sorted(rings, key=len):
        key = frozenset(r)
        if key not in seen:
            seen.add(key)
            out.append(list(r))
    return out


def _perceive_aromaticity(g: MolGraph):
    arom_bonds: set = set()
    arom_atoms = [False] * g.n
    rings = [r for r in g.rings if 3 <= len(r) <= 8]
    ring_bond_sets = []
    for r in rings:
        bs = set()
        for a, b in zip(r, r[1:] + r[:1]):
            bs.add((min(a, b), max(a, b)))
        ring_bond_sets.append(bs)

    def electrons(ring, rbonds, arom_bonds_now):
        tot = 0
        for a in ring:
            sym, q = g.sym[a], g.charge[a]
            dbl = [b for b in g.adj[a] if g.bond(a, b) == 2]
            trp = [b for b in g.adj[a] if g.bond(a, b) >= 3]
            if trp or len(dbl) > 1:
                return None
            if dbl:
                b = dbl[0]
                key = (min(a, b), max(a, b))
                if key in rbonds or key in arom_bonds_now:
                    tot += 1
                elif g.sym[b] in ("O", "N", "S") and sym in ("C", "N", "S", "P"):
                    tot += 0          # exocyclic C=O / C=N / C=S: contributes no pi electrons
                else:
                    return None       # exocyclic C=C: not aromatic (fulvene-like)
                continue
            deg = len(g.adj[a]) + g.hcount[a]
            if sym in ("N", "P", "As") and q == 0 and deg == 3:
                tot += 2
            elif sym in ("O", "S", "Se", "Te") and q == 0 and deg == 2:
                tot += 2
            elif sym in ("C",) and q == -1 and deg == 3:
                tot += 2
            elif sym in ("N",) and q == -1 and deg == 2:
                tot += 2
            elif sym in ("C", "B") and (q == 1 and sym == "C" or q == 0 and sym == "B") and deg == 3:
                tot += 0
            else:
                return None           # sp3 centre
        return tot

    changed = True
    done = [False] * len(rings)
    while changed:
        changed = False
        for k, r in enumerate(rings):
            if done[k]:
                continue
            e = electrons(r, ring_bond_sets[k], arom_bonds)
            if e is not None and e % 4 == 2:
                done[k] = True
                changed = True
                arom_bonds |= ring_bond_sets[k]
                for a in r:
                    arom_atoms[a] = True
    return arom_atoms, arom_bonds


# --------------------------------------------------------------------------- features
def _hybridization(g: MolGraph, i: int) -> str:
    if g.arom_atom[i]:
        return "SP2"
    orders = [g.bond(i, j) for j in g.adj[i]]
    if any(o >= 3 for o in orders) or sum(1 for o in orders if o == 2) >= 2:
        return "SP"
    if any(o == 2 for o in orders):
        return "SP2"
    has_lone_pair = (g.sym[i] in ("N", "O") and g.charge[i] <= 0) or \
                    (g.sym[i] == "S" and g.charge[i] <= 0 and len(g.adj[i]) <= 2)
    if has_lone_pair:
        # lone-pair atom conjugated to a pi system (amide N, aniline N, phenol O, furan O)
        for j in g.adj[i]:
            if g.arom_atom[j] or any(g.bond(j, k) >= 2 for k in g.adj[j]):
                return "SP2"
    if g.sym[i] in ("C", "N", "O", "S", "P", "B", "Si", "Se"):
        return "SP3"
    return "OTHER"


def _pi_atom(g, i):
    return g.arom_atom[i] or any(g.bond(i, j) >= 2 for j in g.adj[i])


def _conjugated(g, i, j):
    if g.is_aromatic_bond(i, j):
        return True
    o = g.bond(i, j)
    lp_i = g.sym[i] in HETERO_LONE_PAIR and not _pi_atom(g, i)
    lp_j = g.sym[j] in HETERO_LONE_PAIR and not _pi_atom(g, j)
    if o >= 2:
        # multiple bond conjugated if either end touches another pi bond or lone pair
        for a, b in ((i, j), (j, i)):
            for k in g.adj[a]:
                if k == b:
                    continue
                if _pi_atom(g, k) or (g.sym[k] in HETERO_LONE_PAIR):
                    return True
        return False
    pi_i, pi_j = _pi_atom(g, i), _pi_atom(g, j)
    return (pi_i and pi_j) or (pi_i and lp_j) or (pi_j and lp_i)


# Atoms and bonds are stored as small integer codes (one per categorical field); the model
# embeds each field and sums the embeddings, which equals a linear layer on the one-hot
# encoding but keeps the cache for ~10^5 molecules small.
ATOM_FIELDS = [("element", ELEMENTS_FEAT), ("degree", [0, 1, 2, 3, 4, 5]),
               ("charge", [-1, 0, 1]), ("hybridization", ["SP", "SP2", "SP3"]),
               ("num_h", [0, 1, 2, 3, 4]), ("aromatic", [0, 1]), ("in_ring", [0, 1]),
               ("in_ring5", [0, 1]), ("in_ring6", [0, 1]), ("hbond_donor", [0, 1])]
BOND_FIELDS = [("type", ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]),
               ("conjugated", [0, 1]), ("in_ring", [0, 1])]
# vocabulary size per field = len(choices) + 1 ("other" slot)
ATOM_VOCAB = [len(c) + 1 for _, c in ATOM_FIELDS]
BOND_VOCAB = [len(c) + 1 for _, c in BOND_FIELDS]
DESC_NAMES = [
    "mw_100", "log_heavy", "n_hbd", "n_hba", "n_rotb", "n_arom_rings", "n_rings", "net_charge",
    "frac_sp3_c", "n_halogen", "n_cooh", "n_strong_acid", "n_phenol", "n_basic_amine",
    "n_arom_n_basic", "n_quat_n",
]
N_DESC = len(DESC_NAMES)


def _code(v, choices):
    return choices.index(v) if v in choices else len(choices)


def atom_codes(g: MolGraph, i: int, ring5: set, ring6: set) -> list[int]:
    sym = g.sym[i]
    vals = [sym, len(g.adj[i]), g.charge[i], _hybridization(g, i), g.hcount[i],
            int(g.arom_atom[i]), int(g.in_ring[i]), int(i in ring5), int(i in ring6),
            int(sym in ("N", "O") and g.hcount[i] > 0)]
    return [_code(v, c) for v, (_, c) in zip(vals, ATOM_FIELDS)]


def bond_codes(g: MolGraph, i: int, j: int) -> list[int]:
    if g.is_aromatic_bond(i, j):
        t = "AROMATIC"
    else:
        t = {1.0: "SINGLE", 2.0: "DOUBLE", 3.0: "TRIPLE"}.get(g.bond(i, j), "OTHER")
    key = (min(i, j), max(i, j))
    vals = [t, int(_conjugated(g, i, j)), int(key in g.ring_bonds)]
    return [_code(v, c) for v, (_, c) in zip(vals, BOND_FIELDS)]


def descriptors(g: MolGraph) -> list[float]:
    n = g.n
    mw = sum(MASS.get(s, 50.0) for s in g.sym) + 1.008 * sum(g.hcount)
    hbd = sum(1 for i in range(n) if g.sym[i] in ("N", "O") and g.hcount[i] > 0)
    hba = sum(1 for i in range(n) if g.sym[i] in ("N", "O") and g.charge[i] <= 0
              and not (g.sym[i] == "N" and (g.arom_atom[i] and g.hcount[i] > 0)))
    rot = 0
    for (i, j), o in g.order.items():
        if o == 1 and (i, j) not in g.ring_bonds and len(g.adj[i]) > 1 and len(g.adj[j]) > 1 \
                and not g.is_aromatic_bond(i, j):
            if not (_is_amide_cn(g, i, j)):
                rot += 1
    arom_rings = sum(1 for r in g.rings if all(g.arom_atom[a] for a in r) and len(r) <= 8)
    n_rings = max(len(g.order) - n + _n_components(g), 0)   # cyclomatic number
    csp3 = [i for i in range(n) if g.sym[i] == "C"]
    frac_sp3 = (sum(1 for i in csp3 if _hybridization(g, i) == "SP3") / len(csp3)) if csp3 else 0.0
    halo = sum(1 for s in g.sym if s in ("F", "Cl", "Br", "I"))
    cooh = strong = phenol = basic = arom_n = quat = 0
    for i in range(n):
        s, q = g.sym[i], g.charge[i]
        if s == "C" and not g.arom_atom[i]:
            dbl_o = [j for j in g.adj[i] if g.sym[j] == "O" and g.bond(i, j) == 2]
            oh = [j for j in g.adj[i] if g.sym[j] == "O" and g.bond(i, j) == 1
                  and len(g.adj[j]) == 1 and (g.hcount[j] == 1 or g.charge[j] == -1)]
            if dbl_o and oh:
                cooh += 1
        if s in ("S", "P"):
            dbl_o = [j for j in g.adj[i] if g.sym[j] == "O" and g.bond(i, j) == 2]
            oh = [j for j in g.adj[i] if g.sym[j] == "O" and g.bond(i, j) == 1
                  and len(g.adj[j]) == 1 and (g.hcount[j] == 1 or g.charge[j] == -1)]
            if dbl_o and oh:
                strong += 1
        if s == "O" and g.hcount[i] == 1 and len(g.adj[i]) == 1 and g.arom_atom[g.adj[i][0]]:
            phenol += 1
        if s == "N" and not g.arom_atom[i]:
            if q == 1 and len(g.adj[i]) == 4:
                quat += 1
            elif q == 0 and all(g.bond(i, j) == 1 for j in g.adj[i]):
                ok = True
                for j in g.adj[i]:
                    if g.arom_atom[j] or g.sym[j] != "C":
                        ok = False
                        break
                    if any(g.bond(j, k) >= 2 and g.sym[k] in ("O", "S", "N") for k in g.adj[j]):
                        # amide / carbamate / urea / amidine handled below
                        if any(g.bond(j, k) == 2 and g.sym[k] == "N" for k in g.adj[j]):
                            continue  # amidine/guanidine: basic
                        ok = False
                        break
                if ok:
                    basic += 1
            elif q == 1 and g.hcount[i] > 0:
                basic += 1
        if s == "N" and g.arom_atom[i] and q == 0 and len(g.adj[i]) == 2 and g.hcount[i] == 0:
            arom_n += 1
    net = sum(g.charge)
    return [mw / 100.0, math.log(n), hbd, hba, rot, arom_rings, n_rings, net, frac_sp3, halo,
            cooh, strong, phenol, basic, arom_n, quat]


def _is_amide_cn(g, i, j):
    for a, b in ((i, j), (j, i)):
        if g.sym[a] == "N" and g.sym[b] == "C":
            if any(g.bond(b, k) == 2 and g.sym[k] in ("O", "S") for k in g.adj[b]):
                return True
    return False


def _n_components(g):
    seen = [False] * g.n
    c = 0
    for s in range(g.n):
        if seen[s]:
            continue
        c += 1
        seen[s] = True
        dq = deque([s])
        while dq:
            u = dq.popleft()
            for v in g.adj[u]:
                if not seen[v]:
                    seen[v] = True
                    dq.append(v)
    return c


def featurize(smiles: str):
    """Return dict(x=[n, len(ATOM_FIELDS)] int8 codes, edge_index=[2, 2m] int32 (both
    directions), edge_attr=[2m, len(BOND_FIELDS)] int8 codes, desc=[N_DESC] float32)."""
    g = MolGraph(smiles)
    ring5 = {a for r in g.rings if len(r) == 5 for a in r}
    ring6 = {a for r in g.rings if len(r) == 6 for a in r}
    x = np.asarray([atom_codes(g, i, ring5, ring6) for i in range(g.n)], dtype=np.int8)
    src, dst, ea = [], [], []
    for (i, j) in g.order:
        f = bond_codes(g, i, j)
        src += [i, j]
        dst += [j, i]
        ea += [f, f]
    ei = np.asarray([src, dst], dtype=np.int32).reshape(2, -1)
    ea = np.asarray(ea, dtype=np.int8).reshape(-1, len(BOND_FIELDS))
    d = np.asarray(descriptors(g), dtype=np.float32)
    return {"x": x, "edge_index": ei, "edge_attr": ea, "desc": d}


def formula(smiles: str, neutralize: bool = True) -> str:
    """Hill-order molecular formula of the (largest fragment of the) molecule; used for tests."""
    g = MolGraph(smiles, neutralize=neutralize)
    cnt: dict[str, int] = {}
    for s in g.sym:
        cnt[s] = cnt.get(s, 0) + 1
    h = sum(g.hcount)
    if h:
        cnt["H"] = cnt.get("H", 0) + h
    parts = []
    for s in (["C", "H"] if "C" in cnt else []):
        if s in cnt:
            parts.append(s + (str(cnt[s]) if cnt[s] > 1 else ""))
    for s in sorted(k for k in cnt if not ("C" in cnt and k in ("C", "H"))):
        parts.append(s + (str(cnt[s]) if cnt[s] > 1 else ""))
    q = sum(g.charge)
    return "".join(parts) + ("" if q == 0 else ("+" if q > 0 else "-") + (str(abs(q)) if abs(q) > 1 else ""))
