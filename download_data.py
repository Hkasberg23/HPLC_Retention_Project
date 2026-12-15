"""Download the two retention-time sources used by this project.

1. MCMRT (Zhang et al., Sci. Data 11, 946 (2024); ScienceDB doi:10.57760/sciencedb.15823)
   30 Excel workbooks, one per reversed-phase LC method, 343 molecules each.
   -> data/mcmrt_raw/Dataset NN.xlsx   (MD5-verified)

2. RepoRT (Kretschmer et al., Nat. Methods 2024; github.com/michaelwitting/RepoRT)
   For every dataset id we take the curated `processed_data` versions of
   rtdata (standardised SMILES), metadata (column, eluents, t0), gradient and info,
   plus the HSM and Tanaka column-chemistry databases from `resources/`.
   -> data/report/processed_data/NNNN/..., data/report/resources/...

Usage:  python download_data.py            (skips files that already exist)
        python download_data.py --force
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
UA = {"User-Agent": "Mozilla/5.0 (hplc-retention-model data fetcher)"}

MCMRT_DATASET = "7b1a8766e1e947e1884707f6a1016e4f"
MCMRT_VERSION = "V3"
# (fileId, md5) for "Dataset NN.xlsx", taken from the ScienceDB file listing of V3.
MCMRT_FILES = {
    "01": ("6100921730d5f572935dc341f8947d33", "05a19474f0c7677d3dc87cfaedcc4c62"),
    "02": ("406161a6bf268fb5a0abd170bdd374f2", "fb4936d0a4b3369cd3a5a65dfd3c7a09"),
    "03": ("9ae9fff8d436d2b23a038710cc114be2", "1788271158db41e8a32f064fce9c0a0d"),
    "04": ("abb90806fa84a63fbc13177b77056625", "c70b6fe328b5e39fc237fdc93039ea0d"),
    "05": ("a1ee4c8ba4d8f7ca564ad22c40c4429c", "0172b95721f5ecb4d59d7f7a23c66500"),
    "06": ("3b94d5c9b3272d0e86f67ee013db4bec", "90670bf504dfb773a0c7ac5dca1056cb"),
    "07": ("172047a5e89705dc06e7a37b19c21be1", "97dff1072951f63e3c90edb0b032f9e8"),
    "08": ("67a8450054cf4384999e6e9bb39cb566", "79bdf300fdd3f1823bb95711e091d643"),
    "09": ("a4ba24dbb697428464ad79f009402f07", "4e101b613a475bce6a266013b85d45b7"),
    "10": ("3dbe23717db7b0019d59bc2624c1bd72", "fab9a8bbc216e85217515cbb54c25d96"),
    "11": ("8452d0c829d9ad255bbe278024aa20bd", "06583504d1a5e1a74d1166c873ce1b77"),
    "12": ("b0fc41ec027baaed5840b71351ab0016", "ac5783b97459961ddbccee32c2dcc670"),
    "13": ("6ce9d41f30611e7c8fc4275eee2ad1da", "1d07eba1632943ff138a36e2783d9337"),
    "14": ("9a729387d0745f04d7baafa5aec060b4", "3ef5c07a65e45e9ea219853cfad2ffa7"),
    "15": ("b42484c3226c44da47aaf84594117a5d", "50d528e0bd38bd807f8be47aca5a9a04"),
    "16": ("9718163d19927cc75740c395d93412f6", "4c64dfe7757318b833bbcd4d53a6bad4"),
    "17": ("6822d45b586a99baf0c122b122b010f4", "1fc20e553017f96c3c5dcf7c748d7a63"),
    "18": ("c58fc79029bbb3637747da6dc49b4331", "031c6c34f0dca20d943cb094b4094bff"),
    "19": ("33eff78009fb6cd3cad9dbec086ae509", "b135863bc1e2a82102a00bbb3dbd8db1"),
    "20": ("37f3b0742d8a425de43f0fc855ccd141", "146ab4d2416b1b47afcc2e577d2ebbc0"),
    "21": ("d1433faf11a4621b199c0d22a9293f8e", "f8587d78718add0cc7bbae57416a5019"),
    "22": ("8ca99333869ee8fa1a68430042a39e66", "43e8ce46a881a0632d49bd1b6246a99b"),
    "23": ("f46d640c12ab4fda6d4db06daa22979b", "7d1a415e6783c0256915f94b669b641a"),
    "24": ("deedb83f94e496b45cbb8a6e5297d706", "3a9903521e91acf221c0fc8b0ac85a04"),
    "25": ("72430bade2945a3a1d1896c9c5157eff", "f54650cedde335290d8978dec767bb87"),
    "26": ("445ae018fb83cd3dcdcf644d53e4aa74", "c4ac70184a1cf3a893365a1181f512b9"),
    "27": ("b816aacc3100e498052f825c648ecc1a", "01e143e398e0225b2a050b7848f21f23"),
    "28": ("b483d730eac0685289fbad3f1309c158", "fe7afcca2d1c455a51d8f4acef84f675"),
    "29": ("44060ab7b6fc444be2a2b4163997a512", "d7d354e411d4d647bf9c8142b5972da5"),
    "30": ("a5d90adb419966f2d20b3faa140153c3", "58cde57d422d291792e366f012a479a9"),
}

REPORT_REPO = "michaelwitting/RepoRT"
REPORT_BRANCH = "master"
REPORT_PATTERN = re.compile(
    r"^processed_data/\d{4}/\d{4}_(rtdata_canonical_success|metadata|gradient|info)\.tsv$")
REPORT_EXTRA = [
    "resources/hsm_database/hsm_database.tsv",
    "resources/tanaka_database/tanaka_database.tsv",
    "processed_data/studies.tsv",
]


def fetch(url: str, dest: Path, headers: dict | None = None, retries: int = 3) -> bytes:
    last = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers={**UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return data
        except Exception as e:  # noqa: BLE001 - retry any transport error
            last = e
    raise RuntimeError(f"failed to download {url}: {last}")


def download_mcmrt(force: bool) -> None:
    out = DATA / "mcmrt_raw"
    out.mkdir(parents=True, exist_ok=True)
    n_new = 0
    for nn, (file_id, md5) in MCMRT_FILES.items():
        name = f"Dataset {nn}.xlsx"
        dest = out / name
        if dest.exists() and not force and hashlib.md5(dest.read_bytes()).hexdigest() == md5:
            continue
        q = urllib.parse.urlencode({"fileId": file_id, "path": f"/{MCMRT_VERSION}/{name}", "fileName": name})
        data = fetch(f"https://download.scidb.cn/download?{q}", dest, {"Referer": "https://www.scidb.cn/"})
        got = hashlib.md5(data).hexdigest()
        if got != md5:
            dest.unlink()
            raise RuntimeError(f"MD5 mismatch for {name}: {got} != {md5}")
        n_new += 1
    print(f"MCMRT: {len(MCMRT_FILES)} workbooks present ({n_new} downloaded) in {out}")


def download_report(force: bool) -> None:
    out = DATA / "report"
    api = f"https://api.github.com/repos/{REPORT_REPO}/git/trees/{REPORT_BRANCH}?recursive=1"
    req = urllib.request.Request(api, headers={**UA, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        tree = json.load(r)
    if tree.get("truncated"):
        print("warning: GitHub tree listing was truncated", file=sys.stderr)
    paths = [t["path"] for t in tree["tree"] if t["type"] == "blob" and REPORT_PATTERN.match(t["path"])]
    paths += REPORT_EXTRA
    todo = [p for p in paths if force or not (out / p).exists()]
    base = f"https://raw.githubusercontent.com/{REPORT_REPO}/{REPORT_BRANCH}/"

    def one(p: str) -> str:
        fetch(base + urllib.parse.quote(p), out / p)
        return p

    with ThreadPoolExecutor(max_workers=16) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 200 == 0:
                print(f"  RepoRT {i}/{len(todo)}")
    print(f"RepoRT: {len(paths)} files present ({len(todo)} downloaded) in {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    ap.add_argument("--only", choices=["mcmrt", "report"], help="download just one source")
    a = ap.parse_args()
    if a.only in (None, "mcmrt"):
        download_mcmrt(a.force)
    if a.only in (None, "report"):
        download_report(a.force)


if __name__ == "__main__":
    main()
