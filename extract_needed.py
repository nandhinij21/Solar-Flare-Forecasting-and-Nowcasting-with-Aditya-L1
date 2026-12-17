"""Unzip ONLY the files this project needs (skips big spectra and event files).

Run from the project root:  python extract_needed.py
Output goes to data/interim/solexs/<date>/ and data/interim/hel1os/<date>/
"""
import gzip
import shutil
import zipfile
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/interim")


def extract_solexs(zip_path: Path) -> None:
    # name looks like AL1_SLX_L1_20260501_v1.0.zip
    date = zip_path.name.split("_")[3]
    dest = OUT / "solexs" / date
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            # keep light curves and good-time-intervals; skip .pi (huge spectra)
            if name.endswith(".lc.gz") or name.endswith(".gti.gz"):
                gz_target = dest / Path(name).name
                with z.open(info) as src, open(gz_target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                # decompress .gz -> plain FITS file, then delete the .gz
                plain = gz_target.with_suffix("")
                with gzip.open(gz_target, "rb") as g, open(plain, "wb") as out:
                    shutil.copyfileobj(g, out)
                gz_target.unlink()
    print("SoLEXS  ", date, "->", dest)


def extract_hel1os(zip_path: Path) -> None:
    # name looks like HLS_20260501_000009_43176sec_lev1_V111.zip
    parts = zip_path.name.split("_")
    date, start = parts[1], parts[2]
    dest = OUT / "hel1os" / f"{date}_{start}"
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            keep = (
                "/czt/lightcurve" in name
                or "/cdte/lightcurve" in name
                or "/aux/gti" in name
            )
            if keep and not info.is_dir():
                folder = Path(name).parent.name  # czt, cdte or aux
                target = dest / folder
                target.mkdir(exist_ok=True)
                with z.open(info) as src, open(target / Path(name).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    print("HEL1OS  ", date, start, "->", dest)


for p in sorted((RAW / "solexs").glob("*.zip")):
    extract_solexs(p)
for p in sorted((RAW / "hel1os").glob("*.zip")):
    extract_hel1os(p)
print("Done.")