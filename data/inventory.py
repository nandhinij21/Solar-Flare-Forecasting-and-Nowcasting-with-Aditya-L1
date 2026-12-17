import zipfile
from pathlib import Path

root = Path("data/raw")
for p in sorted(root.rglob("*")):
    if p.is_dir():
        continue
    size_mb = p.stat().st_size / 1e6
    print(f"\n{p}  ({size_mb:.1f} MB)")
    if p.suffix == ".zip":
        with zipfile.ZipFile(p) as z:
            for info in z.infolist():
                if not info.is_dir():
                    print(f"   {info.filename}  ({info.file_size/1e6:.1f} MB unzipped)")