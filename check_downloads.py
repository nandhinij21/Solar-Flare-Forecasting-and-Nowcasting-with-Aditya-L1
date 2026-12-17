"""Check that every day in your study period was downloaded, for every source.

Edit START and END (and KNOWN_MISSING), then run from the project root:
    python check_downloads.py

HEL1OS note: its files are ~12-hour chunks named by START TIME, so a calendar
day can have 1, 2 or 3 files. Instead of counting files, this script checks how
many hours of each day are actually covered and reports the biggest gap.
"""
import re
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

START = date(2026, 5, 1)   # first day of your study period
END = date(2026, 6, 30)    # last day (inclusive)

# Days you have confirmed are NOT on the website (so they are not your fault)
KNOWN_MISSING = {
    "SoLEXS": {date(2026, 5, 22), date(2026, 6, 9)},
}

MIN_HOURS = 22.0           # flag a HEL1OS day covered less than this
MAX_GAP_MIN = 30.0         # flag a HEL1OS day with a gap longer than this

RAW = Path("data/raw")


def study_days():
    d = START
    while d <= END:
        yield d
        d += timedelta(days=1)


def to_date(s):
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def one_file_per_day(label, folder, pattern):
    found = Counter()
    for p in Path(folder).glob("*"):
        m = re.search(pattern, p.name)
        if m:
            found[to_date(m.group(1))] += 1
    known = KNOWN_MISSING.get(label, set())
    missing = [d for d in study_days() if found[d] == 0 and d not in known]
    confirmed = [d for d in study_days() if found[d] == 0 and d in known]
    extra = [d for d in study_days() if found[d] > 1]
    n = (END - START).days + 1
    print(f"{label}: {n - len(missing) - len(confirmed)}/{n} days present")
    if confirmed:
        print("   not on the website (known gaps):",
              ", ".join(str(d) for d in confirmed))
    if missing:
        print("   STILL TO DOWNLOAD:", ", ".join(str(d) for d in missing))
    if extra:
        print("   more than one file (check for duplicates):",
              ", ".join(str(d) for d in extra))
    if not (missing or extra):
        print("   all good")
    print()


def hel1os():
    pat = re.compile(r"HLS_(\d{8})_(\d{6})_(\d+)sec_")
    intervals = []
    for p in Path(RAW / "hel1os").glob("*.zip"):
        m = pat.search(p.name)
        if m:
            t0 = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            intervals.append((t0, t0 + timedelta(seconds=int(m.group(3)))))
    intervals.sort()
    # merge touching/overlapping chunks
    merged = []
    for a, b in intervals:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    n = (END - START).days + 1
    absent, short, gappy, ok = [], [], [], 0
    for d in study_days():
        day0 = datetime(d.year, d.month, d.day)
        day1 = day0 + timedelta(days=1)
        parts = [(max(a, day0), min(b, day1)) for a, b in merged
                 if b > day0 and a < day1]
        if not parts:
            absent.append(d)
            continue
        covered = sum((b - a).total_seconds() for a, b in parts) / 3600
        # gaps = edge before 1st chunk, between chunks, edge after last chunk
        edges = [day0] + [t for ab in parts for t in ab] + [day1]
        gaps = [(edges[i + 1] - edges[i]).total_seconds() / 60
                for i in range(0, len(edges), 2)]
        biggest = max(gaps)
        if covered < MIN_HOURS:
            short.append((d, covered))
        elif biggest > MAX_GAP_MIN:
            gappy.append((d, biggest))
        else:
            ok += 1
    print(f"HEL1OS: {ok}/{n} days well covered (>= {MIN_HOURS:.0f} h, "
          f"no gap > {MAX_GAP_MIN:.0f} min)")
    if absent:
        print("   STILL TO DOWNLOAD (no data at all):",
              ", ".join(str(d) for d in absent))
    if short:
        print("   partly covered:",
              ", ".join(f"{d} ({h:.1f} h)" for d, h in short))
    if gappy:
        print("   large gap:",
              ", ".join(f"{d} ({g:.0f} min)" for d, g in gappy))
    print()


print(f"Study period: {START} to {END} ({(END - START).days + 1} days)\n")
one_file_per_day("SoLEXS", RAW / "solexs", r"AL1_SLX_L1_(\d{8})_")
hel1os()
one_file_per_day("GOES flux", RAW / "goes" / "flux", r"flx1s_g19_d(\d{8})_")