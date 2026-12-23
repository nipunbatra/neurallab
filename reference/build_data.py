"""Builds the bundled datasets from their original downloads.

  python -I reference/build_data.py <mnist-dir> <power.zip> public/data

digits.bin   gzip of: 7000 images of 28x28 uint8 followed by 7000 uint8 labels.
             The first 6000 come from the MNIST training files (600 per class),
             the last 1000 from the MNIST test files (100 per class).
power.json   hourly mean active power (kW) of one household for 2009, from the UCI
             "Individual household electric power consumption" data (CC BY 4.0).
"""
import csv, gzip, io, json, sys, zipfile
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np

mnist, power, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)

def idx(name):
    b = gzip.decompress((mnist / name).read_bytes())
    nd = b[3]
    shape = [int.from_bytes(b[4 + 4 * i: 8 + 4 * i], "big") for i in range(nd)]
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(shape)

rng = np.random.default_rng(0)
X, Y = [], []
for part, per in (("train", 600), ("t10k", 100)):
    x, y = idx(f"{part}-images-idx3-ubyte.gz"), idx(f"{part}-labels-idx1-ubyte.gz")
    pick = np.concatenate([rng.choice(np.flatnonzero(y == k), per, replace=False) for k in range(10)])
    rng.shuffle(pick)
    X.append(x[pick]); Y.append(y[pick])
raw = np.concatenate(X).tobytes() + np.concatenate(Y).tobytes()
(out / "digits.bin").write_bytes(gzip.compress(raw, 9, mtime=0))

hours = defaultdict(list)
with zipfile.ZipFile(power) as z:
    name = next(n for n in z.namelist() if n.endswith(".txt"))
    for r in csv.DictReader(io.TextIOWrapper(z.open(name)), delimiter=";"):
        if r["Date"].endswith("/2009") and r["Global_active_power"] not in ("?", ""):
            hours[datetime.strptime(r["Date"] + r["Time"][:2], "%d/%m/%Y%H")].append(float(r["Global_active_power"]))
t, end, vals, filled = datetime(2009, 1, 1), datetime(2010, 1, 1), [], 0
while t < end:
    if len(hours.get(t, [])) >= 30:
        vals.append(round(sum(hours[t]) / len(hours[t]), 3))
    else:  # fewer than 30 valid minutes: repeat the same hour one day earlier
        vals.append(vals[-24]); filled += 1
    t += timedelta(hours=1)
(out / "power.json").write_text(json.dumps({"start": "2009-01-01T00:00", "stepHours": 1, "unit": "kW", "filledHours": filled, "source": "UCI Machine Learning Repository, Individual household electric power consumption, CC BY 4.0", "values": vals}, separators=(",", ":")))
print("digits", len(raw), "power", len(vals), "filled", filled, "mean", np.mean(vals), "max", max(vals))
