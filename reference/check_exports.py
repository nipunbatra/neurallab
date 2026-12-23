"""Runs code exported from NeuralLab in PyTorch and Keras and compares it with the app.

    node scripts/dump-exports.mjs /some/folder
    python reference/check_exports.py /some/folder [torch|keras]

Every script starts from the app's weights. Experiments without random numbers
are then trained in full, and the predictions after training must agree too.
"""
import contextlib
import io
import json
import pathlib
import runpy
import sys

import numpy as np

root = pathlib.Path(sys.argv[1])
which = sys.argv[2:] or ["torch", "keras"]
bad = 0


def gap(a, b):
    a, b = np.asarray(a, float).reshape(-1), np.asarray(b, float).reshape(-1)
    return float("inf") if a.shape != b.shape else float(np.max(np.abs(a - b) / np.maximum(1, np.abs(b))))


def report(name, backend, what, error, limit):
    global bad
    ok = error <= limit
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {backend:5s} {name:46s} {what:16s} {error:.1e} (limit {limit:.0e})")


def run(path, *args, main):
    argv, sys.argv = sys.argv, [str(path), *map(str, args)]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return runpy.run_path(str(path), run_name="__main__" if main else "exported")
    finally:
        sys.argv = argv


for d in sorted(p for p in root.iterdir() if p.is_dir()):
    want = json.loads((d / "expected.json").read_text())
    weights = d / "weights.json"
    if "torch" in which:
        import torch

        torch.set_default_dtype(torch.float64)
        training = want["kind"] == "training"
        ns = run(d / ("experiment.py" if training else "model.py"), main=False)
        model = ns["Net"]().eval()
        ns["load_weights"](model, weights)
        x = torch.tensor(ns["Z"] if training else np.array(want["X"]).reshape(want["shape"]))
        with torch.no_grad():
            report(d.name, "torch", "same weights", gap(model(x), want["start"] if training else want["out"]), 1e-10)
        if training and not want["random"]:
            ns = run(d / "experiment.py", weights, main=True)
            with torch.no_grad():
                report(d.name, "torch", "after training", gap(ns["model"](x), want["end"]), 1e-7)
        elif training:
            run(d / "experiment.py", weights, main=True)
    if "keras" in which and list(d.glob("*_keras.py")):
        import keras

        keras.config.set_floatx("float64")
        training = want["kind"] == "training"
        path = d / ("experiment_keras.py" if training else "model_keras.py")
        ns = run(path, main=False)
        ns["load_weights"](ns["model"], weights)
        x = ns["Z"] if training else np.array(want["X"]).reshape(want["shape"])
        report(d.name, "keras", "same weights", gap(ns["model"](x, training=False), want["start"] if training else want["out"]), 1e-9)
        if training and not want["random"]:
            ns = run(path, weights, main=True)
            # Keras places epsilon differently in Adam and RMSProp, as the export says.
            e = gap(ns["model"](x, training=False), want["end"])
            if want["kerasDrifts"]:
                print(f"note keras {d.name:46s} after training   {e:.1e} (a difference the export announces)")
            else:
                report(d.name, "keras", "after training", e, 1e-3)

print("All exports agree." if not bad else f"{bad} comparisons failed.")
sys.exit(bool(bad))
