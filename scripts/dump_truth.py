#!/usr/bin/env python3
"""Dump ground truth from TensorBoard's own EventAccumulator for the
real-world HuggingFace event files in testdata/hf/, so the Rust test can
verify fastboard reads them identically to the canonical implementation.

Run with:  uv run --with tensorboard python scripts/dump_truth.py
"""

import json
import os

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = os.path.join(os.path.dirname(__file__), "..", "testdata", "hf")

truth = {}
for dirpath, _, files in os.walk(ROOT):
    if not any("tfevents" in f for f in files):
        continue
    run = os.path.relpath(dirpath, ROOT).replace(os.sep, "/")
    acc = EventAccumulator(dirpath, size_guidance={"scalars": 0})  # 0 = keep all
    acc.Reload()
    scalars = {}
    for tag in acc.Tags()["scalars"]:
        scalars[tag] = [[e.wall_time, e.step, float(e.value)] for e in acc.Scalars(tag)]
    truth[run] = {"scalars": scalars}
    print(f"{run}: {len(scalars)} scalar tags, "
          f"{sum(len(v) for v in scalars.values())} points")

with open(os.path.join(ROOT, "truth.json"), "w") as f:
    json.dump(truth, f)
