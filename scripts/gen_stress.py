#!/usr/bin/env python3
"""Generate a stress-test logdir: the 'TensorBoard feels bad' scenario.

8 runs x 40 scalar tags x 5000 steps = 1.6M scalar points, plus histograms.

Run with:  uv run --with tensorboard --with numpy python scripts/gen_stress.py [outdir]
"""

import math
import os
import sys

import numpy as np

from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fastboard_stress"
RUNS, TAGS, STEPS = 8, 40, 5000

rng = np.random.RandomState(0)
for r in range(RUNS):
    logdir = os.path.join(OUT, f"run_{r:02d}")
    os.makedirs(logdir, exist_ok=True)
    w = EventFileWriter(logdir)
    base = rng.rand(TAGS) * 2
    noise_scale = 0.02 + rng.rand(TAGS) * 0.1
    for step in range(STEPS):
        s = summary_pb2.Summary()
        for t in range(TAGS):
            group = ["loss", "metrics", "grad_norm", "lr"][t % 4]
            val = float(
                base[t] * math.exp(-step / (500 + 100 * t))
                + noise_scale[t] * rng.randn()
                + 0.1 * math.sin(step / (20 + t))
            )
            s.value.add(tag=f"{group}/tag_{t:02d}", simple_value=val)
        w.add_event(event_pb2.Event(wall_time=1700000000.0 + step * 2, step=step, summary=s))
        # a histogram tag every 50 steps
        if step % 50 == 0:
            data = rng.normal(loc=step / 1000.0, scale=1.0, size=500)
            counts, edges = np.histogram(data, bins=30)
            h = summary_pb2.HistogramProto(
                min=float(data.min()), max=float(data.max()), num=int(data.size),
                sum=float(data.sum()), sum_squares=float((data * data).sum()),
            )
            h.bucket_limit.extend(edges[1:].tolist())
            h.bucket.extend(counts.tolist())
            hs = summary_pb2.Summary()
            hs.value.add(tag="dist/weights", histo=h)
            w.add_event(event_pb2.Event(wall_time=1700000000.0 + step * 2, step=step, summary=hs))
    w.close()
    print(f"run_{r:02d} done")

print(f"wrote {RUNS} runs x {TAGS} tags x {STEPS} steps = {RUNS*TAGS*STEPS:,} scalar points to {OUT}")
