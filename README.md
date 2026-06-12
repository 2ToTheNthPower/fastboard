# ⚡ fastboard

A fast reimplementation of TensorBoard in Rust. One self-contained binary
that reads your existing `tfevents` files and serves a TensorBoard-style UI
that stays snappy with hundreds of plots open.

```sh
# pip-installable (maturin packages the Rust binary; needs a Rust toolchain):
uv venv && uv pip install .       # → `fastboard` in .venv/bin, on PATH when activated
fastboard --logdir ~/runs         # then open http://127.0.0.1:6006/

# other options:
uv tool install .                 # global, isolated install
cargo build --release             # plain binary at target/release/fastboard
```

## Why

TensorBoard starts struggling once a logdir has many runs × many tags ×
many steps: slow startup, laggy charts, data trickling in. fastboard fixes
that with a different architecture, measured head-to-head on the same
1.6M-scalar-point logdir (8 runs × 40 tags × 5000 steps, Apple Silicon):

|                              | TensorBoard 2.x | fastboard |
|------------------------------|-----------------|-----------|
| cold start → all data loaded | 23.7 s          | **0.07 s** |
| points kept per series       | 1000 (drops the rest) | all 5000 |
| scalar fetch, 8 runs × 1 tag | 14 ms × 8 requests | **2.4 ms, 1 request** |
| resident memory              | —               | 106 MB |

### How it's fast

- **Rust parser.** TFRecord framing + a hand-rolled protobuf wire reader,
  all runs parsed in parallel. ~0.5 GB/s of event data on a laptop.
- **LTTB downsampling on the server.** A chart has ~1000 horizontal pixels,
  so each request returns at most `max_points` points chosen by
  Largest-Triangle-Three-Buckets — spikes survive, payloads stay tiny, and
  *no data is thrown away at load time* (TensorBoard reservoir-samples to
  1000 points and the rest is gone until restart).
- **Windowed re-fetch on zoom.** Drag-zooming a chart re-requests only the
  visible step range (`min_step`/`max_step`) at full resolution — the
  "only load points near the cursor" trick, applied to the viewport.
- **Canvas rendering.** One `<canvas>` per card, no DOM/SVG nodes per data
  point; hover lookups are binary searches.
- **One request per tag** covers all selected runs (TensorBoard issues one
  per run × tag).
- **Incremental tailing.** Live runs are re-read from a remembered byte
  offset; a partial record mid-append is retried on the next poll, never
  an error.

## Features (TensorBoard parity)

- **Scalars** — smoothing slider (TB's exact debiased EMA), raw + smoothed
  lines, step/relative/wall x-axis, log-scale Y, crosshair tooltip with
  per-run nearest values, drag-to-zoom (windowed high-res re-fetch),
  double-click reset, CSV export, expand-to-modal, run colors consistent
  across views.
- **Images** — step slider, multi-sample, PNG/JPEG/GIF/BMP/WebP.
- **Audio** — step slider, labels, WAV/MP3 playback.
- **Histograms** — ridgeline ("offset") view like TB's Histograms tab.
- **Distributions** — the same nine percentile bands TB computes
  (0.7/2.3/15.9/30.9/50/69.1/84.1/97.7/99.3), derived from histograms.
- **Text** — per-step text summaries (rendered as plain text, not markdown).
- **HParams** — sortable table of hyperparameters per run (reads both
  `tf.summary` and `torch.utils.tensorboard.add_hparams` formats).
- Tag groups (collapsible, grouped by prefix before the first `/`), regex
  tag filter, regex run filter, enable/disable runs, pinned cards, dark
  mode, auto-reload (server polls files every 5 s; UI polls a generation
  counter every 30 s), settings persisted in localStorage.
- Run discovery and naming matches TensorBoard: every directory under the
  logdir containing `*tfevents*` files is a run, named by relative path.

Not implemented: the Graphs, Profiler, Projector, and What-If dashboards
(model-introspection tools rather than training-metrics views), markdown
rendering in Text, and the hparams parallel-coordinates view.

## Backward compatibility, and how it's tested

fastboard reads both generations of summary encoding:

- **TF1-style** (`simple_value`, `Summary.Image`, `HistogramProto`,
  `Summary.Audio`) — what PyTorch / tensorboardX write to this day.
- **TF2-style** (`TensorProto` + plugin metadata: `scalars`, `images`,
  `histograms`, `text`, `audio`, `hparams`) — including the wrinkle that
  TF2 writers attach plugin metadata **only to the first event of each
  tag**, so the tag→plugin mapping is remembered per run.

Plus: float16/bfloat16/int tensors, packed and unpacked repeated fields,
non-finite values (NaN/±Inf survive the JSON API as strings), `DBL_MAX`
histogram edges clamped the way TB's backend does, CRC32C validation with
graceful handling of partially-written records, and multiple event files
per run read in filename order.

Three layers of tests (`cargo test`, 25 tests):

1. **Unit tests** on hand-crafted wire bytes (varint edge cases, packed
   doubles, truncation, CRC corruption, half-float conversion, reservoir
   thinning, LTTB spike preservation).
2. **Golden files** (`testdata/golden/`) written by the **official
   TensorBoard writer** (`tensorboard.summary.writer.EventFileWriter` —
   the exact code `torch.utils.tensorboard` uses), one TF1-style run and
   one TF2-style run, with every written value recorded in a manifest.
   Scalars are verified **bit-exact**; image/audio bytes round-trip
   exactly; unicode text, hparams, and incremental tailing (file appended
   mid-record while being read) are all covered.
   Regenerate: `uv run --with tensorboard --with numpy --with pillow scripts/gen_testdata.py`
3. **Real-world files** (`testdata/hf/`): tfevents downloaded from public
   HuggingFace model repos (HF Trainer runs from 2022–2024). fastboard's
   parse is compared **bit-exact** against TensorBoard's own
   `EventAccumulator` output for every scalar point (~280 points across
   34 tags), and a real `add_hparams` session file must parse.
   Refresh: `scripts/fetch_hf_testdata.sh` then
   `uv run --with tensorboard python scripts/dump_truth.py`

## Usage

```
fastboard [--logdir] <LOGDIR> [--port PORT] [--host HOST]
```

Defaults: port 6006 (same as TensorBoard), host 127.0.0.1.

### HTTP API

| Endpoint | Returns |
|---|---|
| `/api/runs` | run names + start times |
| `/api/tags` | run → tags per dashboard |
| `/api/scalars?tag=&runs=a,b&max_points=&min_step=&max_step=` (GET, or POST `{tag, runs[], ...}` for big run lists) | LTTB-downsampled `[wall_time, step, value]` per run |
| `/api/histograms?run=&tag=` | per-step `(left, right, count)` buckets |
| `/api/images?run=&tag=` / `/api/image_data?...&index=&sample=` | step list / raw bytes |
| `/api/audio?run=&tag=` / `/api/audio_data?...` | step list / raw bytes |
| `/api/text?run=&tag=` | per-step strings |
| `/api/hparams` | run → hyperparameters |
| `/api/data_status` | generation counter for cheap change polling |

### Stress-test it

```sh
# moderate (8 runs, official Python writer):
uv run --with tensorboard --with numpy python scripts/gen_stress.py /tmp/stress

# huge sweeps (Rust generator — 10M points in ~0.2s):
cargo run --release --example gen_stress -- /tmp/sweep 1000 10 1000   # runs tags steps
./target/release/fastboard /tmp/sweep
```

Measured at sweep scale (Apple Silicon):

| logdir | load | RSS | full-chart fetch |
|---|---|---|---|
| 1000 runs × 10 tags × 1000 steps (10M pts) | 0.38 s | 262 MB | 157 ms (all 1000 runs) |
| 5000 runs × 5 tags × 200 steps (5M pts) | 0.47 s | 164 MB | 91 ms (all 5000 runs) |

Three things keep many-run charts usable: run lists are POSTed (no URL
length limit), each response is capped at ~120k total points (per-run
resolution shrinks as more runs are selected, so a 1000-run chart ships
and draws like a 5-run chart), and the tooltip shows the 16 series
nearest the cursor instead of all of them. Past the 12-color palette,
run colors continue with golden-angle hues.

## Architecture

```
src/tfrecord.rs    TFRecord framing, masked CRC32C, partial-tail handling
src/proto.rs       minimal protobuf wire-format reader (no protoc/prost)
src/event.rs       Event/Summary/Tensor parsing, TF1+TF2 normalization
src/loader.rs      logdir scan, parallel initial load, incremental tailing
src/store.rs       in-memory store; scalars keep everything, large payloads
                   (images/audio/histograms) use a deterministic thinning
                   reservoir like TensorBoard's
src/downsample.rs  LTTB + binary-searched step windows
src/server.rs      axum HTTP API + embedded static frontend
web/               vanilla JS + canvas UI (no framework, no build step)
```

Memory model: scalars are 24 bytes/point and kept in full (1.6M points ≈
100 MB RSS). Images/audio/histograms are capped per tag (96/32/512 entries)
with uniform step coverage plus the most recent point, mirroring
TensorBoard's reservoir behavior.
