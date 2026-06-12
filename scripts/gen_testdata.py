#!/usr/bin/env python3
"""Generate golden tfevents files with the OFFICIAL TensorBoard writer.

`tensorboard.summary.writer.event_file_writer.EventFileWriter` is the exact
code path torch.utils.tensorboard uses, so files produced here are
bit-faithful to what real training runs emit. We write two runs:

  run_tf1/  — TF1-style summaries (simple_value, Summary.Image,
              HistogramProto, Summary.Audio): what PyTorch/tensorboardX emit.
  run_tf2/  — TF2-style tensor summaries with plugin metadata (metadata only
              on the FIRST event per tag, like tf.summary): what TF2 emits.

A manifest.json records every expected value so the Rust integration test
can verify the parsed output exactly.

Run with:  uv run --with tensorboard --with numpy --with pillow scripts/gen_testdata.py
"""

import io
import json
import math
import os
import shutil
import wave

import numpy as np
from PIL import Image

from tensorboard.compat.proto import event_pb2, summary_pb2, tensor_pb2
from tensorboard.compat.proto.tensor_shape_pb2 import TensorShapeProto
from tensorboard.summary.writer.event_file_writer import EventFileWriter

OUT = os.path.join(os.path.dirname(__file__), "..", "testdata", "golden")
manifest = {"run_tf1": {}, "run_tf2": {}}

rng = np.random.RandomState(42)


def f32(x):
    """Round-trip through float32, since simple_value is a float32."""
    return float(np.float32(x))


def make_png(seed, size=8):
    r = np.random.RandomState(seed)
    arr = r.randint(0, 256, (size, size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue(), size


def make_wav(freq, sr=16000, secs=0.25):
    n = int(sr * secs)
    samples = (np.sin(2 * np.pi * freq * np.arange(n) / sr) * 0.4 * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def scalar_metadata():
    m = summary_pb2.SummaryMetadata()
    m.plugin_data.plugin_name = "scalars"
    return m


def write_run_tf1(logdir):
    w = EventFileWriter(logdir)
    exp = manifest["run_tf1"]

    # --- scalars: two tags, 300 steps each, exact values recorded
    exp["scalars"] = {"loss/train": [], "accuracy": []}
    for step in range(300):
        loss = f32(math.exp(-step / 60.0) + 0.05 * math.sin(step / 7.0))
        acc = f32(1.0 - math.exp(-step / 80.0))
        for tag, val in [("loss/train", loss), ("accuracy", acc)]:
            s = summary_pb2.Summary()
            s.value.add(tag=tag, simple_value=val)
            ev = event_pb2.Event(wall_time=1700000000.0 + step, step=step, summary=s)
            w.add_event(ev)
            exp["scalars"][tag].append([step, val])

    # --- histogram: 20 steps of a drifting normal, via HistogramProto
    exp["histograms"] = {"weights": []}
    for i, step in enumerate(range(0, 200, 10)):
        data = rng.normal(loc=i * 0.1, scale=1.0, size=1000)
        counts, edges = np.histogram(data, bins=30)
        h = summary_pb2.HistogramProto(
            min=float(data.min()),
            max=float(data.max()),
            num=int(data.size),
            sum=float(data.sum()),
            sum_squares=float((data * data).sum()),
        )
        # TF convention: bucket_limit are right edges; first bucket's left
        # edge is implicit (min).
        h.bucket_limit.extend(edges[1:].tolist())
        h.bucket.extend(counts.tolist())
        s = summary_pb2.Summary()
        s.value.add(tag="weights", histo=h)
        w.add_event(event_pb2.Event(wall_time=1700000000.0 + step, step=step, summary=s))
        exp["histograms"]["weights"].append({"step": step, "total_count": int(counts.sum())})

    # --- image: 3 steps, exact PNG bytes recorded (sha-less: length+head)
    exp["images"] = {"sample": []}
    for i, step in enumerate([0, 50, 100]):
        png, size = make_png(seed=step)
        img = summary_pb2.Summary.Image(
            height=size, width=size, colorspace=3, encoded_image_string=png
        )
        s = summary_pb2.Summary()
        s.value.add(tag="sample", image=img)
        w.add_event(event_pb2.Event(wall_time=1700000000.0 + step, step=step, summary=s))
        exp["images"]["sample"].append(
            {"step": step, "len": len(png), "head_hex": png[:8].hex(), "width": size, "height": size}
        )

    # --- audio: 2 steps of WAV
    exp["audio"] = {"voice": []}
    for step, freq in [(0, 440.0), (10, 880.0)]:
        wav = make_wav(freq)
        a = summary_pb2.Summary.Audio(
            sample_rate=16000.0,
            num_channels=1,
            length_frames=4000,
            encoded_audio_string=wav,
            content_type="audio/wav",
        )
        s = summary_pb2.Summary()
        s.value.add(tag="voice", audio=a)
        w.add_event(event_pb2.Event(wall_time=1700000000.0 + step, step=step, summary=s))
        exp["audio"]["voice"].append({"step": step, "len": len(wav), "head_hex": wav[:4].hex()})

    # --- hparams, built the same way torch.utils.tensorboard.add_hparams
    # does: a SessionStartInfo proto in the metadata content, no tensor.
    from tensorboard.plugins.hparams import plugin_data_pb2

    ssi = plugin_data_pb2.SessionStartInfo()
    ssi.hparams["lr"].number_value = 0.001
    ssi.hparams["batch_size"].number_value = 64
    ssi.hparams["optimizer"].string_value = "adam"
    ssi.hparams["nesterov"].bool_value = True
    content = plugin_data_pb2.HParamsPluginData(session_start_info=ssi, version=0)
    smd = summary_pb2.SummaryMetadata(
        plugin_data=summary_pb2.SummaryMetadata.PluginData(
            plugin_name="hparams", content=content.SerializeToString()
        )
    )
    s = summary_pb2.Summary()
    s.value.add(tag="_hparams_/session_start_info", metadata=smd)
    w.add_event(event_pb2.Event(wall_time=1700000000.0, step=0, summary=s))
    exp["hparams"] = {"lr": 0.001, "batch_size": 64, "optimizer": "adam", "nesterov": True}

    w.close()


def tensor_f32(val):
    return tensor_pb2.TensorProto(dtype=1, float_val=[val])  # DT_FLOAT


def write_run_tf2(logdir):
    w = EventFileWriter(logdir)
    exp = manifest["run_tf2"]

    def add_value(step, tag, tensor, plugin, first):
        s = summary_pb2.Summary()
        v = s.value.add(tag=tag)
        v.tensor.CopyFrom(tensor)
        if first:
            # TF2 writers attach plugin metadata only to the first event.
            v.metadata.plugin_data.plugin_name = plugin
        w.add_event(event_pb2.Event(wall_time=1700000000.0 + step, step=step, summary=s))

    # --- scalars via DT_FLOAT tensors
    exp["scalars"] = {"epoch_loss": []}
    for step in range(150):
        val = f32(2.0 * math.exp(-step / 40.0))
        add_value(step, "epoch_loss", tensor_f32(val), "scalars", first=(step == 0))
        exp["scalars"]["epoch_loss"].append([step, val])

    # --- TF2 histogram: shape [k,3] double tensor (left, right, count)
    exp["histograms"] = {"activations": []}
    for i, step in enumerate(range(0, 50, 10)):
        data = rng.normal(loc=0.0, scale=1.0 + i * 0.2, size=500)
        counts, edges = np.histogram(data, bins=10)
        triplets = np.stack([edges[:-1], edges[1:], counts.astype(np.float64)], axis=1)
        t = tensor_pb2.TensorProto(
            dtype=2,  # DT_DOUBLE
            tensor_content=triplets.astype("<f8").tobytes(),
            tensor_shape=TensorShapeProto(
                dim=[TensorShapeProto.Dim(size=triplets.shape[0]), TensorShapeProto.Dim(size=3)]
            ),
        )
        add_value(step, "activations", t, "histograms", first=(i == 0))
        exp["histograms"]["activations"].append({"step": step, "total_count": int(counts.sum())})

    # --- TF2 images: string tensor [width, height, png, png]
    exp["images"] = {"generated": []}
    png_a, size = make_png(seed=777)
    png_b, _ = make_png(seed=778)
    t = tensor_pb2.TensorProto(
        dtype=7,  # DT_STRING
        string_val=[str(size).encode(), str(size).encode(), png_a, png_b],
        tensor_shape=TensorShapeProto(dim=[TensorShapeProto.Dim(size=4)]),
    )
    add_value(0, "generated", t, "images", first=True)
    exp["images"]["generated"].append(
        {"step": 0, "count": 2, "len0": len(png_a), "head0_hex": png_a[:8].hex(), "len1": len(png_b)}
    )

    # --- TF2 text
    exp["text"] = {"notes": []}
    for step, msg in [(0, "hello **world**"), (5, "step five: åäö ünïcode ✓")]:
        t = tensor_pb2.TensorProto(
            dtype=7,
            string_val=[msg.encode("utf-8")],
            tensor_shape=TensorShapeProto(dim=[TensorShapeProto.Dim(size=1)]),
        )
        add_value(step, "notes", t, "text", first=(step == 0))
        exp["text"]["notes"].append({"step": step, "text": msg})

    # --- TF2 audio: string tensor [[wav, label]]
    exp["audio"] = {"tone": []}
    wav = make_wav(660.0)
    t = tensor_pb2.TensorProto(
        dtype=7,
        string_val=[wav, b"a 660Hz tone"],
        tensor_shape=TensorShapeProto(
            dim=[TensorShapeProto.Dim(size=1), TensorShapeProto.Dim(size=2)]
        ),
    )
    add_value(0, "tone", t, "audio", first=True)
    exp["audio"]["tone"].append({"step": 0, "len": len(wav), "label": "a 660Hz tone"})

    w.close()


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    write_run_tf1(os.path.join(OUT, "run_tf1"))
    write_run_tf2(os.path.join(OUT, "run_tf2"))
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    for root, _, files in os.walk(OUT):
        for fn in files:
            p = os.path.join(root, fn)
            print(f"{os.path.getsize(p):>10}  {os.path.relpath(p, OUT)}")


if __name__ == "__main__":
    main()
