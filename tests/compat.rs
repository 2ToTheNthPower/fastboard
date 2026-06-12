//! Backward-compatibility tests against golden tfevents files written by the
//! OFFICIAL TensorBoard writer (`tensorboard.summary.writer.EventFileWriter`,
//! the same code torch.utils.tensorboard uses).
//!
//! Regenerate the golden files with:
//!   uv run --with tensorboard --with numpy --with pillow scripts/gen_testdata.py

use fastboard::loader::Loader;
use fastboard::store::Store;
use serde_json::Value as Json;
use std::path::PathBuf;
use std::sync::Arc;

fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/golden")
}

fn load_golden() -> (Arc<Store>, Json) {
    let dir = golden_dir();
    assert!(
        dir.is_dir(),
        "golden testdata missing — run: uv run --with tensorboard --with numpy --with pillow scripts/gen_testdata.py"
    );
    let manifest: Json =
        serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let store = Arc::new(Store::default());
    let mut loader = Loader::new(dir, store.clone());
    let events = loader.initial_load();
    assert!(events > 0, "no events ingested from golden dir");
    (store, manifest)
}

#[test]
fn golden_scalars_exact() {
    let (store, manifest) = load_golden();
    let runs = store.runs.read().unwrap();
    for (run, style) in [("run_tf1", "TF1"), ("run_tf2", "TF2")] {
        let data = runs.get(run).unwrap_or_else(|| panic!("{run} missing"));
        let expected = manifest[run]["scalars"].as_object().unwrap();
        for (tag, points) in expected {
            let series = data
                .scalars
                .get(tag)
                .unwrap_or_else(|| panic!("{style} scalar tag {tag} missing"));
            let exp = points.as_array().unwrap();
            assert_eq!(series.points.len(), exp.len(), "{style} {tag} point count");
            for (got, want) in series.points.iter().zip(exp) {
                let wstep = want[0].as_i64().unwrap();
                let wval = want[1].as_f64().unwrap();
                assert_eq!(got.step, wstep, "{style} {tag} step");
                // Values were float32 on the wire; parsing must be exact.
                assert_eq!(got.value, wval, "{style} {tag} value at step {wstep}");
            }
        }
    }
}

#[test]
fn golden_histograms() {
    let (store, manifest) = load_golden();
    let runs = store.runs.read().unwrap();
    for (run, tag) in [("run_tf1", "weights"), ("run_tf2", "activations")] {
        let data = runs.get(run).unwrap();
        let series = data
            .histograms
            .get(tag)
            .unwrap_or_else(|| panic!("{run} histogram {tag} missing"));
        let expected = manifest[run]["histograms"][tag].as_array().unwrap();
        let got: Vec<_> = series.iter().collect();
        assert_eq!(got.len(), expected.len(), "{run}/{tag} step count");
        for (g, e) in got.iter().zip(expected) {
            assert_eq!(g.step, e["step"].as_i64().unwrap());
            let total: f64 = g.data.buckets.iter().map(|b| b[2]).sum();
            assert_eq!(
                total as i64,
                e["total_count"].as_i64().unwrap(),
                "{run}/{tag} step {} total count",
                g.step
            );
            // Edges must be finite and ordered after TF1 DBL_MAX clamping.
            for b in &g.data.buckets {
                assert!(b[0].is_finite() && b[1].is_finite(), "non-finite edge");
                assert!(b[0] <= b[1], "left {} > right {}", b[0], b[1]);
            }
        }
    }
}

#[test]
fn golden_images_bytes_roundtrip() {
    let (store, manifest) = load_golden();
    let runs = store.runs.read().unwrap();

    // TF1: Summary.Image
    let tf1 = runs.get("run_tf1").unwrap();
    let series = tf1.images.get("sample").unwrap();
    let expected = manifest["run_tf1"]["images"]["sample"].as_array().unwrap();
    let got: Vec<_> = series.iter().collect();
    assert_eq!(got.len(), expected.len());
    for (g, e) in got.iter().zip(expected) {
        assert_eq!(g.step, e["step"].as_i64().unwrap());
        let img = &g.data[0];
        assert_eq!(img.bytes.len(), e["len"].as_u64().unwrap() as usize, "PNG length");
        let head: String = img.bytes[..8].iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(head, e["head_hex"].as_str().unwrap(), "PNG header bytes");
        assert_eq!(img.width, e["width"].as_i64().unwrap());
        assert_eq!(img.height, e["height"].as_i64().unwrap());
    }

    // TF2: string tensor [w, h, png_a, png_b] — two samples in one step
    let tf2 = runs.get("run_tf2").unwrap();
    let series = tf2.images.get("generated").unwrap();
    let e = &manifest["run_tf2"]["images"]["generated"][0];
    let g = series.iter().next().unwrap();
    assert_eq!(g.data.len(), e["count"].as_u64().unwrap() as usize);
    assert_eq!(g.data[0].bytes.len(), e["len0"].as_u64().unwrap() as usize);
    assert_eq!(g.data[1].bytes.len(), e["len1"].as_u64().unwrap() as usize);
    let head: String = g.data[0].bytes[..8].iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(head, e["head0_hex"].as_str().unwrap());
}

#[test]
fn golden_audio() {
    let (store, manifest) = load_golden();
    let runs = store.runs.read().unwrap();

    let tf1 = runs.get("run_tf1").unwrap();
    let series = tf1.audio.get("voice").unwrap();
    let expected = manifest["run_tf1"]["audio"]["voice"].as_array().unwrap();
    let got: Vec<_> = series.iter().collect();
    assert_eq!(got.len(), expected.len());
    for (g, e) in got.iter().zip(expected) {
        let clip = &g.data[0];
        assert_eq!(clip.bytes.len(), e["len"].as_u64().unwrap() as usize);
        let head: String = clip.bytes[..4].iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(head, e["head_hex"].as_str().unwrap()); // "RIFF"
        assert_eq!(clip.sample_rate, 16000.0);
        assert_eq!(clip.content_type, "audio/wav");
    }

    let tf2 = runs.get("run_tf2").unwrap();
    let series = tf2.audio.get("tone").unwrap();
    let e = &manifest["run_tf2"]["audio"]["tone"][0];
    let g = series.iter().next().unwrap();
    assert_eq!(g.data[0].bytes.len(), e["len"].as_u64().unwrap() as usize);
    assert_eq!(g.data[0].label, e["label"].as_str().unwrap());
}

#[test]
fn golden_text_unicode() {
    let (store, manifest) = load_golden();
    let runs = store.runs.read().unwrap();
    let tf2 = runs.get("run_tf2").unwrap();
    let series = tf2.text.get("notes").unwrap();
    let expected = manifest["run_tf2"]["text"]["notes"].as_array().unwrap();
    let got: Vec<_> = series.iter().collect();
    assert_eq!(got.len(), expected.len());
    for (g, e) in got.iter().zip(expected) {
        assert_eq!(g.step, e["step"].as_i64().unwrap());
        assert_eq!(g.data[0], e["text"].as_str().unwrap());
    }
}

#[test]
fn golden_hparams() {
    let (store, manifest) = load_golden();
    let runs = store.runs.read().unwrap();
    let tf1 = runs.get("run_tf1").unwrap();
    let hp = tf1.hparams.as_ref().expect("hparams parsed");
    let expected = manifest["run_tf1"]["hparams"].as_object().unwrap();
    for (k, want) in expected {
        let got = hp.get(k).unwrap_or_else(|| panic!("hparam {k} missing"));
        match want {
            Json::Number(n) => assert_eq!(got.as_f64(), n.as_f64(), "hparam {k}"),
            Json::String(s) => assert_eq!(got.as_str(), Some(s.as_str()), "hparam {k}"),
            Json::Bool(b) => assert_eq!(got.as_bool(), Some(*b), "hparam {k}"),
            _ => panic!("unexpected hparam type"),
        }
    }
}

#[test]
fn incremental_tailing_matches_full_read() {
    // Simulate a live training run: copy a golden file in two halves and
    // verify poll_once() picks up the appended remainder seamlessly.
    let dir = golden_dir().join("run_tf1");
    let src = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .find(|e| e.file_name().to_string_lossy().contains("tfevents"))
        .expect("golden event file");
    let bytes = std::fs::read(src.path()).unwrap();

    let tmp = std::env::temp_dir().join(format!("fastboard_tail_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let rundir = tmp.join("live_run");
    std::fs::create_dir_all(&rundir).unwrap();
    let dst = rundir.join("events.out.tfevents.123.host.1.0");

    // First half: cut mid-file (probably mid-record — must not error).
    std::fs::write(&dst, &bytes[..bytes.len() / 2]).unwrap();
    let store = Arc::new(Store::default());
    let mut loader = Loader::new(tmp.clone(), store.clone());
    let first = loader.initial_load();
    assert!(first > 0);
    let gen0 = store.generation();

    // Append the rest, poll, and compare against a fresh full load.
    std::fs::write(&dst, &bytes).unwrap();
    let more = loader.poll_once();
    assert!(more > 0, "tailing ingested nothing");
    assert!(store.generation() > gen0, "generation not bumped");

    let full_store = Arc::new(Store::default());
    Loader::new(tmp.clone(), full_store.clone()).initial_load();

    let a = store.runs.read().unwrap();
    let b = full_store.runs.read().unwrap();
    let (ra, rb) = (a.get("live_run").unwrap(), b.get("live_run").unwrap());
    assert_eq!(ra.scalars.len(), rb.scalars.len());
    for (tag, sa) in &ra.scalars {
        let sb = &rb.scalars[tag];
        assert_eq!(sa.points.len(), sb.points.len(), "tag {tag}");
        for (pa, pb) in sa.points.iter().zip(&sb.points) {
            assert_eq!(pa.step, pb.step);
            assert_eq!(pa.value, pb.value);
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
}
