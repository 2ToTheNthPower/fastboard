//! Real-world backward compatibility: parse tfevents files downloaded from
//! public HuggingFace model repos (written by torch.utils.tensorboard via
//! the HF Trainer between 2022 and 2024) and verify fastboard's output is
//! identical to what TensorBoard's own EventAccumulator extracts.
//!
//! Data: scripts/fetch_hf_testdata.sh
//! Truth: uv run --with tensorboard python scripts/dump_truth.py

use fastboard::loader::Loader;
use fastboard::store::Store;
use serde_json::Value as Json;
use std::path::PathBuf;
use std::sync::Arc;

fn hf_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/hf")
}

#[test]
fn matches_tensorboard_event_accumulator_exactly() {
    let dir = hf_dir();
    assert!(
        dir.is_dir() && dir.join("truth.json").is_file(),
        "HF testdata missing — run scripts/fetch_hf_testdata.sh then \
         `uv run --with tensorboard python scripts/dump_truth.py`"
    );
    let truth: Json =
        serde_json::from_str(&std::fs::read_to_string(dir.join("truth.json")).unwrap()).unwrap();

    let store = Arc::new(Store::default());
    Loader::new(dir, store.clone()).initial_load();
    let runs = store.runs.read().unwrap();

    let mut checked_points = 0usize;
    for (run, expected) in truth.as_object().unwrap() {
        let data = runs
            .get(run)
            .unwrap_or_else(|| panic!("run {run} missing (have: {:?})", runs.keys().collect::<Vec<_>>()));
        let exp_scalars = expected["scalars"].as_object().unwrap();
        assert_eq!(
            data.scalars.len(),
            exp_scalars.len(),
            "run {run}: scalar tag count (fastboard: {:?})",
            data.scalars.keys().collect::<Vec<_>>()
        );
        for (tag, points) in exp_scalars {
            let series = data
                .scalars
                .get(tag)
                .unwrap_or_else(|| panic!("run {run} tag {tag} missing"));
            let exp = points.as_array().unwrap();
            assert_eq!(series.points.len(), exp.len(), "run {run} tag {tag} count");
            for (got, want) in series.points.iter().zip(exp) {
                assert_eq!(got.wall_time, want[0].as_f64().unwrap(), "{run}/{tag} wall_time");
                assert_eq!(got.step, want[1].as_i64().unwrap(), "{run}/{tag} step");
                assert_eq!(got.value, want[2].as_f64().unwrap(), "{run}/{tag} value");
                checked_points += 1;
            }
        }
    }
    assert!(checked_points > 250, "only {checked_points} points checked");
    println!("verified {checked_points} scalar points bit-exact vs EventAccumulator");
}

#[test]
fn hf_torch_hparams_parsed() {
    // The wav2vec2 repo includes a torch add_hparams session file.
    let store = Arc::new(Store::default());
    Loader::new(hf_dir(), store.clone()).initial_load();
    let runs = store.runs.read().unwrap();
    let hp_run = runs
        .get("wav2vec2_filipino/run1/hparams")
        .expect("hparams run missing");
    let hp = hp_run.hparams.as_ref().expect("hparams not parsed");
    assert!(!hp.is_empty(), "hparams empty");
    // HF Trainer always logs the learning rate.
    assert!(
        hp.keys().any(|k| k.contains("lr") || k.contains("learning_rate")),
        "no learning-rate hparam in {:?}",
        hp.keys().collect::<Vec<_>>()
    );
}
