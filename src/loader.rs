//! Logdir scanning and event-file ingestion.
//!
//! Layout matches TensorBoard: every directory under the logdir that
//! contains at least one `*tfevents*` file is a "run", named by its relative
//! path ("." for the logdir root). Initial load parses runs in parallel;
//! afterwards a poll loop tails growing files incrementally (we remember a
//! byte offset per file and only parse appended records).

use crate::event::{self, Item, PluginMemory};
use crate::store::{Capped, RunData, ScalarPoint, Stamped, Store};
use crate::store::{AUDIO_CAP, HISTOGRAM_CAP, IMAGE_CAP, TEXT_CAP};
use crate::tfrecord::{self, RecordError};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use walkdir::WalkDir;

pub const POLL_INTERVAL: Duration = Duration::from_secs(5);

#[derive(Default)]
struct FileState {
    offset: u64,
    /// Set when we hit a CRC error; the file is abandoned from that offset.
    corrupt: bool,
}

#[derive(Default)]
struct RunState {
    files: HashMap<PathBuf, FileState>,
    plugins: PluginMemory,
}

pub struct Loader {
    logdir: PathBuf,
    store: Arc<Store>,
    runs: HashMap<String, RunState>,
}

fn is_event_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(|n| n.contains("tfevents"))
        .unwrap_or(false)
}

impl Loader {
    pub fn new(logdir: PathBuf, store: Arc<Store>) -> Self {
        Loader { logdir, store, runs: HashMap::new() }
    }

    /// run name -> sorted list of event files
    fn scan(&self) -> BTreeMap<String, Vec<PathBuf>> {
        let mut runs: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
        for entry in WalkDir::new(&self.logdir)
            .follow_links(true)
            .into_iter()
            .filter_map(|e| e.ok())
        {
            if !entry.file_type().is_file() || !is_event_file(entry.path()) {
                continue;
            }
            let rel = entry
                .path()
                .parent()
                .and_then(|p| p.strip_prefix(&self.logdir).ok())
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_default();
            let run = if rel.is_empty() { ".".to_string() } else { rel };
            runs.entry(run).or_default().push(entry.path().to_path_buf());
        }
        // Within a run, files are read in filename order — names embed the
        // creation timestamp, so this is chronological, same as TensorBoard.
        for files in runs.values_mut() {
            files.sort();
        }
        runs
    }

    /// Initial load: all runs in parallel. Returns total events ingested.
    pub fn initial_load(&mut self) -> u64 {
        let scan = self.scan();
        let results: Vec<(String, RunData, RunState, u64)> = scan
            .into_par_iter()
            .map(|(run, files)| {
                let mut data = RunData::default();
                let mut state = RunState::default();
                let mut count = 0u64;
                for path in files {
                    count += ingest_file(&path, &mut data, &mut state);
                }
                (run, data, state, count)
            })
            .collect();

        let mut total = 0;
        let mut runs = self.store.runs.write().unwrap();
        for (run, data, state, count) in results {
            total += count;
            self.runs.insert(run.clone(), state);
            runs.insert(run, data);
        }
        drop(runs);
        if total > 0 {
            self.store.bump();
        }
        total
    }

    /// One incremental pass: pick up new files and appended bytes.
    pub fn poll_once(&mut self) -> u64 {
        let scan = self.scan();
        let mut total = 0u64;
        for (run, files) in scan {
            let state = self.runs.entry(run.clone()).or_default();
            let needs_work = files.iter().any(|path| {
                let known = state.files.get(path);
                let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                match known {
                    None => size > 0,
                    Some(fs) => !fs.corrupt && size > fs.offset,
                }
            });
            if !needs_work {
                continue;
            }
            let mut runs = self.store.runs.write().unwrap();
            let data = runs.entry(run).or_default();
            for path in files {
                total += ingest_file(&path, data, state);
            }
        }
        if total > 0 {
            self.store.bump();
        }
        total
    }

    pub fn run_forever(mut self) {
        loop {
            std::thread::sleep(POLL_INTERVAL);
            self.poll_once();
        }
    }
}

/// Parse records from `path` starting at the remembered offset, apply them
/// to `data`. Returns the number of events ingested.
fn ingest_file(path: &Path, data: &mut RunData, state: &mut RunState) -> u64 {
    let fs = state.files.entry(path.to_path_buf()).or_default();
    if fs.corrupt {
        return 0;
    }
    let Ok(buf) = std::fs::read(path) else {
        return 0;
    };
    if (fs.offset as usize) >= buf.len() {
        return 0;
    }

    let mut offset = fs.offset as usize;
    let mut count = 0u64;
    let mut touched_scalars: Vec<(String,)> = vec![];
    loop {
        match tfrecord::read_record(&buf, offset) {
            Ok(Some((record, next))) => {
                if let Ok(ev) = event::parse_event(record, &mut state.plugins) {
                    apply_event(ev, data, &mut touched_scalars);
                    count += 1;
                }
                offset = next;
            }
            Ok(None) => break,
            Err(RecordError::Incomplete) => break, // writer mid-append; resume next poll
            Err(RecordError::BadCrc) => {
                eprintln!(
                    "fastboard: CRC mismatch in {} at byte {offset}; ignoring rest of file",
                    path.display()
                );
                fs.corrupt = true;
                break;
            }
        }
    }
    fs.offset = offset as u64;

    // Restore step-sorted order for any series that received points.
    for (tag,) in touched_scalars {
        if let Some(s) = data.scalars.get_mut(&tag) {
            s.settle();
        }
    }
    count
}

fn apply_event(ev: event::ParsedEvent, data: &mut RunData, touched: &mut Vec<(String,)>) {
    if data.start_time == 0.0 || (ev.wall_time > 0.0 && ev.wall_time < data.start_time) {
        if ev.wall_time > 0.0 {
            data.start_time = ev.wall_time;
        }
    }
    for v in ev.values {
        let (wall_time, step) = (ev.wall_time, ev.step);
        match v.item {
            Item::Scalar(value) => {
                if !touched.iter().any(|(t,)| *t == v.tag) {
                    touched.push((v.tag.clone(),));
                }
                data.scalars
                    .entry(v.tag)
                    .or_default()
                    .push(ScalarPoint { wall_time, step, value });
            }
            Item::Histogram(h) => {
                data.histograms
                    .entry(v.tag)
                    .or_insert_with(|| Capped::new(HISTOGRAM_CAP))
                    .push(Stamped { wall_time, step, data: h });
            }
            Item::Images(imgs) => {
                data.images
                    .entry(v.tag)
                    .or_insert_with(|| Capped::new(IMAGE_CAP))
                    .push(Stamped { wall_time, step, data: imgs });
            }
            Item::Audio(clips) => {
                data.audio
                    .entry(v.tag)
                    .or_insert_with(|| Capped::new(AUDIO_CAP))
                    .push(Stamped { wall_time, step, data: clips });
            }
            Item::Text(texts) => {
                data.text
                    .entry(v.tag)
                    .or_insert_with(|| Capped::new(TEXT_CAP))
                    .push(Stamped { wall_time, step, data: texts });
            }
            Item::HParams(content) => {
                if let Some(pairs) = event::parse_hparams(&content) {
                    let map = data.hparams.get_or_insert_with(BTreeMap::new);
                    for (k, val) in pairs {
                        map.insert(k, val);
                    }
                }
            }
        }
    }
}
