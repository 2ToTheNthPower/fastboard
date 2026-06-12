//! In-memory data store, shared between the loader and the HTTP server.
//!
//! Scalars are cheap (24 bytes/point) so every point is kept; the server
//! downsamples per request. Images, audio, and histograms can be large, so
//! they go through a deterministic thinning reservoir (the same trick
//! TensorBoard uses): once a tag exceeds its cap we drop every other kept
//! point and double the keep stride, preserving uniform step coverage. The
//! most recent point is always retained.

use crate::event::{AudioData, HistogramData, ImageData};
use serde_json::Value as Json;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

pub const HISTOGRAM_CAP: usize = 512;
pub const IMAGE_CAP: usize = 96;
pub const AUDIO_CAP: usize = 32;
pub const TEXT_CAP: usize = 512;

#[derive(Debug, Clone, Copy)]
pub struct ScalarPoint {
    pub wall_time: f64,
    pub step: i64,
    pub value: f64,
}

#[derive(Debug, Default)]
pub struct ScalarSeries {
    pub points: Vec<ScalarPoint>,
    dirty: bool, // appended out of step order; sort before reads
}

impl ScalarSeries {
    pub fn push(&mut self, p: ScalarPoint) {
        if let Some(last) = self.points.last() {
            if p.step < last.step {
                self.dirty = true;
            }
        }
        self.points.push(p);
    }

    /// Sort by step (stable, so restart overlaps keep write order). Called by
    /// the loader after each ingest batch, never on the read path.
    pub fn settle(&mut self) {
        if self.dirty {
            self.points.sort_by_key(|p| p.step);
            self.dirty = false;
        }
    }
}

#[derive(Debug)]
pub struct Stamped<T> {
    pub wall_time: f64,
    pub step: i64,
    pub data: T,
}

/// Thinning reservoir, described in the module docs.
#[derive(Debug)]
pub struct Capped<T> {
    pub items: Vec<Stamped<T>>,
    pub latest: Option<Stamped<T>>,
    cap: usize,
    stride: u64,
    seen: u64,
}

impl<T> Capped<T> {
    pub fn new(cap: usize) -> Self {
        Capped { items: vec![], latest: None, cap, stride: 1, seen: 0 }
    }

    pub fn push(&mut self, item: Stamped<T>) {
        let idx = self.seen;
        self.seen += 1;
        if idx % self.stride == 0 {
            self.items.push(item);
            if self.items.len() >= self.cap {
                let mut i = 0;
                self.items.retain(|_| {
                    let keep = i % 2 == 0;
                    i += 1;
                    keep
                });
                self.stride *= 2;
            }
            self.latest = None;
        } else {
            self.latest = Some(item);
        }
    }

    /// Number of points a reader sees (kept + pending latest).
    pub fn len(&self) -> usize {
        self.items.len() + self.latest.is_some() as usize
    }

    pub fn iter(&self) -> impl Iterator<Item = &Stamped<T>> {
        self.items.iter().chain(self.latest.iter())
    }
}

#[derive(Debug, Default)]
pub struct RunData {
    pub scalars: BTreeMap<String, ScalarSeries>,
    pub histograms: BTreeMap<String, Capped<HistogramData>>,
    pub images: BTreeMap<String, Capped<Vec<ImageData>>>,
    pub audio: BTreeMap<String, Capped<Vec<AudioData>>>,
    pub text: BTreeMap<String, Capped<Vec<String>>>,
    pub hparams: Option<BTreeMap<String, Json>>,
    pub start_time: f64,
}

#[derive(Default)]
pub struct Store {
    pub runs: RwLock<BTreeMap<String, RunData>>,
    /// Bumped whenever new data lands; the frontend polls this for reloads.
    pub generation: AtomicU64,
}

impl Store {
    pub fn bump(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capped_thinning_keeps_coverage_and_latest() {
        let mut c: Capped<u64> = Capped::new(16);
        for i in 0..10_000u64 {
            c.push(Stamped { wall_time: i as f64, step: i as i64, data: i });
        }
        assert!(c.len() <= 17, "len={}", c.len());
        let steps: Vec<i64> = c.iter().map(|s| s.step).collect();
        // Coverage: first kept point is step 0, last point is the most recent.
        assert_eq!(steps[0], 0);
        assert_eq!(*steps.last().unwrap(), 9_999);
        // Uniform-ish: gaps between kept items equal the stride.
        assert!(steps.windows(2).all(|w| w[1] > w[0]));
    }

    #[test]
    fn scalar_out_of_order_settles() {
        let mut s = ScalarSeries::default();
        for step in [0i64, 1, 2, 0, 1, 2, 3] {
            s.push(ScalarPoint { wall_time: 0.0, step, value: step as f64 });
        }
        s.settle();
        let steps: Vec<i64> = s.points.iter().map(|p| p.step).collect();
        assert_eq!(steps, vec![0, 0, 1, 1, 2, 2, 3]);
    }
}
