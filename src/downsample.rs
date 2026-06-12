//! Largest-Triangle-Three-Buckets downsampling.
//!
//! Charts only have ~1000 horizontal pixels, so sending a million scalar
//! points is pure waste. LTTB picks the points that preserve the visual
//! shape of the line (spikes survive, unlike uniform striding).

use crate::store::ScalarPoint;

pub fn lttb(points: &[ScalarPoint], threshold: usize) -> Vec<ScalarPoint> {
    let n = points.len();
    if threshold == 0 || n <= threshold || threshold < 3 {
        return points.to_vec();
    }
    let mut out = Vec::with_capacity(threshold);
    let bucket_size = (n - 2) as f64 / (threshold - 2) as f64;
    out.push(points[0]);
    let mut a = 0usize;

    for i in 0..threshold - 2 {
        // Average of the NEXT bucket (anchor for triangle area).
        let next_start = ((i + 1) as f64 * bucket_size) as usize + 1;
        let next_end = (((i + 2) as f64 * bucket_size) as usize + 1).min(n);
        let (mut avg_x, mut avg_y) = (0.0f64, 0.0f64);
        let span = (next_end - next_start).max(1);
        for p in &points[next_start.min(n - 1)..next_end] {
            avg_x += p.step as f64;
            avg_y += p.value;
        }
        avg_x /= span as f64;
        avg_y /= span as f64;

        // Current bucket: pick the point forming the largest triangle with
        // the previously selected point and the next bucket's average.
        let start = (i as f64 * bucket_size) as usize + 1;
        let end = (((i + 1) as f64 * bucket_size) as usize + 1).min(n - 1);
        let ax = points[a].step as f64;
        let ay = if points[a].value.is_finite() { points[a].value } else { 0.0 };
        let mut best = start;
        let mut best_area = -1.0f64;
        for (j, p) in points[start..end].iter().enumerate() {
            let py = if p.value.is_finite() { p.value } else { 0.0 };
            let area = ((ax - avg_x) * (py - ay) - (ax - p.step as f64) * (avg_y - ay)).abs();
            // NaN/Inf points must still be representable: give them a chance
            // by treating their area as computed with y=0 (above).
            if area > best_area {
                best_area = area;
                best = start + j;
            }
        }
        out.push(points[best]);
        a = best;
    }
    out.push(points[n - 1]);
    out
}

/// Slice of `points` restricted to [min_step, max_step], using binary search
/// (points are sorted by step). This is what powers zoom: the frontend
/// re-requests full resolution for just the visible window.
pub fn step_window(points: &[ScalarPoint], min_step: Option<i64>, max_step: Option<i64>) -> &[ScalarPoint] {
    let lo = match min_step {
        Some(m) => points.partition_point(|p| p.step < m),
        None => 0,
    };
    let hi = match max_step {
        Some(m) => points.partition_point(|p| p.step <= m),
        None => points.len(),
    };
    &points[lo..hi.max(lo)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pts(vals: &[(i64, f64)]) -> Vec<ScalarPoint> {
        vals.iter()
            .map(|&(step, value)| ScalarPoint { wall_time: 0.0, step, value })
            .collect()
    }

    #[test]
    fn preserves_spikes() {
        // Flat line with one huge spike; uniform striding could miss it.
        let mut data: Vec<(i64, f64)> = (0..10_000).map(|i| (i, 1.0)).collect();
        data[7_777].1 = 100.0;
        let down = lttb(&pts(&data), 200);
        assert_eq!(down.len(), 200);
        assert!(down.iter().any(|p| p.value == 100.0), "spike lost");
        assert_eq!(down[0].step, 0);
        assert_eq!(down.last().unwrap().step, 9_999);
    }

    #[test]
    fn short_series_untouched() {
        let data: Vec<(i64, f64)> = (0..50).map(|i| (i, i as f64)).collect();
        assert_eq!(lttb(&pts(&data), 200).len(), 50);
    }

    #[test]
    fn window_bounds() {
        let data: Vec<(i64, f64)> = (0..100).map(|i| (i * 2, i as f64)).collect();
        let p = pts(&data);
        let w = step_window(&p, Some(10), Some(20));
        let steps: Vec<i64> = w.iter().map(|p| p.step).collect();
        assert_eq!(steps, vec![10, 12, 14, 16, 18, 20]);
        assert_eq!(step_window(&p, None, None).len(), 100);
        assert!(step_window(&p, Some(1_000), None).is_empty());
    }
}
