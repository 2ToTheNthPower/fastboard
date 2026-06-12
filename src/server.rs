//! HTTP API + embedded static frontend (single self-contained binary).

use crate::downsample::{lttb, step_window};
use crate::store::Store;
use axum::extract::{Query, State};
use axum::http::{header, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value as JsonValue};
use std::sync::Arc;

const INDEX_HTML: &str = include_str!("../web/index.html");
const APP_JS: &str = include_str!("../web/app.js");
const CHART_JS: &str = include_str!("../web/chart.js");
const STYLE_CSS: &str = include_str!("../web/style.css");

pub fn router(store: Arc<Store>) -> Router {
    Router::new()
        .route("/", get(|| async { Html(INDEX_HTML) }))
        .route("/app.js", get(|| async { js(APP_JS) }))
        .route("/chart.js", get(|| async { js(CHART_JS) }))
        .route("/style.css", get(|| async { css(STYLE_CSS) }))
        .route("/api/runs", get(api_runs))
        .route("/api/tags", get(api_tags))
        .route("/api/scalars", get(api_scalars).post(api_scalars_post))
        .route("/api/histograms", get(api_histograms))
        .route("/api/images", get(api_images))
        .route("/api/image_data", get(api_image_data))
        .route("/api/audio", get(api_audio))
        .route("/api/audio_data", get(api_audio_data))
        .route("/api/text", get(api_text))
        .route("/api/hparams", get(api_hparams))
        .route("/api/data_status", get(api_data_status))
        .with_state(store)
}

fn js(body: &'static str) -> Response {
    ([(header::CONTENT_TYPE, "application/javascript")], body).into_response()
}

fn css(body: &'static str) -> Response {
    ([(header::CONTENT_TYPE, "text/css")], body).into_response()
}

fn not_found() -> Response {
    (StatusCode::NOT_FOUND, "not found").into_response()
}

async fn api_data_status(State(store): State<Arc<Store>>) -> Json<JsonValue> {
    Json(json!({ "generation": store.generation() }))
}

async fn api_runs(State(store): State<Arc<Store>>) -> Json<JsonValue> {
    let runs = store.runs.read().unwrap();
    let list: Vec<JsonValue> = runs
        .iter()
        .map(|(name, d)| json!({ "name": name, "start_time": d.start_time }))
        .collect();
    Json(json!(list))
}

async fn api_tags(State(store): State<Arc<Store>>) -> Json<JsonValue> {
    let runs = store.runs.read().unwrap();
    let mut scalars = serde_json::Map::new();
    let mut histograms = serde_json::Map::new();
    let mut images = serde_json::Map::new();
    let mut audio = serde_json::Map::new();
    let mut text = serde_json::Map::new();
    for (run, d) in runs.iter() {
        if !d.scalars.is_empty() {
            scalars.insert(run.clone(), json!(d.scalars.keys().collect::<Vec<_>>()));
        }
        if !d.histograms.is_empty() {
            histograms.insert(run.clone(), json!(d.histograms.keys().collect::<Vec<_>>()));
        }
        if !d.images.is_empty() {
            images.insert(run.clone(), json!(d.images.keys().collect::<Vec<_>>()));
        }
        if !d.audio.is_empty() {
            audio.insert(run.clone(), json!(d.audio.keys().collect::<Vec<_>>()));
        }
        if !d.text.is_empty() {
            text.insert(run.clone(), json!(d.text.keys().collect::<Vec<_>>()));
        }
    }
    Json(json!({
        "scalars": scalars,
        "histograms": histograms,
        "images": images,
        "audio": audio,
        "text": text,
    }))
}

#[derive(Deserialize)]
struct ScalarsQuery {
    tag: String,
    runs: String, // comma-separated
    #[serde(default)]
    max_points: Option<usize>,
    #[serde(default)]
    min_step: Option<i64>,
    #[serde(default)]
    max_step: Option<i64>,
}

/// POST body form — run lists with thousands of entries don't fit in a URL.
#[derive(Deserialize)]
struct ScalarsBody {
    tag: String,
    runs: Vec<String>,
    #[serde(default)]
    max_points: Option<usize>,
    #[serde(default)]
    min_step: Option<i64>,
    #[serde(default)]
    max_step: Option<i64>,
}

/// Cap on the total points in one response. With many runs selected, the
/// per-run resolution shrinks so a 1000-run chart costs the same to ship
/// and draw as a 5-run chart.
const SCALARS_POINT_BUDGET: usize = 120_000;
const SCALARS_MIN_PER_RUN: usize = 20;

async fn api_scalars(
    State(store): State<Arc<Store>>,
    Query(q): Query<ScalarsQuery>,
) -> Json<JsonValue> {
    let runs: Vec<String> = q.runs.split(',').filter(|r| !r.is_empty()).map(String::from).collect();
    scalars_response(&store, &q.tag, &runs, q.max_points, q.min_step, q.max_step)
}

async fn api_scalars_post(
    State(store): State<Arc<Store>>,
    Json(q): Json<ScalarsBody>,
) -> Json<JsonValue> {
    scalars_response(&store, &q.tag, &q.runs, q.max_points, q.min_step, q.max_step)
}

/// One request per tag covers all selected runs; each series is windowed
/// (zoom) then LTTB-downsampled to roughly chart-pixel resolution.
fn scalars_response(
    store: &Store,
    tag: &str,
    run_names: &[String],
    max_points: Option<usize>,
    min_step: Option<i64>,
    max_step: Option<i64>,
) -> Json<JsonValue> {
    let requested = max_points.unwrap_or(1500).clamp(3, 100_000);
    let per_run = (SCALARS_POINT_BUDGET / run_names.len().max(1))
        .clamp(SCALARS_MIN_PER_RUN, requested);
    let runs = store.runs.read().unwrap();
    let mut out = serde_json::Map::new();
    for run in run_names {
        let Some(d) = runs.get(run) else { continue };
        let Some(series) = d.scalars.get(tag) else { continue };
        let window = step_window(&series.points, min_step, max_step);
        let down = lttb(window, per_run);
        let pts: Vec<JsonValue> = down
            .iter()
            .map(|p| json!([p.wall_time, p.step, nan_safe(p.value)]))
            .collect();
        out.insert(run.clone(), json!({ "points": pts, "total": window.len() }));
    }
    Json(json!(out))
}

/// JSON has no NaN/Infinity; encode as strings the frontend understands.
fn nan_safe(v: f64) -> JsonValue {
    if v.is_finite() {
        json!(v)
    } else if v.is_nan() {
        json!("NaN")
    } else if v > 0.0 {
        json!("Infinity")
    } else {
        json!("-Infinity")
    }
}

#[derive(Deserialize)]
struct RunTagQuery {
    run: String,
    tag: String,
}

async fn api_histograms(
    State(store): State<Arc<Store>>,
    Query(q): Query<RunTagQuery>,
) -> Response {
    let runs = store.runs.read().unwrap();
    let Some(series) = runs.get(&q.run).and_then(|d| d.histograms.get(&q.tag)) else {
        return not_found();
    };
    let steps: Vec<JsonValue> = series
        .iter()
        .map(|s| {
            json!({
                "wall_time": s.wall_time,
                "step": s.step,
                "min": nan_safe(s.data.min),
                "max": nan_safe(s.data.max),
                "num": s.data.num,
                "sum": nan_safe(s.data.sum),
                "sum_squares": nan_safe(s.data.sum_squares),
                "buckets": s.data.buckets.iter()
                    .map(|b| json!([nan_safe(b[0]), nan_safe(b[1]), b[2]]))
                    .collect::<Vec<_>>(),
            })
        })
        .collect();
    Json(json!(steps)).into_response()
}

async fn api_images(State(store): State<Arc<Store>>, Query(q): Query<RunTagQuery>) -> Response {
    let runs = store.runs.read().unwrap();
    let Some(series) = runs.get(&q.run).and_then(|d| d.images.get(&q.tag)) else {
        return not_found();
    };
    let steps: Vec<JsonValue> = series
        .iter()
        .enumerate()
        .map(|(i, s)| {
            json!({
                "index": i,
                "wall_time": s.wall_time,
                "step": s.step,
                "count": s.data.len(),
                "width": s.data.first().map(|im| im.width).unwrap_or(0),
                "height": s.data.first().map(|im| im.height).unwrap_or(0),
            })
        })
        .collect();
    Json(json!(steps)).into_response()
}

#[derive(Deserialize)]
struct BlobQuery {
    run: String,
    tag: String,
    index: usize,
    #[serde(default)]
    sample: usize,
}

fn sniff_image_type(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"\x89PNG") {
        "image/png"
    } else if bytes.starts_with(b"\xff\xd8") {
        "image/jpeg"
    } else if bytes.starts_with(b"GIF8") {
        "image/gif"
    } else if bytes.starts_with(b"BM") {
        "image/bmp"
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        "image/webp"
    } else {
        "application/octet-stream"
    }
}

async fn api_image_data(State(store): State<Arc<Store>>, Query(q): Query<BlobQuery>) -> Response {
    let runs = store.runs.read().unwrap();
    let Some(series) = runs.get(&q.run).and_then(|d| d.images.get(&q.tag)) else {
        return not_found();
    };
    let Some(stamped) = series.iter().nth(q.index) else {
        return not_found();
    };
    let Some(img) = stamped.data.get(q.sample) else {
        return not_found();
    };
    (
        [
            (header::CONTENT_TYPE, sniff_image_type(&img.bytes)),
            (header::CACHE_CONTROL, "max-age=3600"),
        ],
        img.bytes.clone(),
    )
        .into_response()
}

async fn api_audio(State(store): State<Arc<Store>>, Query(q): Query<RunTagQuery>) -> Response {
    let runs = store.runs.read().unwrap();
    let Some(series) = runs.get(&q.run).and_then(|d| d.audio.get(&q.tag)) else {
        return not_found();
    };
    let steps: Vec<JsonValue> = series
        .iter()
        .enumerate()
        .map(|(i, s)| {
            json!({
                "index": i,
                "wall_time": s.wall_time,
                "step": s.step,
                "count": s.data.len(),
                "labels": s.data.iter().map(|a| a.label.clone()).collect::<Vec<_>>(),
                "sample_rate": s.data.first().map(|a| a.sample_rate).unwrap_or(0.0),
            })
        })
        .collect();
    Json(json!(steps)).into_response()
}

async fn api_audio_data(State(store): State<Arc<Store>>, Query(q): Query<BlobQuery>) -> Response {
    let runs = store.runs.read().unwrap();
    let Some(series) = runs.get(&q.run).and_then(|d| d.audio.get(&q.tag)) else {
        return not_found();
    };
    let Some(stamped) = series.iter().nth(q.index) else {
        return not_found();
    };
    let Some(clip) = stamped.data.get(q.sample) else {
        return not_found();
    };
    let ctype = if !clip.content_type.is_empty() {
        clip.content_type.clone()
    } else if clip.bytes.starts_with(b"RIFF") {
        "audio/wav".to_string()
    } else if clip.bytes.starts_with(b"ID3") || clip.bytes.starts_with(b"\xff\xfb") {
        "audio/mpeg".to_string()
    } else {
        "audio/wav".to_string()
    };
    (
        [
            (header::CONTENT_TYPE, ctype),
            (header::CACHE_CONTROL, "max-age=3600".to_string()),
        ],
        clip.bytes.clone(),
    )
        .into_response()
}

async fn api_text(State(store): State<Arc<Store>>, Query(q): Query<RunTagQuery>) -> Response {
    let runs = store.runs.read().unwrap();
    let Some(series) = runs.get(&q.run).and_then(|d| d.text.get(&q.tag)) else {
        return not_found();
    };
    let steps: Vec<JsonValue> = series
        .iter()
        .map(|s| json!({ "wall_time": s.wall_time, "step": s.step, "texts": s.data }))
        .collect();
    Json(json!(steps)).into_response()
}

async fn api_hparams(State(store): State<Arc<Store>>) -> Json<JsonValue> {
    let runs = store.runs.read().unwrap();
    let mut out = serde_json::Map::new();
    for (run, d) in runs.iter() {
        if let Some(hp) = &d.hparams {
            out.insert(run.clone(), json!(hp));
        }
    }
    Json(json!(out))
}
