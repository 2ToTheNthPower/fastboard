//! Parsing of TensorFlow `Event` protos into typed summary items.
//!
//! Two generations of summary encoding exist in the wild and both must work:
//!
//! * TF1-style (also what PyTorch / tensorboardX write today):
//!   `Summary.Value.simple_value`, `.image`, `.histo`, `.audio`.
//! * TF2-style (`tf.summary.*`): everything is a `TensorProto` plus
//!   `SummaryMetadata.plugin_data.plugin_name` ("scalars", "images",
//!   "histograms", "text", "audio"). Crucially, TF2 writers emit the
//!   plugin metadata only on the FIRST event of each tag — callers must
//!   remember the tag→plugin mapping across events (see `PluginMemory`).

use crate::proto::{each_field, ProtoError, Wire};
use std::collections::HashMap;

#[derive(Debug, Clone, Default)]
pub struct TensorProto {
    pub dtype: i64,
    pub shape: Vec<i64>,
    pub content: Vec<u8>,
    pub floats: Vec<f64>,  // float_val / double_val / int*_val accumulated
    pub strings: Vec<Vec<u8>>,
}

// tensorflow DataType enum values we care about.
mod dt {
    pub const FLOAT: i64 = 1;
    pub const DOUBLE: i64 = 2;
    pub const INT32: i64 = 3;
    pub const UINT8: i64 = 4;
    pub const INT16: i64 = 5;
    pub const INT8: i64 = 6;
    pub const STRING: i64 = 7;
    pub const INT64: i64 = 9;
    pub const BOOL: i64 = 10;
    pub const BFLOAT16: i64 = 14;
    pub const HALF: i64 = 19;
    pub const UINT32: i64 = 22;
    pub const UINT64: i64 = 23;
}

fn half_to_f64(bits: u16) -> f64 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // subnormal: normalize
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits) as f64
}

impl TensorProto {
    pub fn num_elements(&self) -> usize {
        if self.shape.is_empty() {
            1
        } else {
            self.shape.iter().product::<i64>().max(0) as usize
        }
    }

    /// All elements as f64, decoding tensor_content per dtype or falling back
    /// to the repeated *_val fields.
    pub fn numbers(&self) -> Vec<f64> {
        if !self.content.is_empty() {
            let c = &self.content;
            return match self.dtype {
                dt::FLOAT => c
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
                    .collect(),
                dt::DOUBLE => c
                    .chunks_exact(8)
                    .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
                    .collect(),
                dt::INT32 => c
                    .chunks_exact(4)
                    .map(|b| i32::from_le_bytes(b.try_into().unwrap()) as f64)
                    .collect(),
                dt::INT64 => c
                    .chunks_exact(8)
                    .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as f64)
                    .collect(),
                dt::UINT8 => c.iter().map(|&b| b as f64).collect(),
                dt::INT8 => c.iter().map(|&b| b as i8 as f64).collect(),
                dt::INT16 => c
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes(b.try_into().unwrap()) as f64)
                    .collect(),
                dt::BOOL => c.iter().map(|&b| (b != 0) as u8 as f64).collect(),
                dt::HALF => c
                    .chunks_exact(2)
                    .map(|b| half_to_f64(u16::from_le_bytes(b.try_into().unwrap())))
                    .collect(),
                dt::BFLOAT16 => c
                    .chunks_exact(2)
                    .map(|b| {
                        let bits = (u16::from_le_bytes(b.try_into().unwrap()) as u32) << 16;
                        f32::from_bits(bits) as f64
                    })
                    .collect(),
                dt::UINT32 => c
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as f64)
                    .collect(),
                dt::UINT64 => c
                    .chunks_exact(8)
                    .map(|b| u64::from_le_bytes(b.try_into().unwrap()) as f64)
                    .collect(),
                _ => vec![],
            };
        }
        self.floats.clone()
    }

    pub fn first_number(&self) -> Option<f64> {
        self.numbers().first().copied()
    }

    pub fn is_numeric(&self) -> bool {
        self.dtype != dt::STRING && (!self.content.is_empty() || !self.floats.is_empty())
    }

    pub fn is_string(&self) -> bool {
        self.dtype == dt::STRING || !self.strings.is_empty()
    }
}

fn parse_tensor(buf: &[u8]) -> Result<TensorProto, ProtoError> {
    let mut t = TensorProto::default();
    each_field(buf, |n, w| match n {
        1 => t.dtype = w.as_i64(),
        2 => {
            // TensorShapeProto { repeated Dim dim = 2 { int64 size = 1 } }
            let _ = each_field(w.as_bytes(), |sn, sw| {
                if sn == 2 {
                    let mut size = 0i64;
                    let _ = each_field(sw.as_bytes(), |dn, dw| {
                        if dn == 1 {
                            size = dw.as_i64();
                        }
                    });
                    t.shape.push(size);
                }
            });
        }
        4 => t.content = w.as_bytes().to_vec(),
        5 => match w {
            // repeated float float_val = 5 (possibly packed)
            Wire::Bytes(b) => {
                for chunk in b.chunks_exact(4) {
                    t.floats
                        .push(f32::from_le_bytes(chunk.try_into().unwrap()) as f64);
                }
            }
            _ => t.floats.push(w.as_f32() as f64),
        },
        6 => w.extend_packed_f64(&mut t.floats),
        7 | 10 | 13 => match w {
            // int_val / int64_val / half_val: packed varints or single
            Wire::Bytes(b) => {
                let mut pos = 0usize;
                while pos < b.len() {
                    let mut v: u64 = 0;
                    let mut shift = 0;
                    while pos < b.len() {
                        let byte = b[pos];
                        pos += 1;
                        v |= ((byte & 0x7f) as u64) << shift;
                        shift += 7;
                        if byte & 0x80 == 0 {
                            break;
                        }
                    }
                    if n == 13 {
                        t.floats.push(half_to_f64(v as u16));
                    } else {
                        t.floats.push(v as i64 as f64);
                    }
                }
            }
            Wire::Varint(v) => {
                if n == 13 {
                    t.floats.push(half_to_f64(v as u16));
                } else {
                    t.floats.push(v as i64 as f64);
                }
            }
            _ => {}
        },
        8 => t.strings.push(w.as_bytes().to_vec()),
        _ => {}
    })?;
    Ok(t)
}

#[derive(Debug, Clone)]
pub struct HistogramData {
    /// (left_edge, right_edge, count) triplets — TB2's native form; TF1
    /// HistogramProtos are converted.
    pub buckets: Vec<[f64; 3]>,
    pub min: f64,
    pub max: f64,
    pub num: f64,
    pub sum: f64,
    pub sum_squares: f64,
}

#[derive(Debug, Clone)]
pub struct ImageData {
    pub width: i64,
    pub height: i64,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct AudioData {
    pub sample_rate: f32,
    pub bytes: Vec<u8>,
    pub content_type: String,
    pub label: String,
}

#[derive(Debug, Clone)]
pub enum Item {
    Scalar(f64),
    Histogram(HistogramData),
    Images(Vec<ImageData>),
    Audio(Vec<AudioData>),
    Text(Vec<String>),
    /// Raw hparams plugin content (HParamsPluginData proto bytes).
    HParams(Vec<u8>),
}

#[derive(Debug)]
pub struct ParsedValue {
    pub tag: String,
    pub item: Item,
}

#[derive(Debug, Default)]
pub struct ParsedEvent {
    pub wall_time: f64,
    pub step: i64,
    pub file_version: Option<String>,
    pub values: Vec<ParsedValue>,
}

/// Remembers tag→plugin across events within one run, because TF2 writers
/// only attach SummaryMetadata to the first event of each tag.
#[derive(Debug, Default)]
pub struct PluginMemory {
    by_tag: HashMap<String, String>,
}

fn parse_histo(buf: &[u8]) -> Result<HistogramData, ProtoError> {
    let (mut min, mut max, mut num, mut sum, mut sum_squares) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut limits: Vec<f64> = vec![];
    let mut counts: Vec<f64> = vec![];
    each_field(buf, |n, w| match n {
        1 => min = w.as_f64(),
        2 => max = w.as_f64(),
        3 => num = w.as_f64(),
        4 => sum = w.as_f64(),
        5 => sum_squares = w.as_f64(),
        6 => w.extend_packed_f64(&mut limits),
        7 => w.extend_packed_f64(&mut counts),
        _ => {}
    })?;
    // Convert (bucket_limit = right edges, counts) into finite (l, r, c)
    // triplets the way TensorBoard's backend does: left edge of bucket i is
    // bucket_limit[i-1]; the first left edge and the last (often DBL_MAX)
    // right edge are clamped to the observed min/max.
    let mut buckets = Vec::with_capacity(counts.len());
    for (i, &c) in counts.iter().enumerate() {
        let mut left = if i == 0 {
            min
        } else {
            limits.get(i - 1).copied().unwrap_or(min)
        };
        let mut right = limits.get(i).copied().unwrap_or(max);
        if !left.is_finite() || left < min {
            left = min;
        }
        if !right.is_finite() || right > max {
            right = max;
        }
        if c != 0.0 || (left.is_finite() && right.is_finite() && left <= right) {
            buckets.push([left, right, c]);
        }
    }
    Ok(HistogramData { buckets, min, max, num, sum, sum_squares })
}

fn parse_image(buf: &[u8]) -> Result<ImageData, ProtoError> {
    let mut img = ImageData { width: 0, height: 0, bytes: vec![] };
    each_field(buf, |n, w| match n {
        1 => img.height = w.as_i64(),
        2 => img.width = w.as_i64(),
        4 => img.bytes = w.as_bytes().to_vec(),
        _ => {}
    })?;
    Ok(img)
}

fn parse_audio(buf: &[u8]) -> Result<AudioData, ProtoError> {
    let mut a = AudioData {
        sample_rate: 0.0,
        bytes: vec![],
        content_type: String::new(),
        label: String::new(),
    };
    each_field(buf, |n, w| match n {
        1 => a.sample_rate = w.as_f32(),
        4 => a.bytes = w.as_bytes().to_vec(),
        5 => a.content_type = w.as_str_lossy(),
        _ => {}
    })?;
    Ok(a)
}

/// SummaryMetadata → (plugin_name, plugin_content)
fn parse_metadata(buf: &[u8]) -> (String, Vec<u8>) {
    let mut name = String::new();
    let mut content = vec![];
    let _ = each_field(buf, |n, w| {
        if n == 1 {
            let _ = each_field(w.as_bytes(), |pn, pw| match pn {
                1 => name = pw.as_str_lossy(),
                2 => content = pw.as_bytes().to_vec(),
                _ => {}
            });
        }
    });
    (name, content)
}

/// Classify a TF2-style tensor value by plugin name.
fn tensor_item(plugin: &str, tensor: TensorProto, plugin_content: Vec<u8>) -> Option<Item> {
    match plugin {
        "scalars" => tensor.first_number().map(Item::Scalar),
        "histograms" => {
            let nums = tensor.numbers();
            let mut buckets = Vec::with_capacity(nums.len() / 3);
            let (mut num, mut sum) = (0.0, 0.0);
            for t in nums.chunks_exact(3) {
                buckets.push([t[0], t[1], t[2]]);
                num += t[2];
                sum += t[2] * (t[0] + t[1]) / 2.0;
            }
            let min = buckets.first().map(|b| b[0]).unwrap_or(0.0);
            let max = buckets.last().map(|b| b[1]).unwrap_or(0.0);
            Some(Item::Histogram(HistogramData {
                buckets,
                min,
                max,
                num,
                sum,
                sum_squares: 0.0,
            }))
        }
        "images" => {
            // string tensor: [width, height, encoded_image, encoded_image, ...]
            let s = tensor.strings;
            if s.len() < 2 {
                return None;
            }
            let width: i64 = String::from_utf8_lossy(&s[0]).parse().unwrap_or(0);
            let height: i64 = String::from_utf8_lossy(&s[1]).parse().unwrap_or(0);
            Some(Item::Images(
                s.into_iter()
                    .skip(2)
                    .map(|bytes| ImageData { width, height, bytes })
                    .collect(),
            ))
        }
        "audio" => {
            // string tensor shape [k, 2]: (encoded audio, label)
            let s = tensor.strings;
            let mut out = vec![];
            let mut i = 0;
            while i < s.len() {
                let bytes = s[i].clone();
                let label = if i + 1 < s.len() {
                    String::from_utf8_lossy(&s[i + 1]).into_owned()
                } else {
                    String::new()
                };
                out.push(AudioData {
                    sample_rate: 0.0,
                    bytes,
                    content_type: String::new(),
                    label,
                });
                i += 2;
            }
            Some(Item::Audio(out))
        }
        "text" => Some(Item::Text(
            tensor
                .strings
                .into_iter()
                .map(|b| String::from_utf8_lossy(&b).into_owned())
                .collect(),
        )),
        "hparams" => Some(Item::HParams(plugin_content)),
        _ => {
            // No (or unknown) plugin: be generous for old TF1 tensor summaries.
            if tensor.is_string() {
                Some(Item::Text(
                    tensor
                        .strings
                        .into_iter()
                        .map(|b| String::from_utf8_lossy(&b).into_owned())
                        .collect(),
                ))
            } else if tensor.is_numeric() && tensor.num_elements() == 1 {
                tensor.first_number().map(Item::Scalar)
            } else {
                None
            }
        }
    }
}

/// Parse one Event proto. `plugins` carries tag→plugin memory across events.
pub fn parse_event(buf: &[u8], plugins: &mut PluginMemory) -> Result<ParsedEvent, ProtoError> {
    let mut ev = ParsedEvent::default();
    let mut summary_buf: Option<&[u8]> = None;
    let mut reader = crate::proto::Reader::new(buf);
    while let Some(field) = reader.next_field() {
        let (n, w) = field?;
        match n {
            1 => ev.wall_time = w.as_f64(),
            2 => ev.step = w.as_i64(),
            3 => ev.file_version = Some(w.as_str_lossy()),
            5 => summary_buf = Some(w.as_bytes()),
            _ => {} // graph_def, log_message, session_log, etc. — ignored
        }
    }

    let Some(sbuf) = summary_buf else {
        return Ok(ev);
    };

    // Summary { repeated Value value = 1 }
    let mut value_bufs: Vec<&[u8]> = vec![];
    each_field(sbuf, |n, w| {
        if n == 1 {
            value_bufs.push(w.as_bytes());
        }
    })?;

    for vbuf in value_bufs {
        let mut tag = String::new();
        let mut node_name = String::new();
        let mut plugin = String::new();
        let mut plugin_content: Vec<u8> = vec![];
        let mut item: Option<Item> = None;
        let mut tensor: Option<TensorProto> = None;

        each_field(vbuf, |n, w| match n {
            1 => tag = w.as_str_lossy(),
            7 => node_name = w.as_str_lossy(),
            9 => {
                let (p, c) = parse_metadata(w.as_bytes());
                plugin = p;
                plugin_content = c;
            }
            2 => item = Some(Item::Scalar(w.as_f32() as f64)),
            4 => {
                if let Ok(img) = parse_image(w.as_bytes()) {
                    item = Some(Item::Images(vec![img]));
                }
            }
            5 => {
                if let Ok(h) = parse_histo(w.as_bytes()) {
                    item = Some(Item::Histogram(h));
                }
            }
            6 => {
                if let Ok(a) = parse_audio(w.as_bytes()) {
                    item = Some(Item::Audio(vec![a]));
                }
            }
            8 => tensor = parse_tensor(w.as_bytes()).ok(),
            _ => {}
        })?;

        if tag.is_empty() {
            tag = node_name;
        }

        // Plugin memory: record on first sight, recall on later events.
        if !plugin.is_empty() {
            plugins.by_tag.insert(tag.clone(), plugin.clone());
        } else if let Some(p) = plugins.by_tag.get(&tag) {
            plugin = p.clone();
        }

        if item.is_none() {
            if plugin == "hparams" {
                // hparams summaries (e.g. torch add_hparams) carry their
                // payload in the metadata content, often with no tensor.
                if !plugin_content.is_empty() {
                    item = Some(Item::HParams(std::mem::take(&mut plugin_content)));
                }
            } else if let Some(t) = tensor {
                item = tensor_item(&plugin, t, std::mem::take(&mut plugin_content));
            }
        }

        if let Some(item) = item {
            ev.values.push(ParsedValue { tag, item });
        }
    }
    Ok(ev)
}

/// Parsed hparams from the hparams plugin's SessionStartInfo.
pub fn parse_hparams(content: &[u8]) -> Option<Vec<(String, serde_json::Value)>> {
    // HParamsPluginData { int32 version = 1; oneof { Experiment experiment = 2;
    //   SessionStartInfo session_start_info = 3; ... } }
    // SessionStartInfo { map<string, google.protobuf.Value> hparams = 1; ... }
    let mut out: Vec<(String, serde_json::Value)> = vec![];
    let mut found = false;
    each_field(content, |n, w| {
        if n == 3 {
            found = true;
            let _ = each_field(w.as_bytes(), |sn, sw| {
                if sn == 1 {
                    // map entry { string key = 1; Value value = 2 }
                    let mut key = String::new();
                    let mut val = serde_json::Value::Null;
                    let _ = each_field(sw.as_bytes(), |en, ew| match en {
                        1 => key = ew.as_str_lossy(),
                        2 => {
                            // google.protobuf.Value
                            let _ = each_field(ew.as_bytes(), |vn, vw| match vn {
                                2 => {
                                    let f = vw.as_f64();
                                    val = serde_json::Number::from_f64(f)
                                        .map(serde_json::Value::Number)
                                        .unwrap_or(serde_json::Value::Null);
                                }
                                3 => val = serde_json::Value::String(vw.as_str_lossy()),
                                4 => val = serde_json::Value::Bool(vw.as_u64() != 0),
                                _ => {}
                            });
                        }
                        _ => {}
                    });
                    if !key.is_empty() {
                        out.push((key, val));
                    }
                }
            });
        }
    })
    .ok()?;
    if found {
        Some(out)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Hand-encode a minimal TF1-style scalar event:
    // Event { wall_time=1.0(f1), step=7(f2), summary(f5) {
    //   value(f1) { tag(f1)="loss", simple_value(f2)=0.5f } } }
    fn encode_len_delim(field: u32, payload: &[u8], out: &mut Vec<u8>) {
        out.push(((field << 3) | 2) as u8);
        assert!(payload.len() < 128);
        out.push(payload.len() as u8);
        out.extend_from_slice(payload);
    }

    #[test]
    fn tf1_scalar_event() {
        let mut value = vec![];
        encode_len_delim(1, b"loss", &mut value);
        value.push((2 << 3 | 5) as u8); // simple_value, fixed32
        value.extend_from_slice(&0.5f32.to_le_bytes());

        let mut summary = vec![];
        encode_len_delim(1, &value, &mut summary);

        let mut event = vec![];
        event.push((1 << 3 | 1) as u8);
        event.extend_from_slice(&123.25f64.to_le_bytes());
        event.push((2 << 3) as u8);
        event.push(7);
        encode_len_delim(5, &summary, &mut event);

        let mut mem = PluginMemory::default();
        let ev = parse_event(&event, &mut mem).unwrap();
        assert_eq!(ev.step, 7);
        assert_eq!(ev.wall_time, 123.25);
        assert_eq!(ev.values.len(), 1);
        assert_eq!(ev.values[0].tag, "loss");
        match ev.values[0].item {
            Item::Scalar(v) => assert_eq!(v, 0.5),
            _ => panic!("expected scalar"),
        }
    }

    #[test]
    fn tf2_scalar_with_plugin_memory() {
        // First event: tensor + metadata(plugin "scalars"). Second: tensor only.
        fn tensor_f32(v: f32) -> Vec<u8> {
            let mut t = vec![];
            t.push(1 << 3); // dtype varint
            t.push(1); // DT_FLOAT
            t.push((5 << 3 | 5) as u8); // float_val fixed32 (unpacked)
            t.extend_from_slice(&v.to_le_bytes());
            t
        }
        fn value_with(tag: &str, tensor: &[u8], with_meta: bool) -> Vec<u8> {
            let mut value = vec![];
            encode_len_delim(1, tag.as_bytes(), &mut value);
            encode_len_delim(8, tensor, &mut value);
            if with_meta {
                let mut plugin_data = vec![];
                encode_len_delim(1, b"scalars", &mut plugin_data);
                let mut meta = vec![];
                encode_len_delim(1, &plugin_data, &mut meta);
                encode_len_delim(9, &meta, &mut value);
            }
            value
        }
        fn event_of(value: &[u8], step: u8) -> Vec<u8> {
            let mut summary = vec![];
            encode_len_delim(1, value, &mut summary);
            let mut event = vec![(2 << 3) as u8, step];
            encode_len_delim(5, &summary, &mut event);
            event
        }

        let mut mem = PluginMemory::default();
        let e1 = parse_event(&event_of(&value_with("acc", &tensor_f32(0.25), true), 1), &mut mem).unwrap();
        let e2 = parse_event(&event_of(&value_with("acc", &tensor_f32(0.75), false), 2), &mut mem).unwrap();
        for (ev, want) in [(&e1, 0.25), (&e2, 0.75)] {
            assert_eq!(ev.values.len(), 1);
            match ev.values[0].item {
                Item::Scalar(v) => assert_eq!(v, want),
                _ => panic!("expected scalar"),
            }
        }
    }

    #[test]
    fn histo_conversion_clamps_infinite_edges() {
        // HistogramProto with min=0, max=10, limits=[5, 1.7e308], counts=[3, 4]
        let mut h = vec![];
        h.push((1 << 3 | 1) as u8);
        h.extend_from_slice(&0.0f64.to_le_bytes());
        h.push((2 << 3 | 1) as u8);
        h.extend_from_slice(&10.0f64.to_le_bytes());
        // packed limits (field 6)
        let mut limits = vec![];
        limits.extend_from_slice(&5.0f64.to_le_bytes());
        limits.extend_from_slice(&f64::MAX.to_le_bytes());
        encode_len_delim(6, &limits, &mut h);
        let mut counts = vec![];
        counts.extend_from_slice(&3.0f64.to_le_bytes());
        counts.extend_from_slice(&4.0f64.to_le_bytes());
        encode_len_delim(7, &counts, &mut h);

        let parsed = parse_histo(&h).unwrap();
        assert_eq!(parsed.buckets.len(), 2);
        assert_eq!(parsed.buckets[0], [0.0, 5.0, 3.0]);
        assert_eq!(parsed.buckets[1], [5.0, 10.0, 4.0]); // DBL_MAX clamped to max
    }

    #[test]
    fn half_conversion() {
        assert_eq!(half_to_f64(0x3c00), 1.0);
        assert_eq!(half_to_f64(0xc000), -2.0);
        assert_eq!(half_to_f64(0x0000), 0.0);
        assert!((half_to_f64(0x3555) - 0.333251953125).abs() < 1e-12);
    }
}
