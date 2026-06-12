//! Fast stress-data generator for very large logdirs (hundreds or thousands
//! of runs). Writes TF1-style scalar events directly — the Python generator
//! (scripts/gen_stress.py) uses the official writer but would take ~an hour
//! at this scale.
//!
//!   cargo run --release --example gen_stress -- /tmp/fb_sweep 1000 10 1000
//!                                                 outdir  runs tags steps

use fastboard::tfrecord::write_record;
use rayon::prelude::*;
use std::io::Write;
use std::path::Path;

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn put_len_delim(out: &mut Vec<u8>, field: u32, payload: &[u8]) {
    put_varint(out, ((field << 3) | 2) as u64);
    put_varint(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

/// Event { wall_time=1, step=2, summary=5 { value=1 { tag=1, simple_value=2 } } }
fn encode_event(step: i64, wall_time: f64, values: &[(&[u8], f32)]) -> Vec<u8> {
    let mut summary = Vec::with_capacity(values.len() * 24);
    for (tag, val) in values {
        let mut value = Vec::with_capacity(tag.len() + 8);
        put_len_delim(&mut value, 1, tag);
        value.push((2 << 3 | 5) as u8); // simple_value, fixed32
        value.extend_from_slice(&val.to_le_bytes());
        put_len_delim(&mut summary, 1, &value);
    }
    let mut event = Vec::with_capacity(summary.len() + 24);
    event.push((1 << 3 | 1) as u8);
    event.extend_from_slice(&wall_time.to_le_bytes());
    event.push(2 << 3);
    put_varint(&mut event, step as u64);
    put_len_delim(&mut event, 5, &summary);
    event
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let outdir = args.get(1).map(String::as_str).unwrap_or("/tmp/fb_sweep");
    let runs: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(1000);
    let tags: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(10);
    let steps: i64 = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(1000);

    let groups = ["loss", "metrics", "grad_norm", "lr"];
    let tag_names: Vec<Vec<u8>> = (0..tags)
        .map(|t| format!("{}/tag_{:02}", groups[t % groups.len()], t).into_bytes())
        .collect();

    let t0 = std::time::Instant::now();
    (0..runs).into_par_iter().for_each(|r| {
        let dir = Path::new(outdir).join(format!("run_{r:04}"));
        std::fs::create_dir_all(&dir).unwrap();
        let mut buf: Vec<u8> = Vec::with_capacity(steps as usize * tags * 40);
        // xorshift PRNG seeded per run — cheap, deterministic noise
        let mut rng: u64 = 0x9e3779b97f4a7c15u64.wrapping_mul(r as u64 + 1);
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let base: Vec<f64> = (0..tags).map(|_| 0.5 + next().abs() * 3.0).collect();
        for step in 0..steps {
            let values: Vec<(&[u8], f32)> = tag_names
                .iter()
                .enumerate()
                .map(|(t, name)| {
                    let decay = (-(step as f64) / (200.0 + 40.0 * t as f64)).exp();
                    let v = base[t] * decay
                        + 0.05 * next()
                        + 0.08 * ((step as f64) / (15.0 + t as f64)).sin();
                    (name.as_slice(), v as f32)
                })
                .collect();
            let event = encode_event(step, 1.7e9 + step as f64 * 2.0, &values);
            write_record(&mut buf, &event);
        }
        let path = dir.join("events.out.tfevents.1700000000.gen.0.0");
        std::fs::File::create(path).unwrap().write_all(&buf).unwrap();
    });

    println!(
        "wrote {runs} runs x {tags} tags x {steps} steps = {} scalar points to {outdir} in {:.1?}",
        runs * tags * steps as usize,
        t0.elapsed()
    );
}
