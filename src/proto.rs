//! Minimal protobuf wire-format reader.
//!
//! We hand-decode the handful of TensorFlow protos that appear in event files
//! instead of depending on protoc/prost. Unknown fields are skipped, which is
//! exactly the forward-compatibility behavior real protobuf gives us.

use std::fmt;

#[derive(Debug)]
pub struct ProtoError(pub &'static str);

impl fmt::Display for ProtoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "protobuf decode error: {}", self.0)
    }
}

impl std::error::Error for ProtoError {}

pub type Result<T> = std::result::Result<T, ProtoError>;

/// A decoded field value. Length-delimited fields borrow from the input.
#[derive(Debug, Clone, Copy)]
pub enum Wire<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

impl<'a> Wire<'a> {
    pub fn as_u64(&self) -> u64 {
        match *self {
            Wire::Varint(v) => v,
            Wire::Fixed64(v) => v,
            Wire::Fixed32(v) => v as u64,
            Wire::Bytes(_) => 0,
        }
    }

    pub fn as_i64(&self) -> i64 {
        self.as_u64() as i64
    }

    pub fn as_f64(&self) -> f64 {
        match *self {
            Wire::Fixed64(v) => f64::from_bits(v),
            Wire::Fixed32(v) => f32::from_bits(v) as f64,
            Wire::Varint(v) => v as f64,
            Wire::Bytes(_) => 0.0,
        }
    }

    pub fn as_f32(&self) -> f32 {
        match *self {
            Wire::Fixed32(v) => f32::from_bits(v),
            Wire::Fixed64(v) => f64::from_bits(v) as f32,
            Wire::Varint(v) => v as f32,
            Wire::Bytes(_) => 0.0,
        }
    }

    pub fn as_bytes(&self) -> &'a [u8] {
        match *self {
            Wire::Bytes(b) => b,
            _ => &[],
        }
    }

    pub fn as_str_lossy(&self) -> String {
        String::from_utf8_lossy(self.as_bytes()).into_owned()
    }

    /// Decode a `repeated double` field that may be packed (one Bytes chunk)
    /// or unpacked (a single Fixed64 per call). Appends to `out`.
    pub fn extend_packed_f64(&self, out: &mut Vec<f64>) {
        match *self {
            Wire::Bytes(b) => {
                for chunk in b.chunks_exact(8) {
                    out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
                }
            }
            Wire::Fixed64(v) => out.push(f64::from_bits(v)),
            _ => {}
        }
    }
}

pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    fn varint(&mut self) -> Result<u64> {
        let mut result: u64 = 0;
        let mut shift = 0u32;
        loop {
            let byte = *self
                .buf
                .get(self.pos)
                .ok_or(ProtoError("truncated varint"))?;
            self.pos += 1;
            if shift >= 64 {
                return Err(ProtoError("varint too long"));
            }
            result |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(ProtoError("truncated field"));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    /// Returns the next (field_number, value) pair, or None at end of buffer.
    pub fn next_field(&mut self) -> Option<Result<(u32, Wire<'a>)>> {
        if self.pos >= self.buf.len() {
            return None;
        }
        Some(self.next_field_inner())
    }

    fn next_field_inner(&mut self) -> Result<(u32, Wire<'a>)> {
        let key = self.varint()?;
        let field = (key >> 3) as u32;
        let wire = match key & 7 {
            0 => Wire::Varint(self.varint()?),
            1 => {
                let b = self.take(8)?;
                Wire::Fixed64(u64::from_le_bytes(b.try_into().unwrap()))
            }
            2 => {
                let len = self.varint()? as usize;
                Wire::Bytes(self.take(len)?)
            }
            5 => {
                let b = self.take(4)?;
                Wire::Fixed32(u32::from_le_bytes(b.try_into().unwrap()))
            }
            // Groups (3/4) are obsolete and never used by TensorFlow protos.
            _ => return Err(ProtoError("unsupported wire type")),
        };
        Ok((field, wire))
    }
}

/// Iterate all fields of a message, calling `f` for each. Decode errors abort
/// (a corrupt message shouldn't be half-trusted).
pub fn each_field<'a>(
    buf: &'a [u8],
    mut f: impl FnMut(u32, Wire<'a>),
) -> Result<()> {
    let mut r = Reader::new(buf);
    while let Some(field) = r.next_field() {
        let (num, wire) = field?;
        f(num, wire);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varint_and_fields() {
        // field 1 varint 150, field 2 string "hi", field 3 fixed64 1.5f64, field 4 fixed32 2.5f32
        let mut buf = vec![0x08, 0x96, 0x01]; // 1: 150
        buf.extend_from_slice(&[0x12, 0x02, b'h', b'i']); // 2: "hi"
        buf.push(0x19); // field 3, wire 1
        buf.extend_from_slice(&1.5f64.to_le_bytes());
        buf.push(0x25); // field 4, wire 5
        buf.extend_from_slice(&2.5f32.to_le_bytes());

        let mut seen = vec![];
        each_field(&buf, |n, w| seen.push((n, w.as_u64(), w.as_f64(), w.as_bytes().to_vec()))).unwrap();
        assert_eq!(seen.len(), 4);
        assert_eq!(seen[0].0, 1);
        assert_eq!(seen[0].1, 150);
        assert_eq!(seen[1].3, b"hi".to_vec());
        assert_eq!(seen[2].2, 1.5);
        let mut r = Reader::new(&buf);
        r.next_field();
        r.next_field();
        r.next_field();
        if let Some(Ok((4, w))) = r.next_field() {
            assert_eq!(w.as_f32(), 2.5);
        } else {
            panic!("expected field 4");
        }
    }

    #[test]
    fn truncated_input_errors() {
        let buf = vec![0x12, 0x05, b'h']; // claims 5 bytes, has 1
        assert!(each_field(&buf, |_, _| {}).is_err());
    }

    #[test]
    fn packed_doubles() {
        let mut payload = vec![];
        payload.extend_from_slice(&1.0f64.to_le_bytes());
        payload.extend_from_slice(&2.0f64.to_le_bytes());
        let mut buf = vec![0x32, 16]; // field 6, length-delimited, 16 bytes
        buf.extend_from_slice(&payload);
        let mut out = vec![];
        each_field(&buf, |n, w| {
            if n == 6 {
                w.extend_packed_f64(&mut out);
            }
        })
        .unwrap();
        assert_eq!(out, vec![1.0, 2.0]);
    }
}
