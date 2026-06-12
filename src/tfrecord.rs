//! TFRecord framing — the container format of tfevents files.
//!
//! Each record is:
//!   u64 LE  length
//!   u32 LE  masked crc32c of the length bytes
//!   [u8]    data (length bytes)
//!   u32 LE  masked crc32c of data
//!
//! Event files are append-only and may end mid-record while a writer is
//! still running, so the iterator distinguishes "clean end / partial tail"
//! (stop, resume later from the same offset) from actual corruption.

const HEADER_LEN: usize = 12; // 8 length + 4 crc
const FOOTER_LEN: usize = 4;

fn masked_crc32c(data: &[u8]) -> u32 {
    let crc = crc32c::crc32c(data);
    (crc.rotate_right(15)).wrapping_add(0xa282_ead8)
}

#[derive(Debug, PartialEq)]
pub enum RecordError {
    /// Buffer ends before a complete record; safe to retry once more bytes
    /// are appended. Contains the offset of the partial record's start.
    Incomplete,
    /// Checksum mismatch — file is corrupt at this offset.
    BadCrc,
}

/// Reads consecutive records from `buf` starting at `offset`.
/// Returns (record_payload, next_offset) or an error.
pub fn read_record(buf: &[u8], offset: usize) -> Result<Option<(&[u8], usize)>, RecordError> {
    if offset >= buf.len() {
        return Ok(None);
    }
    if offset + HEADER_LEN > buf.len() {
        return Err(RecordError::Incomplete);
    }
    let len_bytes = &buf[offset..offset + 8];
    let len = u64::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
    let len_crc = u32::from_le_bytes(buf[offset + 8..offset + 12].try_into().unwrap());
    if masked_crc32c(len_bytes) != len_crc {
        return Err(RecordError::BadCrc);
    }
    let data_start = offset + HEADER_LEN;
    let data_end = data_start + len;
    if data_end + FOOTER_LEN > buf.len() {
        return Err(RecordError::Incomplete);
    }
    let data = &buf[data_start..data_end];
    let data_crc = u32::from_le_bytes(buf[data_end..data_end + FOOTER_LEN].try_into().unwrap());
    if masked_crc32c(data) != data_crc {
        return Err(RecordError::BadCrc);
    }
    Ok(Some((data, data_end + FOOTER_LEN)))
}

/// Serialize a record (used by tests and the stress-data generator).
pub fn write_record(out: &mut Vec<u8>, data: &[u8]) {
    let len_bytes = (data.len() as u64).to_le_bytes();
    out.extend_from_slice(&len_bytes);
    out.extend_from_slice(&masked_crc32c(&len_bytes).to_le_bytes());
    out.extend_from_slice(data);
    out.extend_from_slice(&masked_crc32c(data).to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let mut buf = vec![];
        write_record(&mut buf, b"hello");
        write_record(&mut buf, b"world!");
        let (r1, off1) = read_record(&buf, 0).unwrap().unwrap();
        assert_eq!(r1, b"hello");
        let (r2, off2) = read_record(&buf, off1).unwrap().unwrap();
        assert_eq!(r2, b"world!");
        assert_eq!(read_record(&buf, off2).unwrap(), None);
    }

    #[test]
    fn partial_tail_is_incomplete() {
        let mut buf = vec![];
        write_record(&mut buf, b"hello");
        let full = buf.len();
        write_record(&mut buf, b"world!");
        // Truncate mid-second-record at various points.
        for cut in full + 1..buf.len() {
            assert_eq!(
                read_record(&buf[..cut], full).unwrap_err(),
                RecordError::Incomplete,
                "cut at {cut}"
            );
        }
    }

    #[test]
    fn corruption_detected() {
        let mut buf = vec![];
        write_record(&mut buf, b"hello");
        buf[14] ^= 0xff; // flip a data byte
        assert_eq!(read_record(&buf, 0).unwrap_err(), RecordError::BadCrc);
    }

    #[test]
    fn known_masked_crc() {
        // Independently verified: crc32c("") = 0, masked = 0xa282ead8.
        assert_eq!(masked_crc32c(b""), 0xa282_ead8);
    }
}
