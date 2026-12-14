//! Shared helpers for the integration suites.
//!
//! Not a test binary: Cargo only builds top-level `tests/*.rs` as test targets,
//! so a subdirectory module is the way to share code between them.

#![allow(dead_code)]

use fast_tiff_lib::TiffStack;
use std::path::Path;

/// Whole planes and frames read into buffers of their own, as the unit tests
/// read them: one file for both (see its header).
#[path = "../../src/test_reads.rs"]
pub mod reads;

/// Open a TIFF from a path, whichever way this build can.
///
/// The suites that use this write a temp file (or read a fixture) and then open
/// it. They were gated behind `#![cfg(feature = "mmap")]` purely because
/// [`TiffStack::open`] is — which conflated "no memory mapping" with "no
/// filesystem". The `--no-default-features` build still has `std::fs`; it just
/// has no `Mmap`. The gate therefore cost that configuration — the shape the
/// browser ships — every one of those tests, and it did so silently, because a
/// test binary containing zero tests still prints `ok`.
///
/// Reading the bytes and going in through `TiffStack::from_bytes` exercises the
/// same index and the same decoders. Where `mmap` is available the mapped path
/// is still the one taken, so nothing is given up.
///
/// Takes `impl AsRef<Path>` so it is a drop-in for the `TiffStack::open` calls
/// it replaced, which accepted both `&Path` and `PathBuf`. The error is
/// flattened to a `String` through `{:#}`, so the cause chain survives and
/// the read error of the no-`mmap` path fits the same type.
pub fn open_tiff(path: impl AsRef<Path>) -> Result<TiffStack, String> {
    let path = path.as_ref();
    #[cfg(feature = "mmap")]
    {
        TiffStack::open(path).map_err(|e| format!("{e:#}"))
    }
    #[cfg(not(feature = "mmap"))]
    {
        let bytes = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
        TiffStack::from_bytes(bytes).map_err(|e| format!("{e:#}"))
    }
}

/// What an IEEE half float is, worked out from its fields in `f64` rather than
/// by moving bits, so the reader's bit-level conversion has something
/// independent to agree with. NaN is the one value given as bits: its payload
/// (the ten fraction bits) is kept, at the top of `f32`'s fraction.
pub fn half_reference(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((h >> 10) & 0x1f);
    let fraction = f64::from(h & 0x3ff);
    match exponent {
        0 => (sign * fraction * 2f64.powi(-24)) as f32,
        31 if fraction == 0.0 => (sign * f64::INFINITY) as f32,
        31 => f32::from_bits(
            (u32::from(h & 0x8000) << 16) | 0x7f80_0000 | (u32::from(h & 0x3ff) << 13),
        ),
        e => (sign * (1.0 + fraction / 1024.0) * 2f64.powi(e - 15)) as f32,
    }
}
