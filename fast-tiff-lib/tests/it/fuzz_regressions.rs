//! Inputs that once made a public reader panic, kept as a permanent guard.
//!
//! The library's contract for malformed data is `Ok` or `Err` — **never** a
//! panic, and never a wrapped length that drives an out-of-bounds read. The
//! fuzz targets in `fuzz/` enforce that on nightly + libFuzzer; this replays
//! the specific inputs that have broken it, on stable, on every platform, in
//! the ordinary `cargo test` run.
//!
//! Drop any new crash artifact into `tests/fuzz-regressions/` and it is picked
//! up automatically — no code change needed.
//!
//! **Reproducing a fuzz crash locally:** build with overflow checks, the way
//! `cargo fuzz` does. A plain `cargo test --release` silently *wraps* on
//! overflow and will happily report success on an input that crashes CI:
//!
//! ```text
//! RUSTFLAGS="-C debug-assertions -C overflow-checks" cargo test -p fast-tiff-lib
//! ```

use crate::common::reads;
use fast_tiff_lib::units::{CmykRgb16, CmykRgb8, Display, File, Stored, Units};
use fast_tiff_lib::{ByteOrder, Crop, DecodeScratch, Frame, TiffStack};
use std::panic::{catch_unwind, AssertUnwindSafe};

/// The `tiff_decode` fuzz target's call sequence, verbatim from here down to
/// the tests. Keep the two in step: a read added there should be added here.
fn exercise(data: &[u8]) {
    let Ok(stack) = TiffStack::from_bytes(data.to_vec()) else {
        return;
    };
    frame_reads(&stack);
}

/// A plane larger than this is read once, not again into junk: the second
/// buffer would only measure the allocator.
const MAX_SAMPLES: usize = 4 << 20;

/// `n` samples of junk, what a recycled buffer holds.
fn junk<U: Units>(_: U, n: usize) -> Vec<U::Sample> {
    let mut v = vec![U::Sample::default(); n];
    // SAFETY: a unit's sample type is `bytemuck::Pod`, for which every bit
    // pattern is a value, and `v` holds `n` of them.
    unsafe { std::ptr::write_bytes(v.as_mut_ptr(), 0xA5, n) };
    v
}

/// The bytes of `v`, so that a NaN equals itself.
fn bytes_of<U: Units>(_: U, v: &[U::Sample]) -> &[u8] {
    // SAFETY: `Pod` samples have no padding; every byte of `v` is initialized.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// Every plane of `f` in `units` through [`Frame::read`], into a fresh `Vec`
/// and into junk; then planes `0..` and `1..` through [`Frame::read_into`],
/// into zeroed slices and into junk. The answers must agree.
fn all<U: Units>(f: &Frame<'_>, units: U, s: &mut DecodeScratch) {
    for plane in [0usize, 1, 3, 7] {
        let mut fresh = Vec::new();
        let first = f
            .read(units, plane, &mut fresh, s)
            .map(|(px, _)| bytes_of(units, &px).to_vec());
        let n = first
            .as_ref()
            .map_or(5, |b| b.len() / std::mem::size_of::<U::Sample>());
        if n > MAX_SAMPLES {
            continue;
        }
        for len in [3, n] {
            let mut dirty = junk(units, len);
            let again = f
                .read(units, plane, &mut dirty, s)
                .map(|(px, _)| bytes_of(units, &px).to_vec());
            assert_eq!(
                first.is_ok(),
                again.is_ok(),
                "plane {plane}: read once, refused once"
            );
            if let (Ok(a), Ok(b)) = (&first, &again) {
                assert!(a == b, "plane {plane} reads differently into junk");
            }
        }
    }
    let Ok(n) = f.plane_len(units) else { return };
    let planes = f.planes(units).min(4);
    if n.saturating_mul(planes) > MAX_SAMPLES {
        let mut bufs = vec![vec![U::Sample::default(); n]; planes];
        let mut slices: Vec<&mut [U::Sample]> = bufs.iter_mut().map(|v| &mut v[..]).collect();
        let _ = f.read_into(units, 0, &mut slices, s);
        return;
    }
    for first in [0usize, 1].into_iter().filter(|&p| p < planes) {
        let mut zeroed = vec![vec![U::Sample::default(); n]; planes - first];
        let mut dirty: Vec<Vec<U::Sample>> = (first..planes).map(|_| junk(units, n)).collect();
        let read = |bufs: &mut [Vec<U::Sample>], s: &mut DecodeScratch| {
            let mut slices: Vec<&mut [U::Sample]> = bufs.iter_mut().map(|v| &mut v[..]).collect();
            f.read_into(units, first, &mut slices, s).is_ok()
        };
        let a = read(&mut zeroed, s);
        let b = read(&mut dirty, s);
        assert_eq!(a, b, "planes {first}..: read once, refused once");
        if a {
            for (x, y) in zeroed.iter().zip(&dirty) {
                assert!(
                    bytes_of(units, x) == bytes_of(units, y),
                    "planes {first}.. read differently into junk"
                );
            }
        }
    }
}

/// Every read of one frame, in every unit, through `s`.
fn every_unit(f: &Frame<'_>, s: &mut DecodeScratch) {
    all(f, Display { range: None }, s);
    all(
        f,
        Display {
            range: Some((-3.0, 70000.0)),
        },
        s,
    );
    all(f, File, s);
    all(f, Stored(ByteOrder::Little), s);
    all(f, Stored(ByteOrder::Big), s);
    // CMYK conversions. Read whatever the frame is: the point is that a
    // frame the mutator has turned into a *near*-CMYK one (photometric 5 with
    // an odd sample count, a truncated plate, a bogus InkSet) comes back as an
    // error rather than a panic. They are cheap on a frame that is not CMYK,
    // which is refused before any decoding happens.
    all(f, CmykRgb8, s);
    all(f, CmykRgb16, s);
    let _ = f.value_range(s);
    if let Ok(n) = f.stored_frame_len() {
        if n <= MAX_SAMPLES {
            let mut out = vec![0xA5u8; n];
            let _ = f.stored_frame_into(ByteOrder::Big, &mut out, s);
        }
    }
    // Borrowed or decoded, the whole frame is the bytes the copying read
    // writes.
    let mut out = vec![0x5Au8; 3];
    if let Ok(px) = f.stored_frame(ByteOrder::Little, &mut out, s) {
        let px = px.to_vec();
        let mut again = vec![0xC3u8; px.len()];
        f.stored_frame_into(ByteOrder::Little, &mut again, s)
            .expect("a frame stored_frame read is one stored_frame_into reads");
        assert_eq!(px, again, "stored_frame against stored_frame_into");
    }
    f.touch();
}

/// Every read of frame 0 and of its crops, and the whole-stack preloads.
fn frame_reads(stack: &TiffStack) {
    let Ok(frame) = stack.frame(0) else { return };
    let mut scratch = DecodeScratch::new();
    every_unit(&frame, &mut scratch);

    // Crops build a frame the indexer never produced — a spliced strip or tile
    // table over a shrunken frame — and hand it to every read above, so they
    // get the same treatment as the frame they came from. Some ranges are
    // backwards on purpose — built rather than written as literals, which the
    // lints reject as a mistake: it is the input a caller produces from an
    // inverted drag, and it must not panic. Starting *at* `u32::MAX` is a
    // different case than one below it: the rows are clamped to the frame's
    // height, so a file claiming `u32::MAX` rows makes the start saturate there
    // too, and the `start + 1` that guarantees a non-empty band overflows.
    let max = u32::MAX;
    let backwards = std::ops::Range {
        start: 7u32,
        end: 2,
    };
    let bad_cols = std::ops::Range {
        start: 9u32,
        end: 2,
    };
    let at_the_top = std::ops::Range { start: max, end: 0 };
    let top_to_top = std::ops::Range {
        start: max,
        end: max,
    };
    let mut crops = Vec::new();
    for rows in [
        0u32..1,
        0..max,
        3..9,
        max - 1..max,
        backwards.clone(),
        at_the_top.clone(),
        top_to_top.clone(),
    ] {
        crops.push(Crop::Rows(rows));
    }
    // Two-axis crops, which on a tiled frame splice a *grid* rather than a run
    // — a different way to build a strip table the open path never saw.
    for (cols, rows) in [
        (0u32..1, 0u32..1),
        (0..max, 0..max),
        (2..9, 3..7),
        (bad_cols, backwards.clone()),
        (0..max, at_the_top),
        (0..1, top_to_top),
    ] {
        crops.push(Crop::Region { cols, rows });
    }
    // Sampled crops: the same spliced table, but keeping only every `step`th
    // strip. The pieces kept are chosen from the file's own `RowsPerStrip`, so
    // a hostile one decides both how many there are and how tall the last is —
    // and `decoded_row_of` has to stay inside the frame built whatever they
    // say.
    for rows in [0u32..1, 0..max, 3..9, max - 1..max, backwards] {
        for step in [0u32, 1, 2, 7, max] {
            crops.push(Crop::Sampled {
                rows: rows.clone(),
                step,
            });
        }
    }
    for crop in crops {
        let Ok((band, coverage)) = frame.crop(crop) else {
            continue;
        };
        every_unit(&band, &mut scratch);
        // Every row it claims to hold must land inside the frame it built.
        for probe in [
            0u32,
            1,
            coverage.first_row,
            coverage.first_row.wrapping_add(1),
            max,
        ] {
            if let Some(row) = coverage.decoded_row_of(probe) {
                assert!(
                    row < band.info().height,
                    "decoded_row_of({probe}) = {row} of {}",
                    band.info().height
                );
            }
        }
        // A crop of a crop: nothing forbids it, and the second works from a
        // table this crate wrote rather than one a file did.
        if let Ok((inner, _)) = band.crop(Crop::Rows(0..2)) {
            all(&inner, Stored(ByteOrder::Little), &mut scratch);
        }
    }

    // The whole stack at once, when it is small enough to be quick.
    if stack.frame_count() <= 4 {
        let _ = stack.preload(Display { range: None });
        let _ = stack.preload(File);
        let _ = stack.preload(Stored(ByteOrder::Little));
    }
}

#[test]
fn known_crashes_no_longer_panic() {
    replay("tests/fuzz-regressions");
}

/// The fuzz target's own starting points, through the same reads: where a
/// machine without cargo-fuzz runs what the target checks.
#[test]
fn the_fuzz_seeds_read_as_the_target_reads_them() {
    replay("fuzz/seeds");
}

/// Every `.tif` in `dir`, through [`exercise`].
fn replay(sub: &str) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(sub);
    let mut checked = 0;
    for entry in std::fs::read_dir(&dir).expect(sub) {
        let path = entry.expect("dir entry").path();
        if path.extension().is_none_or(|e| e != "tif") {
            continue;
        }
        let data = std::fs::read(&path).expect("read artifact");
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let started = std::time::Instant::now();
        let r = catch_unwind(AssertUnwindSafe(|| exercise(&data)));
        let took = started.elapsed();
        assert!(
            r.is_ok(),
            "{name} panicked — the Ok-or-Err contract is broken again"
        );
        // Some of these are *slow* units rather than crashes: a kilobyte of
        // input that once kept a reader busy for minutes, which for a library
        // taking untrusted bytes is a denial of service whether or not it ever
        // returns. A generous ceiling, so the bound catches a regression to
        // minutes without turning a slow CI machine into a false failure.
        assert!(
            took < std::time::Duration::from_secs(20),
            "{name} took {took:?} — a small input must not be able to occupy a reader indefinitely"
        );
        checked += 1;
    }
    assert!(checked > 0, "no inputs found in {}", dir.display());
    println!("{checked} input(s) from {sub} replayed cleanly");
}

/// Tile dimensions are their own tags, independent of the image size, so a
/// 40x36 image is free to declare 65535x65535 tiles. One scratch buffer for a
/// tile that size is twelve gigabytes — and `vec![0; n]` *aborts* when the
/// allocator refuses, which an embedder cannot catch. So the geometry has to be
/// refused before anything is allocated for it.
#[test]
fn absurd_tile_dimensions_are_refused_before_allocating() {
    use fast_tiff_lib::{ByteOrder, Compression, FrameInfo, SampleFormat};
    let frame = FrameInfo {
        width: 40,
        height: 36,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: SampleFormat::UnsignedInt,
        compression: Compression::Lzw,
        predictor: 1,
        photometric: 2,
        planar_config: 1,
        tile_size: Some((65_535, 65_535)),
        ink_set: 1,
        strip_offsets: vec![8].into(),
        strip_byte_counts: vec![16].into(),
        rows_per_strip: 65_535,
    };
    let data = vec![0u8; 256];
    let err = reads::all(
        &Frame::new(&data, &frame, ByteOrder::Little),
        Stored(ByteOrder::Little),
    )
    .expect_err("a twelve-gigabyte tile must not be attempted");
    assert!(
        err.to_string().contains("tiles over a"),
        "should name the tile geometry as the problem, got: {err}"
    );
}

/// The geometry that produced the first artifact, asserted directly so the
/// intent survives even if the file is ever lost.
#[test]
fn frame_geometry_overflow_is_an_error_not_a_panic() {
    use fast_tiff_lib::{FrameInfo, SampleFormat};
    // 2147483648 x 2147483648 x 4 samples = usize::MAX + 1 exactly, on 64-bit.
    let frame = FrameInfo {
        width: 2_147_483_648,
        height: 2_147_483_648,
        bits_per_sample: 16,
        samples_per_pixel: 4,
        sample_format: SampleFormat::UnsignedInt,
        compression: fast_tiff_lib::Compression::None,
        predictor: 1,
        photometric: 1,
        planar_config: 1,
        tile_size: None,
        ink_set: 1,
        strip_offsets: vec![8].into(),
        strip_byte_counts: vec![16].into(),
        rows_per_strip: 1,
    };
    assert!(
        frame.pixel_count().is_ok(),
        "w*h alone still fits on 64-bit"
    );
    let err = frame.sample_count().expect_err("w*h*spp must overflow");
    assert!(
        err.to_string().contains("overflows address space"),
        "got: {err}"
    );
    assert!(frame.decoded_len().is_err(), "and so must the byte length");

    // The reader has to surface that as an error, not trap on the multiply.
    let data = vec![0u8; 64];
    let r = catch_unwind(AssertUnwindSafe(|| {
        reads::plane(
            &Frame::new(&data, &frame, fast_tiff_lib::ByteOrder::Little),
            Display::default(),
            0,
        )
        .is_err()
    }));
    assert_eq!(
        r.ok(),
        Some(true),
        "read_frame_u16 must return Err, not panic"
    );
}
