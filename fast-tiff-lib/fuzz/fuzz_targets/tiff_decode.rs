//! Fuzz the *decoding* half: everything `tiff_open` does, plus actually pulling
//! pixels through every read the library has.
//!
//! This is the target that exercises the size arithmetic — `width * height *
//! samples_per_pixel * bytes_per_sample` from file-declared values — and the
//! per-codec strip paths (LZW / Deflate / PackBits), the predictor undo, and
//! the chunky/planar plane gathers. Same contract as `tiff_open`: `Ok` or
//! `Err`, never a panic or abort.
//!
//! Every read goes through ONE [`DecodeScratch`], kept dirty across all of
//! them, and every destination is read into twice: fresh, and holding junk —
//! of the wrong length for a `Vec`, of the right length for a slice. The two
//! must agree whenever either reads, so a decode that read a buffer before
//! writing it, or trusted what a warm scratch held, shows up here as a crash.
//!
//! Run with:  cargo +nightly fuzz run tiff_decode -- -rss_limit_mb=2048
#![no_main]

use fast_tiff_lib::units::{CmykRgb16, CmykRgb8, Display, File, Stored, Units};
use fast_tiff_lib::{ByteOrder, Crop, DecodeScratch, Frame, TiffStack};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(stack) = TiffStack::from_bytes(data.to_vec()) else {
        return;
    };
    frame_reads(&stack);
});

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
