//! Inputs that once made a public reader panic, kept as a permanent guard.
//!
//! The library's contract for malformed data is `Ok` or `Err` — **never** a
//! panic, and never a wrapped length that drives an out-of-bounds read. The
//! fuzz targets in `fuzz/` enforce that on nightly + libFuzzer; this replays
//! the specific inputs that have broken it, on stable, on every platform, in
//! the ordinary `cargo test` run.
//!
//! Drop any new crash artifact into `tests/fuzz-regressions/` and it is picked
//! up automatically. The digest oracles that also sweep that directory (the C
//! readers', the viewer's decode and batch reads', the PSF's) then fail on a
//! file they hold no digest for: add the one `FASTTIFF_PRINT_DIGESTS=1`
//! prints, which pins today's answer rather than checking it against the
//! decoders they replaced. An input the target was slow on, rather than the
//! library, goes in `tests/fuzz-slow-units/` instead, which only this replays.
//!
//! **Reproducing a fuzz crash locally:** build with overflow checks, the way
//! `cargo fuzz` does. A plain `cargo test --release` silently *wraps* on
//! overflow and will happily report success on an input that crashes CI:
//!
//! ```text
//! RUSTFLAGS="-C debug-assertions -C overflow-checks" cargo test -p fast-tiff-lib
//! ```

use crate::common::reads;
use fast_tiff_lib::units::{CmykRgb16, CmykRgb8, Display, File, FileF64, Native, Stored, Units};
use fast_tiff_lib::{ByteOrder, Crop, DecodeScratch, Frame, FrameInfo, SampleType, TiffStack};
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

/// How much the reads of frame 0 may decode between them, counted as what each
/// read that decodes would ([`decodes`]); and how much those of each crop of it
/// may. A kilobyte of Deflate can declare a frame of tens of megabytes —
/// its tiles may all point at one compressed run — and the four thousand reads
/// below, of the frame and of its forty crops, once took nine minutes on one
/// such input under the sanitizer, though the library reads it in milliseconds
/// a frame: time spent on the frame's size, finding nothing.
///
/// So every kind of read has its share ([`Budget::share`]), and a read that
/// would take its kind past it is not made. A frame is read in full while every
/// kind's reads of it fit its share, up to about 745 KB at one sample per pixel
/// and 370 KB at three; a larger one in fewer reads of each kind, but at least
/// once in every kind up to the whole budget; and a frame larger than the
/// budget is decoded by no read of it.
const FRAME_BUDGET: u64 = 32 << 20;
const CROP_BUDGET: u64 = 4 << 20;

/// The kinds of read [`every_unit`] makes of a frame that is not CMYK, which
/// share a budget between them: the seven units (`Native` in the frame's own
/// type, [`native`]), `value_range` and `stored_frame`. The two CMYK
/// conversions make eleven of a CMYK frame.
const KINDS: u64 = 9;

/// What one kind of read of a frame may still decode, in bytes; and what it
/// has: the bytes charged, and the reads that could decode.
struct Budget {
    left: u64,
    spent: u64,
    reads: u64,
}

impl Budget {
    /// `bytes` to spend.
    fn of(bytes: u64) -> Budget {
        Budget {
            left: bytes,
            spent: 0,
            reads: 0,
        }
    }

    /// One kind's share of `total` for the reads of `f`, among `kinds`: an
    /// even split, but never less than one read of `f` while one read fits
    /// `total`. One pot spent in order went to the units read first: a
    /// one-strip frame of a megabyte had no `Stored` read, `value_range` or
    /// `stored_frame`, which come last, and a frame of half the budget was
    /// read in `Display` alone.
    fn share(f: &Frame<'_>, total: u64, kinds: u64) -> Budget {
        let one = decodes(f);
        let even = total / kinds;
        Budget::of(if one <= total { even.max(one) } else { even })
    }

    /// Whether `reads` more reads of `f` fit what is left, and if they do,
    /// that much less left.
    fn take(&mut self, f: &Frame<'_>, reads: u64) -> bool {
        let cost = decodes(f).saturating_mul(reads);
        match self.left.checked_sub(cost) {
            Some(left) => {
                self.left = left;
                self.spent += cost;
                self.reads += reads;
                true
            }
            None => false,
        }
    }

    /// [`take`](Self::take) for `reads` reads of `plane` in `units`, which
    /// cost nothing when they decode nothing: a plane past the last is refused
    /// before anything is decoded, and one the source holds as it is comes
    /// back borrowed.
    fn take_plane<U: Units>(&mut self, f: &Frame<'_>, units: U, plane: usize, reads: u64) -> bool {
        plane >= f.planes(units) || f.borrows(units, plane) || self.take(f, reads)
    }
}

/// What one read of `f` decodes: its stored size, or a tiled frame's whole
/// tiles when they are more. A tile is decoded whole, and a file may declare
/// tiles far larger than its frame: forty pixels across in tiles 65520 wide
/// decode three megabytes a tile row for four kilobytes of frame. Nothing when
/// the size is an error, as every read of the frame then fails on that first.
fn decodes(f: &Frame<'_>) -> u64 {
    let Ok(stored) = f.stored_frame_len() else {
        return 0;
    };
    let info = f.info();
    let tiles = info.tile_grid().map_or(0, |(across, down, w, h)| {
        let spp = u64::from(info.samples_per_pixel.max(1));
        let (planes, per_pixel) = if info.is_planar() { (spp, 1) } else { (1, spp) };
        let sample = u64::from(info.bits_per_sample).div_ceil(8);
        let grid = [across, down, w, h].map(u64::from);
        grid.into_iter()
            .chain([planes, per_pixel, sample])
            .fold(1, u64::saturating_mul)
    });
    (stored as u64).max(tiles)
}

/// What the reads of one input came to, which the replay's tests hold the
/// budget to. The target itself has no use for it.
#[allow(dead_code)]
#[derive(Debug, Default)]
struct Tally {
    /// Bytes charged to the budgets: what the reads decoded, by their count.
    decoded: u64,
    /// How many reads of frame 0 could decode, by kind.
    frame: Vec<(&'static str, u64)>,
    /// How many crops were read: those that were not a frame read already.
    crops: usize,
}

impl Tally {
    fn add(&mut self, kinds: &[(&'static str, Budget)]) {
        self.decoded += kinds.iter().map(|(_, b)| b.spent).sum::<u64>();
    }
}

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
/// into zeroed slices and into junk. The answers must agree. As many of them
/// as `b` has room for.
fn all<U: Units>(f: &Frame<'_>, units: U, s: &mut DecodeScratch, b: &mut Budget) {
    for plane in [0usize, 1, 3, 7] {
        if !b.take_plane(f, units, plane, 1) {
            return;
        }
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
            if !b.take_plane(f, units, plane, 1) {
                return;
            }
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
        if b.take(f, 1) {
            let mut bufs = vec![vec![U::Sample::default(); n]; planes];
            let mut slices: Vec<&mut [U::Sample]> = bufs.iter_mut().map(|v| &mut v[..]).collect();
            let _ = f.read_into(units, 0, &mut slices, s);
        }
        return;
    }
    for first in [0usize, 1].into_iter().filter(|&p| p < planes) {
        // Both reads or neither: they are made to be compared.
        if !b.take(f, 2) {
            return;
        }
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

/// [`all`] of `f` in `units` within `b`, under `name`.
fn kind<U: Units>(
    name: &'static str,
    f: &Frame<'_>,
    units: U,
    s: &mut DecodeScratch,
    mut b: Budget,
) -> (&'static str, Budget) {
    all(f, units, s, &mut b);
    (name, b)
}

/// [`kind`] in [`Native`] of the frame's own sample type, the one `Native`
/// read that is not refused. A half float has no Rust type, and a frame of no
/// sample type (an 8-bit float, an odd depth) none at all: they are read as
/// `u8`, which must refuse them before decoding anything.
fn native(f: &Frame<'_>, s: &mut DecodeScratch, b: Budget) -> (&'static str, Budget) {
    let name = "Native";
    match f.info().sample_type() {
        Ok(SampleType::U8 | SampleType::F16) | Err(_) => kind(name, f, Native::<u8>::new(), s, b),
        Ok(SampleType::I8) => kind(name, f, Native::<i8>::new(), s, b),
        Ok(SampleType::U16) => kind(name, f, Native::<u16>::new(), s, b),
        Ok(SampleType::I16) => kind(name, f, Native::<i16>::new(), s, b),
        Ok(SampleType::U32) => kind(name, f, Native::<u32>::new(), s, b),
        Ok(SampleType::I32) => kind(name, f, Native::<i32>::new(), s, b),
        Ok(SampleType::F32) => kind(name, f, Native::<f32>::new(), s, b),
        Ok(SampleType::U64) => kind(name, f, Native::<u64>::new(), s, b),
        Ok(SampleType::I64) => kind(name, f, Native::<i64>::new(), s, b),
        Ok(SampleType::F64) => kind(name, f, Native::<f64>::new(), s, b),
    }
}

/// Every read of one frame, in every unit, through `s`, each kind of read
/// within its share of `total`; and what each kind spent.
fn every_unit(f: &Frame<'_>, s: &mut DecodeScratch, total: u64) -> Vec<(&'static str, Budget)> {
    let cmyk = f.info().is_cmyk();
    let share = || Budget::share(f, total, if cmyk { KINDS + 2 } else { KINDS });
    let range = Display {
        range: Some((-3.0, 70000.0)),
    };
    let mut kinds = vec![
        kind("Display", f, Display { range: None }, s, share()),
        kind("Display(range)", f, range, s, share()),
        kind("File", f, File, s, share()),
        kind("FileF64", f, FileF64, s, share()),
        native(f, s, share()),
        kind("Stored(LE)", f, Stored(ByteOrder::Little), s, share()),
        kind("Stored(BE)", f, Stored(ByteOrder::Big), s, share()),
    ];
    // CMYK conversions. Read whatever the frame is: the point is that a
    // frame the mutator has turned into a *near*-CMYK one (photometric 5 with
    // an odd sample count, a truncated plate, a bogus InkSet) comes back as an
    // error rather than a panic. A frame that is not CMYK is refused them
    // before any decoding happens, so they cost it nothing and take no share.
    if cmyk {
        kinds.push(kind("CmykRgb8", f, CmykRgb8, s, share()));
        kinds.push(kind("CmykRgb16", f, CmykRgb16, s, share()));
    } else {
        all(f, CmykRgb8, s, &mut Budget::of(u64::MAX));
        all(f, CmykRgb16, s, &mut Budget::of(u64::MAX));
    }
    let mut b = share();
    if b.take(f, 1) {
        let _ = f.value_range(s);
    }
    kinds.push(("value_range", b));
    // Borrowed or decoded, the whole frame is the bytes the copying read
    // writes.
    let mut b = share();
    if b.take(f, 1) {
        let mut out = vec![0x5Au8; 3];
        if let Ok(px) = f.stored_frame(ByteOrder::Little, &mut out, s) {
            let px = px.to_vec();
            if b.take(f, 1) {
                let mut again = vec![0xC3u8; px.len()];
                f.stored_frame_into(ByteOrder::Little, &mut again, s)
                    .expect("a frame stored_frame read is one stored_frame_into reads");
                assert_eq!(px, again, "stored_frame against stored_frame_into");
            }
        }
    }
    if let Ok(n) = f.stored_frame_len() {
        if n <= MAX_SAMPLES && b.take(f, 1) {
            let mut out = vec![0xA5u8; n];
            let _ = f.stored_frame_into(ByteOrder::Big, &mut out, s);
        }
    }
    kinds.push(("stored_frame", b));
    f.touch();
    kinds
}

/// Whether two frames of one source are the same frame. A crop is its frame
/// with another size and piece table, and nothing else changed.
fn same_pieces(a: &FrameInfo, b: &FrameInfo) -> bool {
    (a.width, a.height, a.rows_per_strip, a.tile_size)
        == (b.width, b.height, b.rows_per_strip, b.tile_size)
        && a.strip_offsets == b.strip_offsets
        && a.strip_byte_counts == b.strip_byte_counts
}

/// Every read of frame 0 and of its crops, and the whole-stack preloads; and
/// what they came to.
fn frame_reads(stack: &TiffStack) -> Tally {
    let mut tally = Tally::default();
    let Ok(frame) = stack.frame(0) else {
        return tally;
    };
    let mut scratch = DecodeScratch::new();
    let kinds = every_unit(&frame, &mut scratch, FRAME_BUDGET);
    tally.add(&kinds);
    tally.frame = kinds.iter().map(|(name, b)| (*name, b.reads)).collect();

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
    // A crop that keeps every piece of its frame — any crop of a one-strip
    // frame, say — is that frame again, and its reads the reads made already:
    // each frame is read once.
    let mut read = vec![frame.info().clone()];
    for crop in crops {
        let Ok((band, coverage)) = frame.crop(crop) else {
            continue;
        };
        if !read.iter().any(|r| same_pieces(r, band.info())) {
            read.push(band.info().clone());
            tally.add(&every_unit(&band, &mut scratch, CROP_BUDGET));
            tally.crops += 1;
        }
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
            if !read.iter().any(|r| same_pieces(r, inner.info())) {
                let b = Budget::share(&inner, CROP_BUDGET, KINDS);
                let little = Stored(ByteOrder::Little);
                tally.add(&[kind("Stored(LE)", &inner, little, &mut scratch, b)]);
            }
        }
    }

    // The whole stack at once, three times, when it is small enough to be
    // quick.
    let mut b = Budget::of(FRAME_BUDGET);
    if stack.frame_count() <= 4
        && (0..stack.frame_count()).all(|i| stack.frame(i).is_ok_and(|f| b.take(&f, 3)))
    {
        let _ = stack.preload(Display { range: None });
        let _ = stack.preload(File);
        let _ = stack.preload(Stored(ByteOrder::Little));
        tally.add(&[("preload", b)]);
    }
    tally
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

/// Inputs the target was slow on rather than the library: frames that decode
/// more than a kind's share of the budget a read, each read taking
/// milliseconds, of which the target made thousands until it read a frame only
/// within its budget ([`FRAME_BUDGET`]). One declares 23 MB of frame, its tiles
/// sharing one Deflate run; the other 4 KB, in tiles 65520 wide that decode
/// 9 MB a read, which the budget saw as 4 KB until it counted the tiles. They
/// are not in `tests/fuzz-regressions`, whose every file the decode oracles
/// sweep, many thousands of reads a frame, and hold to digests taken from code
/// that has since gone.
#[test]
fn the_targets_budget_holds_a_huge_frame_to_a_few_reads() {
    replay("tests/fuzz-slow-units");

    // And by count, which neither the build nor the machine moves: the
    // replay's ceiling is time, and a release build fits the four thousand
    // reads the target once made of the first inside it.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fuzz-slow-units");
    for entry in std::fs::read_dir(dir).expect("tests/fuzz-slow-units") {
        let path = entry.expect("dir entry").path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let stack = TiffStack::from_bytes(std::fs::read(&path).expect("slow unit")).unwrap();
        let tally = frame_reads(&stack);
        for &(kind, reads) in &tally.frame {
            assert!(reads <= 1, "{name}, {kind}: {reads} reads of frame 0");
        }
        // Each kind reads the frame once, and its crops, whose tiles are the
        // frame's, about once more: 14.7 frames with seven kinds, 18 with
        // nine.
        let one = decodes(&stack.frame(0).unwrap());
        assert!(
            tally.decoded <= (2 * KINDS + 2) * one,
            "{name}: {} bytes decoded, {} reads of frame 0",
            tally.decoded,
            tally.decoded / one
        );
    }
}

/// `width` x `height` 8-bit samples of LZW, `rows` to a strip: the frame size
/// the tests below need, from a few hundred bytes of file.
fn lzw(width: u32, height: u32, rows: u32) -> TiffStack {
    use fast_tiff_lib::{Compression, SampleType, TiffWriter, WriterOptions};
    let opts = WriterOptions::new(width, height, SampleType::U8)
        .compression(Compression::Lzw)
        .rows_per_strip(rows);
    let mut file = std::io::Cursor::new(Vec::new());
    let mut w = TiffWriter::new(&mut file, opts).unwrap();
    let n = width as usize * height as usize;
    w.write_frame_u8(&(0..n).map(|i| (i % 7) as u8).collect::<Vec<_>>())
        .unwrap();
    w.finish().unwrap();
    TiffStack::from_bytes(file.into_inner()).unwrap()
}

/// A one-sample frame of 704 KB is read in full: every read of it, in every
/// kind. Its planes past the first are refused before anything is decoded,
/// and cost it nothing; charged the whole frame each, as they were, they took
/// nine of a unit's fourteen charges, and spent in one pot in order the budget
/// went to `Display`, `Display(range)` and `File`, leaving the `Stored` reads,
/// `value_range` and `stored_frame` none.
#[test]
fn the_targets_budget_charges_only_reads_that_decode() {
    let tally = frame_reads(&lzw(1024, 704, 704));
    assert_eq!(
        tally.frame,
        [
            ("Display", 5),
            ("Display(range)", 5),
            ("File", 5),
            ("FileF64", 5),
            ("Native", 5),
            ("Stored(LE)", 5),
            ("Stored(BE)", 5),
            ("value_range", 1),
            ("stored_frame", 3),
        ]
    );
}

/// A frame of five megabytes, more than a kind's share of the budget, is read
/// once in every kind; one pot spent in order read it in `Display` alone.
#[test]
fn a_frame_too_large_for_a_kinds_share_is_read_once_in_every_kind() {
    let stack = lzw(2560, 2048, 2048);
    assert!(stack.frame(0).unwrap().stored_frame_len().unwrap() as u64 > FRAME_BUDGET / KINDS);
    let tally = frame_reads(&stack);
    assert_eq!(
        tally.frame,
        [
            ("Display", 1),
            ("Display(range)", 1),
            ("File", 1),
            ("FileF64", 1),
            ("Native", 1),
            ("Stored(LE)", 1),
            ("Stored(BE)", 1),
            ("value_range", 1),
            ("stored_frame", 1),
        ]
    );
}

/// Every crop of a one-strip frame keeps its one strip, and so is the frame
/// again, which is read once rather than forty times over. A frame of several
/// strips has crops that are not, and they are read.
#[test]
fn a_crop_that_is_its_frame_is_not_read_again() {
    assert_eq!(frame_reads(&lzw(64, 64, 64)).crops, 0);
    let strips = frame_reads(&lzw(64, 64, 8));
    assert!(
        strips.crops >= 4,
        "{} crops of an 8-strip frame read",
        strips.crops
    );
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
        "a display read must return Err, not panic"
    );
}
