//! Decoding a horizontal band of a frame instead of the whole thing.
//!
//! This exists so a frame far too large to hold in memory can still be looked
//! at: the viewer shows a window of it, and decoding the rest is the dominant
//! cost of moving that window. `Frame::crop` with `Crop::Rows` turns a frame
//! into a smaller frame covering only the strips it names, which every read
//! then handles as if it were an ordinary file; `Crop::Sampled` keeps only
//! every `step`-th of those strips.
//!
//! Two properties carry the whole idea, and both are checked against a *full*
//! decode of the same file rather than against restated arithmetic:
//!
//! 1. a band holds exactly the pixels those rows hold — same values, same
//!    order, whatever the codec, predictor or interleaving;
//! 2. the band is snapped outward to strip boundaries, and says so, because a
//!    strip is the smallest thing that can be decompressed.
//!
//! A band that quietly returned the wrong rows would be the worst kind of bug
//! here: the picture would look perfectly plausible and be of somewhere else.

use crate::common::reads;
use fast_tiff_lib::units::{CmykRgb8, Stored};
use fast_tiff_lib::{
    Compression, Coverage, Crop, Frame, SampleType, TiffStack, TiffWriter, WriterOptions,
};
use std::io::Cursor;

const W: u32 = 37; // deliberately not a multiple of anything
const H: u32 = 51;

/// A single-frame stack whose pixel values are a known function of position, so
/// a band can be checked against where it claims to come from.
fn build(
    rows_per_strip: u32,
    compression: Compression,
    predictor: bool,
    planar: bool,
    spp: u16,
) -> Vec<u8> {
    let opts = WriterOptions::new(W, H, SampleType::U8)
        .samples_per_pixel(spp)
        .planar(planar)
        .compression(compression)
        .predictor(predictor)
        .rows_per_strip(rows_per_strip);
    let mut w = TiffWriter::new(Cursor::new(Vec::new()), opts).unwrap();
    let n = (W * H) as usize * spp as usize;
    // Vary with the flat index so any misplacement shows up as a mismatch.
    let px: Vec<u8> = (0..n).map(|i| (i * 7 + 13) as u8).collect();
    w.write_frame_u8(&px).unwrap();
    w.finish().unwrap().into_inner()
}

/// Rows a crop covers.
fn len(cov: &Coverage) -> u32 {
    cov.rows.end - cov.rows.start
}

/// `frame` cropped to the strips covering `rows`, and what it covers.
fn band<'a>(frame: &Frame<'a>, rows: std::ops::Range<u32>) -> (Frame<'a>, Coverage) {
    frame.crop(Crop::Rows(rows)).unwrap()
}

/// Every `step`-th strip of `frame` from the one covering `rows.start`.
fn sampled<'a>(frame: &Frame<'a>, rows: std::ops::Range<u32>, step: u32) -> (Frame<'a>, Coverage) {
    frame.crop(Crop::Sampled { rows, step }).unwrap()
}

/// Decode a whole frame, and the same rows as a band, and compare.
fn check(bytes: Vec<u8>, want_rows: std::ops::Range<u32>, label: &str) {
    let stack = TiffStack::from_bytes(bytes).unwrap();
    let frame = stack.frame(0).unwrap();
    let order = stack.byte_order;
    let full = reads::all(&frame, Stored(order)).unwrap();

    let (cropped, cov) = band(&frame, want_rows.clone());
    let cut = reads::all(&cropped, Stored(order)).unwrap();

    // Snapped outward, never inward: the band must contain what was asked for.
    assert!(
        cov.rows.start <= want_rows.start && cov.rows.end >= want_rows.end.min(H),
        "{label}: band {:?} does not cover the requested {want_rows:?}",
        cov.rows
    );
    assert_eq!(
        cropped.info().height,
        len(&cov),
        "{label}: height must match the row range"
    );
    assert_eq!(cut.len(), full.len(), "{label}: plane count");

    let w = W as usize;
    for (p, (cut_plane, full_plane)) in cut.iter().zip(&full).enumerate() {
        assert_eq!(
            cut_plane.len(),
            w * len(&cov) as usize,
            "{label}: plane {p} is not the band size"
        );
        let from = cov.rows.start as usize * w;
        assert_eq!(
            cut_plane,
            &full_plane[from..from + cut_plane.len()],
            "{label}: plane {p} does not match rows {:?} of the whole frame",
            cov.rows
        );
    }
}

#[test]
fn a_band_matches_the_same_rows_of_the_whole_frame() {
    check(
        build(1, Compression::None, false, false, 1),
        10..20,
        "uncompressed, 1 row per strip",
    );
}

#[test]
fn exact_rows_split_only_a_single_uncompressed_run() {
    let stack = TiffStack::from_bytes(build(H, Compression::None, false, false, 3)).unwrap();
    let frame = stack.frame(0).unwrap();
    let whole = reads::all(&frame, Stored(stack.byte_order)).unwrap();
    let cut = frame.uncompressed_rows(9..H).unwrap();
    let inner = cut.uncompressed_rows(2..7).unwrap();
    let planes = reads::all(&inner, Stored(stack.byte_order)).unwrap();
    for (part, full) in planes.iter().zip(whole) {
        assert_eq!(part, &full[(11 * W) as usize..(16 * W) as usize]);
    }
    assert!(frame.uncompressed_rows(1..1).is_none());
    assert!(frame.uncompressed_rows(H - 1..H + 1).is_none());
    // The public strip-aligned crop still covers the whole strip.
    assert_eq!(band(&frame, 11..16).1.rows, 0..H);
    for bytes in [
        build(H, Compression::Deflate, false, false, 3),
        build(4, Compression::None, false, false, 3),
        build(H, Compression::Deflate, false, true, 3),
        build(4, Compression::None, false, true, 3),
    ] {
        let stack = TiffStack::from_bytes(bytes).unwrap();
        assert!(stack.frame(0).unwrap().uncompressed_rows(11..16).is_none());
    }
}

/// A planar frame stored uncompressed a plane to a run — one strip a plane,
/// as this crate's writer and tifffile store a (C, H, W) array, or every
/// plane back to back in one strip — splits too: its band holds those rows
/// of every plane, and is itself planar, a strip a plane.
#[test]
fn exact_rows_split_a_planar_frame_stored_a_plane_to_a_run() {
    let bytes = build(H, Compression::None, false, true, 3);
    let stack = TiffStack::from_bytes(bytes.clone()).unwrap();
    let order = stack.byte_order;
    let frame = stack.frame(0).unwrap();
    // The same frame as one strip holding the three planes, which the writer
    // lays back to back.
    let one_strip = {
        let mut info = frame.info().clone();
        let (offsets, plane) = (info.strip_offsets.to_vec(), u64::from(W * H));
        assert!(
            offsets.windows(2).all(|w| w[1] == w[0] + plane),
            "{offsets:?}"
        );
        info.strip_offsets = fast_tiff_lib::Strips::One(offsets[0]);
        info.strip_byte_counts = fast_tiff_lib::Strips::One(3 * plane);
        info
    };
    let one = Frame::new(&bytes, &one_strip, order);
    for (label, frame) in [("a strip a plane", &frame), ("one strip", &one)] {
        let whole = reads::all(frame, Stored(order)).unwrap();
        let cut = frame.uncompressed_rows(9..H).unwrap();
        let inner = cut.uncompressed_rows(2..7).unwrap();
        assert!(inner.info().is_planar(), "{label}");
        assert_eq!(inner.info().strip_offsets.len(), 3, "{label}");
        let planes = reads::all(&inner, Stored(order)).unwrap();
        assert_eq!(planes.len(), 3, "{label}");
        for (part, full) in planes.iter().zip(whole) {
            assert_eq!(part, &full[(11 * W) as usize..(16 * W) as usize], "{label}");
        }
    }
    // A strip a plane that falls a byte short of its plane is not one.
    let mut short = frame.info().clone();
    let mut counts = short.strip_byte_counts.to_vec();
    counts[1] -= 1;
    short.strip_byte_counts = counts.into();
    assert!(Frame::new(&bytes, &short, order)
        .uncompressed_rows(11..16)
        .is_none());
}

/// Every codec, because the band is cut from the *strip table* and each codec
/// decompresses strips its own way. A band that worked uncompressed and not
/// under LZW would be a very confusing bug to meet in the wild.
#[test]
fn bands_work_under_every_codec() {
    for (name, c) in [
        ("none", Compression::None),
        ("lzw", Compression::Lzw),
        ("deflate", Compression::Deflate),
        ("packbits", Compression::PackBits),
    ] {
        check(build(4, c, false, false, 1), 12..30, name);
    }
}

/// Predictors difference each pixel from its neighbour *within a row*, never
/// across rows, which is exactly why a strip can be decoded on its own. If that
/// were not so, a band would come out with its contrast progressively wrong.
#[test]
fn bands_work_under_the_horizontal_predictor() {
    check(
        build(4, Compression::Lzw, true, false, 1),
        12..30,
        "lzw + predictor, gray",
    );
    check(
        build(4, Compression::Deflate, true, false, 3),
        12..30,
        "deflate + predictor, rgb",
    );
}

/// Planar frames keep one run of strips per sample plane, so a band has to take
/// the matching slice out of *each* run. Taking a single contiguous slice would
/// read plane 0 twice and never reach plane 2 — pixels that decode cleanly and
/// are the wrong colour.
#[test]
fn bands_take_the_matching_strips_from_every_plane() {
    check(
        build(4, Compression::None, false, true, 3),
        12..30,
        "planar rgb",
    );
    check(
        build(3, Compression::Lzw, true, true, 3),
        9..27,
        "planar rgb, lzw + predictor",
    );
}

#[test]
fn bands_work_for_chunky_multi_sample_frames() {
    check(
        build(5, Compression::Lzw, false, false, 3),
        7..29,
        "chunky rgb",
    );
}

/// A request that does not land on strip boundaries is widened to them, and the
/// returned range says so. A caller indexing against what it *asked for* rather
/// than what it *got* would be off by up to a strip.
#[test]
fn a_request_is_snapped_outward_to_strip_boundaries() {
    let stack = TiffStack::from_bytes(build(8, Compression::None, false, false, 1)).unwrap();
    let (cropped, cov) = band(&stack.frame(0).unwrap(), 10..20);
    assert_eq!(
        cov.rows,
        8..24,
        "rows 10..20 live in the strips covering 8..24"
    );
    assert_eq!(cropped.info().height, 16);
}

/// The last strip of a frame is usually short. A band ending there must stop at
/// the frame, not at the strip boundary past it.
#[test]
fn a_band_at_the_end_stops_at_the_last_row() {
    let stack = TiffStack::from_bytes(build(8, Compression::None, false, false, 1)).unwrap();
    let (cropped, cov) = band(&stack.frame(0).unwrap(), H - 3..H);
    assert_eq!(cov.rows.end, H, "the band cannot run past the frame");
    assert_eq!(cropped.info().height, len(&cov));
    check(
        build(8, Compression::None, false, false, 1),
        H - 3..H,
        "final short strip",
    );
}

/// Asking past the end, or for nothing at all, still has to produce something
/// decodable — a frontend mid-gesture can ask for either.
#[test]
fn degenerate_requests_still_yield_a_decodable_band() {
    let stack = TiffStack::from_bytes(build(4, Compression::None, false, false, 1)).unwrap();
    let frame = stack.frame(0).unwrap();
    // The last one is backwards on purpose — built rather than written as a
    // literal, which the lints reject as a mistake. Here it is the input a
    // frontend produces when a drag inverts, and it must not be a panic.
    let backwards = std::ops::Range { start: 20, end: 5 };
    for rows in [0..0, H..H, H + 100..H + 200, backwards] {
        let (cropped, cov) = frame
            .crop(Crop::Rows(rows.clone()))
            .unwrap_or_else(|e| panic!("{rows:?}: {e:#}"));
        assert!(len(&cov) > 0, "{rows:?} produced an empty band");
        assert_eq!(cropped.info().height, len(&cov));
        let cut = reads::all(&cropped, Stored(stack.byte_order))
            .unwrap_or_else(|e| panic!("{rows:?} did not decode: {e:#}"));
        assert_eq!(cut[0].len(), W as usize * len(&cov) as usize);
    }
}

/// The whole frame as a band is the whole frame.
#[test]
fn asking_for_everything_returns_everything() {
    let stack = TiffStack::from_bytes(build(4, Compression::Lzw, false, false, 1)).unwrap();
    let frame = stack.frame(0).unwrap();
    let (cropped, cov) = band(&frame, 0..H);
    assert_eq!(cov.rows, 0..H);
    assert_eq!(
        cropped.info().strip_offsets.len(),
        frame.info().strip_offsets.len()
    );
}

/// A strip table too short to describe the frame is refused. The table comes
/// from the file and the geometry comes from other tags in the same file, so an
/// untrusted one can disagree; slicing a table that does not add up would read
/// whatever bytes happened to follow.
#[test]
fn a_strip_table_that_does_not_describe_the_frame_is_refused() {
    let stack = TiffStack::from_bytes(build(4, Compression::None, false, false, 1)).unwrap();
    let mut frame = stack.frames[0].clone();
    let full = frame.strip_offsets.len();
    assert!(full > 2, "need a few strips for this to mean anything");

    frame.strip_offsets.truncate(full - 1);
    let crop = |info| Frame::new(&stack.data, info, stack.byte_order).crop(Crop::Rows(0..H));
    let err = crop(&frame).unwrap_err().to_string();
    assert!(err.contains("strip table"), "unhelpful error: {err}");

    let mut frame = stack.frames[0].clone();
    frame.strip_byte_counts.truncate(full - 1);
    assert!(
        crop(&frame).is_err(),
        "a short byte-count table is just as wrong"
    );
}

/// Bands compose with the rest of the crate: a band of a CMYK frame converts
/// like any other, because it *is* an ordinary frame.
#[test]
fn a_band_of_a_cmyk_frame_still_converts() {
    let opts = WriterOptions::new(W, H, SampleType::U8)
        .samples_per_pixel(4)
        .cmyk(true)
        .rows_per_strip(4);
    let mut w = TiffWriter::new(Cursor::new(Vec::new()), opts).unwrap();
    let px: Vec<u8> = (0..(W * H) as usize * 4)
        .map(|i| (i * 7 + 13) as u8)
        .collect();
    w.write_frame_u8(&px).unwrap();
    let stack = TiffStack::from_bytes(w.finish().unwrap().into_inner()).unwrap();

    let frame = stack.frame(0).unwrap();
    assert!(frame.info().is_cmyk());
    let (cropped, cov) = band(&frame, 8..20);
    assert!(
        cropped.info().is_cmyk(),
        "a band keeps the frame's photometric identity"
    );

    let full = reads::all(&frame, CmykRgb8).unwrap();
    let cut = reads::all(&cropped, CmykRgb8).unwrap();
    let from = cov.rows.start as usize * W as usize;
    for (c, (cut_plane, full_plane)) in cut.iter().zip(&full).enumerate() {
        assert_eq!(
            cut_plane,
            &full_plane[from..from + cut_plane.len()],
            "component {c}"
        );
    }
}

// ---------------------------------------------------------------------------
// Stepping over pieces that will not be sampled
// ---------------------------------------------------------------------------

/// Sampling a frame coarsely means most strips hold nothing that will be drawn.
/// Stepping over them must return exactly the rows of the strips it *did* take —
/// getting that mapping wrong shows a different part of the image, convincingly.
#[test]
fn a_stepped_band_holds_the_rows_of_the_strips_it_took() {
    let bytes = build(2, Compression::Lzw, false, false, 1);
    let stack = TiffStack::from_bytes(bytes).unwrap();
    let frame = stack.frame(0).unwrap();
    let full = reads::all(&frame, Stored(stack.byte_order)).unwrap();

    let step = 4; // every 4th strip of 2 rows: source rows 0,1, 8,9, 16,17, ...
    let (cropped, cov) = sampled(&frame, 0..H, step);
    let cut = reads::all(&cropped, Stored(stack.byte_order)).unwrap();
    assert_eq!(cov.rows_per_piece, 2);
    assert_eq!(cov.step, step);

    let w = W as usize;
    for piece in 0..cov.pieces as usize {
        for r in 0..cov.rows_per_piece as usize {
            let src_row = cov.first_row as usize + piece * step as usize * 2 + r;
            if src_row >= H as usize {
                break;
            }
            let got = &cut[0][(piece * 2 + r) * w..(piece * 2 + r) * w + w];
            let want = &full[0][src_row * w..src_row * w + w];
            assert_eq!(
                got, want,
                "piece {piece} row {r} should be source row {src_row}"
            );
        }
    }
}

/// The mapping in the other direction, which is what a caller actually uses.
#[test]
fn decoded_row_of_finds_sampled_rows_and_refuses_skipped_ones() {
    let stack = TiffStack::from_bytes(build(2, Compression::None, false, false, 1)).unwrap();
    let (_, band) = sampled(&stack.frame(0).unwrap(), 0..H, 4);

    // Strips 0, 4, 8... were taken; each holds 2 rows.
    assert_eq!(band.decoded_row_of(0), Some(0));
    assert_eq!(band.decoded_row_of(1), Some(1));
    assert_eq!(
        band.decoded_row_of(8),
        Some(2),
        "the second strip taken follows the first"
    );
    assert_eq!(band.decoded_row_of(9), Some(3));
    assert_eq!(band.decoded_row_of(16), Some(4));
    // Rows in the strips that were stepped over simply are not there.
    for skipped in [2, 3, 4, 5, 6, 7, 10, 11] {
        assert_eq!(
            band.decoded_row_of(skipped),
            None,
            "row {skipped} was in a skipped strip"
        );
    }
}

/// A row index the result does not have is worse than no answer: the caller
/// uses it to index the decoded plane. The last strip of a frame is usually
/// short — 51 rows in strips of 2 leaves one holding a single row — and being
/// inside a strip that was taken does not put a row inside what that strip
/// actually held.
///
/// Found by the fuzzer, which reached it as a 1-row frame declaring 2 rows per
/// strip: `decoded_row_of(1)` answered 1 for a result one row tall.
#[test]
fn decoded_row_of_stays_inside_the_frame_it_built() {
    let stack = TiffStack::from_bytes(build(2, Compression::None, false, false, 1)).unwrap();
    // Step 5 over 26 strips takes strips 0, 5, 10, 15, 20, 25 — and 25 is the
    // short one, holding only row 50.
    let (cropped, band) = sampled(&stack.frame(0).unwrap(), 0..H, 5);
    let height = cropped.info().height;
    assert_eq!(
        band.decoded_row_of(50),
        Some(height - 1),
        "the short strip's one row"
    );

    // Every answer, for every row anyone might ask about, has to be one the
    // decoded frame actually has.
    for source in 0..H + 4 {
        if let Some(row) = band.decoded_row_of(source) {
            assert!(
                row < height,
                "source row {source} answered {row}, but the band is only {height} rows"
            );
        }
    }
    assert_eq!(
        band.decoded_row_of(51),
        None,
        "past the end of the short strip that was taken"
    );
}

/// The shape the fuzzer actually found: a frame claiming more rows per strip
/// than it has rows at all. `RowsPerStrip` and `ImageLength` are separate tags,
/// so nothing but a reader stops them disagreeing — and this crate's own writer
/// never produces it, which is why it takes a hostile file to reach.
#[test]
fn a_frame_claiming_more_rows_per_strip_than_it_has() {
    let opts = WriterOptions::new(4, 1, SampleType::U8);
    let mut w = TiffWriter::new(Cursor::new(Vec::new()), opts).unwrap();
    w.write_frame_u8(&[1, 2, 3, 4]).unwrap();
    let stack = TiffStack::from_bytes(w.finish().unwrap().into_inner()).unwrap();

    let mut frame = stack.frames[0].clone();
    assert_eq!(frame.height, 1);
    frame.rows_per_strip = 2; // the file says its one strip holds two rows

    let frame = Frame::new(&stack.data, &frame, stack.byte_order);
    for step in [1u32, 2, 3] {
        let (cropped, band) = sampled(&frame, 0..1, step);
        assert_eq!(
            cropped.info().height,
            1,
            "step {step}: the file only has one row"
        );
        assert_eq!(band.decoded_row_of(0), Some(0), "step {step}");
        assert_eq!(
            band.decoded_row_of(1),
            None,
            "step {step}: the strip claims a second row the frame does not have"
        );
    }
}

/// The saving, stated as the property that motivates it.
#[test]
fn stepping_decodes_proportionally_fewer_strips() {
    let stack = TiffStack::from_bytes(build(2, Compression::None, false, false, 1)).unwrap();
    let frame = stack.frame(0).unwrap();
    let all = band(&frame, 0..H).0.info().strip_offsets.len();
    for step in [2u32, 4, 8] {
        let taken = sampled(&frame, 0..H, step).0.info().strip_offsets.len();
        assert!(
            taken <= all.div_ceil(step as usize) + 1,
            "step {step}: took {taken} of {all} strips, expected about {}",
            all.div_ceil(step as usize)
        );
        assert!(taken >= 1);
    }
}

/// A step of one has to be exactly the contiguous crop, since that is the path
/// every non-sampled read takes.
#[test]
fn a_step_of_one_is_the_ordinary_crop() {
    let stack = TiffStack::from_bytes(build(4, Compression::Lzw, true, false, 3)).unwrap();
    let frame = stack.frame(0).unwrap();
    let (plain, plain_cov) = band(&frame, 8..24);
    let (stepped, stepped_cov) = sampled(&frame, 8..24, 1);
    assert_eq!(stepped_cov, plain_cov);
    assert_eq!(stepped.info().height, plain.info().height);
    assert_eq!(stepped.info().strip_offsets, plain.info().strip_offsets);
}

/// Stepping over a *tiled* frame would skip columns as well as rows, because a
/// tile row is several consecutive entries. Refused rather than silently
/// scrambling the image.
#[test]
fn stepping_a_tiled_frame_is_refused() {
    let stack = TiffStack::from_bytes(build(4, Compression::None, false, false, 1)).unwrap();
    let mut frame = stack.frames[0].clone();
    frame.tile_size = Some((16, 16));
    let err = Frame::new(&stack.data, &frame, stack.byte_order)
        .crop(Crop::Sampled {
            rows: 0..H,
            step: 4,
        })
        .unwrap_err()
        .to_string();
    assert!(err.contains("stripped frames"), "unhelpful error: {err}");
}

/// Degenerate steps must not produce an empty or out-of-range band.
#[test]
fn a_step_past_the_frame_still_yields_one_piece() {
    let stack = TiffStack::from_bytes(build(4, Compression::None, false, false, 1)).unwrap();
    let frame = stack.frame(0).unwrap();
    for step in [1u32, 1_000, u32::MAX] {
        let (cropped, band) = sampled(&frame, 0..H, step);
        let height = cropped.info().height;
        assert!(band.pieces >= 1, "step {step} took nothing");
        // The final strip of a frame is usually short, so the height is at most
        // the round number and the decode has to agree with whichever it is.
        assert!(height <= band.pieces * band.rows_per_piece);
        assert!(height > (band.pieces - 1) * band.rows_per_piece);
        let cut = reads::all(&cropped, Stored(stack.byte_order))
            .unwrap_or_else(|e| panic!("step {step} did not decode: {e:#}"));
        assert_eq!(cut[0].len(), W as usize * height as usize);
    }
}
