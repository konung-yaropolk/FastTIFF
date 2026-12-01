//! The [`Frame`] read API: what it borrows, what it decodes, and what it
//! refuses.
//!
//! The decode core is held to the old readers bit for bit by the oracle in
//! `src/decode/oracle_tests.rs`. These are the promises that are new: a
//! multi-strip uncompressed frame borrowed straight from the mapping, and a
//! whole stored frame of any samples per pixel; `borrowed` handing back what
//! a borrowing read would, for as long as the source; a planar plane read without
//! touching the others; a short strip failing before its predictor runs; an
//! undersold single strip read whole by every reader; a wrapping offset
//! refused, not followed; the plane index checked rather than clamped; the
//! destination contract; and a `Debug` that prints no pixels.

use crate::common::open_tiff;
use fast_tiff_lib::units::{Display, File, Stored};
use fast_tiff_lib::{
    ByteOrder, Compression, Crop, DecodeScratch, DisplayMap, DisplayMaps, ErrorKind, Pixels,
    SampleType, TiffStack, TiffWriter, WriterOptions,
};
use std::io::Cursor;

fn temp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("ftl-frame-{}-{name}", std::process::id()))
}

fn ramp(n: usize) -> Vec<u16> {
    (0..n).map(|i| (i * 7 + 3) as u16).collect()
}

fn write_u16(opts: WriterOptions, frames: &[&[u16]]) -> Vec<u8> {
    let mut w = TiffWriter::new(Cursor::new(Vec::new()), opts).unwrap();
    for f in frames {
        w.write_frame_u16(f).unwrap();
    }
    w.finish().unwrap().into_inner()
}

/// A libtiff-style uncompressed frame, sixteen strips back to back, is read
/// as the mapping's own bytes: no decode, no copy, `out` untouched. The old
/// readers borrowed only a single-strip frame and copied this one.
#[test]
fn a_contiguous_multi_strip_frame_is_borrowed_from_the_source() {
    let (w, h) = (64u32, 64u32);
    let pixels = ramp((w * h) as usize);
    let opts = WriterOptions::new(w, h, SampleType::U16).rows_per_strip(4);
    let path = temp("multi-strip.tif");
    std::fs::write(&path, write_u16(opts, &[&pixels])).unwrap();
    let stack = open_tiff(&path).unwrap();
    assert_eq!(stack.frames[0].strip_offsets.len(), 16);

    let frame = stack.frame(0).unwrap();
    let units = Display { range: None };
    assert!(frame.borrows(units, 0));
    let mut out = Vec::new();
    let mut scratch = DecodeScratch::new();
    let (px, maps) = frame.read(units, 0, &mut out, &mut scratch).unwrap();
    assert!(matches!(px, Pixels::Borrowed(_)) && px.is_source());
    let file = stack.data.as_ptr_range();
    assert!(
        file.contains(&(px.as_ptr() as *const u8)),
        "inside the mapping"
    );
    assert_eq!(&*px, &pixels[..]);
    assert_eq!(maps, DisplayMaps::One(DisplayMap::Identity));
    assert!(out.is_empty(), "a borrowed read leaves `out` as it was");
    assert_eq!(scratch.held_bytes(), 0, "and needs no scratch");
    // The stored bytes borrow too, in the file's byte order.
    assert!(frame.borrows(Stored(stack.byte_order), 0));
    drop(stack);
    let _ = std::fs::remove_file(path);
}

/// `borrowed` is what `read` hands back when it borrows, and nothing when it
/// would decode: the same predicate, with samples that live as long as the
/// source rather than as a borrow of `out`, so a caller reading several
/// planes can keep them beside the buffers it decodes the others into.
#[test]
fn borrowed_is_the_read_that_borrows() {
    let (w, h) = (32u32, 24u32);
    let pixels = ramp((w * h) as usize);
    let units = Display { range: None };
    for compression in [Compression::None, Compression::Lzw] {
        let opts = WriterOptions::new(w, h, SampleType::U16)
            .rows_per_strip(5)
            .compression(compression);
        let stack = TiffStack::from_bytes(write_u16(opts, &[&pixels])).unwrap();
        let frame = stack.frame(0).unwrap();
        let mut out = Vec::new();
        let mut scratch = DecodeScratch::new();
        let borrowed = frame.borrowed(units, 0);
        assert_eq!(
            borrowed.is_some(),
            frame.borrows(units, 0),
            "{compression:?}"
        );
        let (read, _) = frame.read(units, 0, &mut out, &mut scratch).unwrap();
        match borrowed {
            Some(b) => {
                assert!(b.is_source() && read.is_source());
                assert_eq!(b.as_ptr(), read.as_ptr(), "the same bytes of the source");
            }
            None => {
                assert_eq!(compression, Compression::Lzw);
                assert!(!read.is_source());
            }
        }
        assert_eq!(&*read, &pixels[..]);
        // Past the last plane there is nothing to borrow.
        assert!(frame.borrowed(units, 1).is_none());
    }
}

/// A planar frame's plane decodes from its own strips only: a plane whose
/// strips are garbage cannot stop another from being read. The old readers
/// decompressed every plane for any one of them.
#[test]
fn a_planar_plane_reads_without_the_other_planes() {
    let (w, h) = (48u32, 32u32);
    let n = (w * h) as usize;
    let mut chunky = Vec::with_capacity(n * 3);
    for i in 0..n {
        for p in 0..3 {
            chunky.push(((i * (p + 2) + p * 1000) % 65536) as u16);
        }
    }
    // The writer takes planar frames plane after plane.
    let planar: Vec<u16> = (0..3)
        .flat_map(|p| (0..n).map(move |i| ((i * (p + 2) + p * 1000) % 65536) as u16))
        .collect();
    let opts = WriterOptions::new(w, h, SampleType::U16)
        .samples_per_pixel(3)
        .planar(true)
        .compression(Compression::Lzw)
        .rows_per_strip(8);
    let mut bytes = write_u16(opts, &[&planar]);
    let stack = TiffStack::from_bytes(bytes.clone()).unwrap();
    let info = &stack.frames[0];
    assert!(info.is_planar());
    let per_plane = info.strip_offsets.len() / 3;
    // Corrupt every strip of plane 2: LZW's first code becomes the end code.
    for j in 2 * per_plane..3 * per_plane {
        let off = info.strip_offsets[j] as usize;
        let len = info.strip_byte_counts[j] as usize;
        bytes[off..off + len].fill(0xFF);
    }
    let stack = TiffStack::from_bytes(bytes).unwrap();
    let frame = stack.frame(0).unwrap();
    let mut scratch = DecodeScratch::new();
    for p in 0..2 {
        let mut out = Vec::new();
        let (px, _) = frame
            .read(Display { range: None }, p, &mut out, &mut scratch)
            .unwrap_or_else(|e| panic!("plane {p}: {e}"));
        let want: Vec<u16> = (0..n).map(|i| chunky[i * 3 + p]).collect();
        assert_eq!(&*px, &want[..], "plane {p}");
    }
    let mut out = Vec::new();
    assert!(frame
        .read(Display { range: None }, 2, &mut out, &mut scratch)
        .is_err());
}

/// A strip that decodes short is an error, whichever strip it is — even the
/// middle one of a frame decoded on several cores — and never a frame with a
/// hole in it.
#[test]
fn a_frame_whose_middle_strip_is_short_is_malformed() {
    let (w, h) = (1024u32, 1024u32);
    let pixels = ramp((w * h) as usize);
    for compression in [Compression::Lzw, Compression::Deflate, Compression::None] {
        let opts = WriterOptions::new(w, h, SampleType::U16)
            .compression(compression)
            .predictor(true)
            .rows_per_strip(64);
        let stack = TiffStack::from_bytes(write_u16(opts, &[&pixels])).unwrap();
        // The middle strip's data cut to half: it decodes to fewer bytes
        // than its rows hold.
        let mut info = stack.frames[0].clone();
        let mut counts: Vec<u64> = info.strip_byte_counts.to_vec();
        let mid = counts.len() / 2;
        counts[mid] /= 2;
        info.strip_byte_counts = counts.into();
        for parallel in [false, true] {
            let _p = fast_tiff_lib::parallel_decode_scope(parallel);
            let frame = fast_tiff_lib::Frame::new(&stack.data, &info, stack.byte_order);
            let mut out = vec![0u16; (w * h) as usize];
            let e = frame
                .read_into(
                    Display { range: None },
                    0,
                    &mut [&mut out[..]],
                    &mut DecodeScratch::new(),
                )
                .unwrap_err();
            assert_eq!(
                e.kind(),
                ErrorKind::Malformed,
                "{compression:?} parallel {parallel}: {e}"
            );
        }
    }
}

/// The core refuses a plane past the last, and a destination of the wrong
/// size, rather than clamping or truncating; the old readers kept clamping.
#[test]
fn a_plane_past_the_last_or_a_wrong_destination_is_refused() {
    let pixels = ramp(16 * 8);
    let bytes = write_u16(WriterOptions::new(16, 8, SampleType::U16), &[&pixels]);
    let stack = TiffStack::from_bytes(bytes).unwrap();
    let frame = stack.frame(0).unwrap();
    let mut scratch = DecodeScratch::new();
    let mut out = Vec::new();
    let e = frame.read(File, 1, &mut out, &mut scratch).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidInput);
    let mut short = vec![0f32; 16 * 8 - 1];
    let e = frame
        .read_into(File, 0, &mut [&mut short[..]], &mut scratch)
        .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidInput);
    assert!(short.iter().all(|&v| v == 0.0), "nothing written");
    assert_eq!(
        stack.frame(1).unwrap_err().kind(),
        ErrorKind::InvalidInput,
        "a frame past the end"
    );
}

/// Every element of a destination is written: what it held before never
/// shows, whatever the route — borrowed source, direct decode, per-piece
/// conversion, assembled wide data.
#[test]
fn a_dirty_destination_comes_back_fully_written() {
    let pixels = ramp(40 * 30);
    for (compression, rps) in [(Compression::None, 30), (Compression::Lzw, 7)] {
        let opts = WriterOptions::new(40, 30, SampleType::U16)
            .compression(compression)
            .rows_per_strip(rps);
        let stack = TiffStack::from_bytes(write_u16(opts, &[&pixels])).unwrap();
        let frame = stack.frame(0).unwrap();
        let mut scratch = DecodeScratch::new();
        for fill in [0u16, 0xFFFF, 0xA5A5] {
            let mut out = vec![fill; pixels.len()];
            frame
                .read_into(
                    Display { range: None },
                    0,
                    &mut [&mut out[..]],
                    &mut scratch,
                )
                .unwrap();
            assert_eq!(out, pixels, "{compression:?}, filled with {fill:#x}");
            let mut f = vec![f32::NAN; pixels.len()];
            frame
                .read_into(File, 0, &mut [&mut f[..]], &mut scratch)
                .unwrap();
            assert!(f.iter().zip(&pixels).all(|(&a, &b)| a == b as f32));
        }
    }
}

/// A crop reads what the full frame holds in the rows it covers, and its
/// coverage says which rows those are.
#[test]
fn a_cropped_frame_holds_the_rows_its_coverage_names() {
    let (w, h) = (32u32, 40u32);
    let pixels = ramp((w * h) as usize);
    let opts = WriterOptions::new(w, h, SampleType::U16)
        .compression(Compression::Deflate)
        .rows_per_strip(6);
    let stack = TiffStack::from_bytes(write_u16(opts, &[&pixels])).unwrap();
    let frame = stack.frame(0).unwrap();
    let mut scratch = DecodeScratch::new();
    for crop in [
        Crop::Rows(10..17),
        Crop::Region {
            cols: 3..9,
            rows: 20..40,
        },
        Crop::Sampled {
            rows: 0..40,
            step: 3,
        },
    ] {
        let (band, cov) = frame.crop(crop.clone()).unwrap();
        let mut out = Vec::new();
        let (px, _) = band
            .read(Display { range: None }, 0, &mut out, &mut scratch)
            .unwrap();
        assert_eq!(cov.cols, 0..w, "{crop:?}: strips keep the full width");
        for source_row in 0..h {
            if let Some(row) = cov.decoded_row_of(source_row) {
                let (a, b) = (row as usize * w as usize, source_row as usize * w as usize);
                assert_eq!(
                    &px[a..a + w as usize],
                    &pixels[b..b + w as usize],
                    "{crop:?} row {source_row}"
                );
            }
        }
    }
}

/// The stored frame in either byte order is the file's samples, swapped or
/// not; read as the host's order it is the samples themselves.
#[test]
fn the_stored_frame_is_the_samples_in_the_order_asked_for() {
    let pixels = ramp(24 * 10);
    let opts = WriterOptions::new(24, 10, SampleType::U16)
        .compression(Compression::PackBits)
        .predictor(true)
        .rows_per_strip(3);
    let stack = TiffStack::from_bytes(write_u16(opts, &[&pixels])).unwrap();
    let frame = stack.frame(0).unwrap();
    let mut scratch = DecodeScratch::new();
    let n = frame.stored_frame_len().unwrap();
    let mut host = vec![0u8; n];
    frame
        .stored_frame_into(ByteOrder::host(), &mut host, &mut scratch)
        .unwrap();
    assert_eq!(bytemuck::cast_slice::<u8, u16>(&host), &pixels[..]);
    let mut big = vec![0u8; n];
    frame
        .stored_frame_into(ByteOrder::Big, &mut big, &mut scratch)
        .unwrap();
    let want: Vec<u8> = pixels.iter().flat_map(|v| v.to_be_bytes()).collect();
    assert_eq!(big, want);
}

/// The whole stored frame borrows the way a plane does, at any samples per
/// pixel, chunky or planar, when it is one uncompressed run in the byte order
/// asked for — what writing a frame back out wants — and is decoded into
/// `out` otherwise. The readers before `Frame` borrowed a whole frame only
/// when it was one strip.
#[test]
fn a_stored_frame_borrows_whatever_its_samples_when_it_is_one_run() {
    let (w, h) = (40u32, 12u32);
    let n = (w * h) as usize;
    for (st, planar, compression, rps) in [
        (SampleType::U8, false, Compression::None, 12),
        (SampleType::U8, false, Compression::None, 4),
        (SampleType::U8, true, Compression::None, 3),
        (SampleType::U16, true, Compression::None, 5),
        (SampleType::U8, false, Compression::Lzw, 4),
        (SampleType::U16, true, Compression::Deflate, 12),
    ] {
        let opts = WriterOptions::new(w, h, st)
            .samples_per_pixel(3)
            .planar(planar)
            .compression(compression)
            .rows_per_strip(rps);
        let samples: Vec<u8> = (0..n * 3 * st.bytes())
            .map(|i| (i * 5 % 251) as u8)
            .collect();
        let mut writer = TiffWriter::new(Cursor::new(Vec::new()), opts).unwrap();
        writer.write_frame_bytes(&samples).unwrap();
        let stack = TiffStack::from_bytes(writer.finish().unwrap().into_inner()).unwrap();
        let frame = stack.frame(0).unwrap();
        let label = format!("{st:?} planar {planar} {compression:?} rps {rps}");
        let mut scratch = DecodeScratch::new();
        for order in [ByteOrder::Little, ByteOrder::Big] {
            let mut want = vec![0u8; frame.stored_frame_len().unwrap()];
            frame
                .stored_frame_into(order, &mut want, &mut scratch)
                .unwrap();
            let mut out = Vec::new();
            let px = frame.stored_frame(order, &mut out, &mut scratch).unwrap();
            assert_eq!(&*px, &want[..], "{label}, {order:?}");
            let one_run = compression == Compression::None
                && (order == stack.byte_order || st == SampleType::U8);
            assert_eq!(px.is_source(), one_run, "{label}, {order:?}");
            if one_run {
                let file = stack.data.as_ptr_range();
                assert!(file.contains(&px.as_ptr()), "{label}: inside the file");
                assert!(out.is_empty(), "{label}: `out` untouched");
            }
        }
    }
}

/// A whole stack at once is plane 0 of every frame, as a read of each frame
/// gives it, whatever the units, the codec or the samples per pixel. A
/// `Stored` preload takes 4- and 8-bit stacks, whose bytes are their samples;
/// a 16-bit one is refused, where `preload_frames_u8` handed back bytes that a
/// `Vec<u8>` does not hold aligned for `u16`.
#[test]
fn a_preload_is_every_frames_plane_0_and_stored_takes_bytes_only() {
    let (w, h) = (24u32, 10u32);
    let n = (w * h) as usize;
    for (spp, compression) in [
        (1u16, Compression::None),
        (1, Compression::Lzw),
        (3, Compression::Lzw),
    ] {
        let frames: Vec<Vec<u16>> = (0..3)
            .map(|f| {
                ramp(n * spp as usize)
                    .iter()
                    .map(|v| v ^ (f * 911))
                    .collect()
            })
            .collect();
        let refs: Vec<&[u16]> = frames.iter().map(|f| &f[..]).collect();
        let opts = WriterOptions::new(w, h, SampleType::U16)
            .samples_per_pixel(spp)
            .compression(compression)
            .rows_per_strip(3);
        let stack = TiffStack::from_bytes(write_u16(opts, &refs)).unwrap();
        let shown = stack.preload(Display { range: None }).unwrap();
        let values = stack.preload(File).unwrap();
        assert_eq!((shown.len(), values.len()), (3, 3));
        for i in 0..3 {
            let frame = stack.frame(i).unwrap();
            let mut out = Vec::new();
            let mut scratch = DecodeScratch::new();
            let (px, _) = frame
                .read(Display { range: None }, 0, &mut out, &mut scratch)
                .unwrap();
            assert_eq!(
                &shown[i][..],
                &px[..],
                "{compression:?} spp {spp}: frame {i}"
            );
            let mut out = Vec::new();
            let (px, ()) = frame.read(File, 0, &mut out, &mut scratch).unwrap();
            assert_eq!(
                &values[i][..],
                &px[..],
                "{compression:?} spp {spp}: frame {i}"
            );
        }
        assert_eq!(
            stack.preload(Stored(ByteOrder::Little)).unwrap_err().kind(),
            ErrorKind::InvalidInput,
            "{compression:?} spp {spp}: a Stored preload of 16-bit samples"
        );
    }
    // 8-bit: the bytes as they are.
    let pixels: Vec<u8> = (0..n).map(|i| (i * 13) as u8).collect();
    let mut wr = TiffWriter::new(
        Cursor::new(Vec::new()),
        WriterOptions::new(w, h, SampleType::U8).compression(Compression::Lzw),
    )
    .unwrap();
    wr.write_frame_u8(&pixels).unwrap();
    let stack = TiffStack::from_bytes(wr.finish().unwrap().into_inner()).unwrap();
    assert_eq!(stack.preload(Stored(ByteOrder::Big)).unwrap(), vec![pixels]);
}

/// The entry for `tag` in the writer's first IFD: a classic little-endian
/// file.
fn first_ifd_entry(file: &[u8], tag: u16) -> usize {
    assert_eq!(&file[..4], b"II*\0", "a classic little-endian file");
    let ifd = u32::from_le_bytes(file[4..8].try_into().unwrap()) as usize;
    let count = u16::from_le_bytes(file[ifd..ifd + 2].try_into().unwrap()) as usize;
    (0..count)
        .map(|i| ifd + 2 + i * 12)
        .find(|&e| u16::from_le_bytes(file[e..e + 2].try_into().unwrap()) == tag)
        .unwrap_or_else(|| panic!("tag {tag} is not in the first IFD"))
}

/// Overwrite how many values the entry for `tag` in the writer's first IFD
/// holds: with 0, a tag that is there and says nothing.
fn patch_strip_count(file: &mut [u8], tag: u16, values: u32) {
    let e = first_ifd_entry(file, tag);
    file[e + 4..e + 8].copy_from_slice(&values.to_le_bytes());
}

/// Overwrite the one-value StripOffsets (273) or StripByteCounts (279) entry
/// of the writer's first IFD: a classic little-endian file, its value inline.
fn patch_strip_tag(file: &mut [u8], tag: u16, value: u32) {
    let e = first_ifd_entry(file, tag);
    match u16::from_le_bytes(file[e + 2..e + 4].try_into().unwrap()) {
        3 => file[e + 8..e + 10].copy_from_slice(&(value as u16).to_le_bytes()),
        4 => file[e + 8..e + 12].copy_from_slice(&value.to_le_bytes()),
        other => panic!("tag {tag} has type {other}"),
    }
}

/// A lone uncompressed strip whose StripByteCounts undersells its frame — a
/// zero, one row's bytes, two bytes short, or no count at all — is read for
/// the frame's size when the file holds that much from the strip on, the way
/// libtiff reads one, by every reader alike: the indexer repairs the count.
/// Before, the old single-sample borrow read such a frame (and with it the C
/// interface's `ftl_read_u16` or `ftl_read_f32`, whichever it was) and every
/// other reader refused it. A count the file cannot back stays as it is, and
/// the frame is refused.
#[test]
fn an_undersold_single_strip_reads_whole_when_the_file_holds_it() {
    let (w, h) = (8u32, 4u32);
    let pixels = ramp((w * h) as usize);
    let bytes = write_u16(WriterOptions::new(w, h, SampleType::U16), &[&pixels]);
    let units = Display { range: None };
    for count in [None, Some(0u32), Some(16), Some(62)] {
        let mut file = bytes.clone();
        match count {
            Some(count) => patch_strip_tag(&mut file, 279, count),
            None => patch_strip_count(&mut file, 279, 0),
        }
        let stack = TiffStack::from_bytes(file).unwrap();
        assert_eq!(&stack.frames[0].strip_byte_counts[..], &[64], "{count:?}");
        let frame = stack.frame(0).unwrap();
        assert!(frame.borrows(units, 0), "{count:?}");
        let (mut out, mut scratch) = (Vec::new(), DecodeScratch::new());
        let (px, _) = frame.read(units, 0, &mut out, &mut scratch).unwrap();
        assert_eq!(&*px, &pixels[..], "{count:?}: Frame::read");
        let mut f = vec![f32::NAN; pixels.len()];
        frame
            .read_into(File, 0, &mut [&mut f[..]], &mut scratch)
            .unwrap();
        assert!(f.iter().zip(&pixels).all(|(&a, &b)| a == b as f32));
    }
    // The strip moved to where the file ends before the frame does.
    let mut file = bytes.clone();
    let at = file.len() as u32 - 20;
    patch_strip_tag(&mut file, 273, at);
    patch_strip_tag(&mut file, 279, 16);
    let stack = TiffStack::from_bytes(file).unwrap();
    assert_eq!(&stack.frames[0].strip_byte_counts[..], &[16]);
    let frame = stack.frame(0).unwrap();
    assert!(!frame.borrows(units, 0));
    let (mut out, mut scratch) = (Vec::new(), DecodeScratch::new());
    let e = frame.read(units, 0, &mut out, &mut scratch).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Malformed);
    // And with no count at all.
    let mut file = bytes.clone();
    patch_strip_tag(&mut file, 273, at);
    patch_strip_count(&mut file, 279, 0);
    let stack = TiffStack::from_bytes(file).unwrap();
    assert!(stack.frames[0].strip_byte_counts.is_empty());
    let frame = stack.frame(0).unwrap();
    let e = frame.read(units, 0, &mut out, &mut scratch).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Malformed);
}

/// A strip whose end would be past the top of `u64` is no strip of any file.
/// Every read refuses it as malformed — through a `FrameInfo` built by hand,
/// which nothing has vetted — and none panics on the sum or wraps it round:
/// here plane 1 of a planar frame in one strip would start at file byte 16.
#[test]
fn a_strip_whose_end_would_wrap_past_u64_is_malformed() {
    use fast_tiff_lib::{FrameInfo, SampleFormat, Strips};
    let file = vec![0x11u8; 4096];
    for predictor in [1, 2] {
        let info = FrameInfo {
            width: 8,
            height: 4,
            bits_per_sample: 16,
            samples_per_pixel: 2,
            sample_format: SampleFormat::UnsignedInt,
            compression: Compression::None,
            predictor,
            photometric: 1,
            planar_config: 2,
            tile_size: None,
            ink_set: 1,
            // 64 bytes a plane: plane 1 starts at 2^64 + 16.
            strip_offsets: Strips::One(u64::MAX - 63 + 16),
            strip_byte_counts: Strips::One(128),
            rows_per_strip: 4,
        };
        let frame = fast_tiff_lib::Frame::new(&file, &info, ByteOrder::Little);
        let mut scratch = DecodeScratch::new();
        let malformed = |r: fast_tiff_lib::Result<()>, what: &str| {
            assert_eq!(
                r.unwrap_err().kind(),
                ErrorKind::Malformed,
                "predictor {predictor}: {what}"
            );
        };
        for plane in [0, 1] {
            assert!(!frame.borrows(Display { range: None }, plane));
            let mut out = Vec::new();
            malformed(
                frame
                    .read(Display { range: None }, plane, &mut out, &mut scratch)
                    .map(drop),
                "Display",
            );
            let mut out = Vec::new();
            malformed(
                frame
                    .read(Stored(ByteOrder::Little), plane, &mut out, &mut scratch)
                    .map(drop),
                "Stored",
            );
        }
        let mut out = vec![0u8; 128];
        malformed(
            frame.stored_frame_into(ByteOrder::Little, &mut out, &mut scratch),
            "stored_frame_into",
        );
        let mut out = Vec::new();
        malformed(
            frame
                .stored_frame(ByteOrder::Little, &mut out, &mut scratch)
                .map(drop),
            "stored_frame",
        );
    }
}

/// `{:?}` of a frame or a scratch says what it is, not what it holds: a
/// frame borrows the whole file, and printing a mapping of gigabytes from a
/// `dbg!` is a stall, not a diagnostic.
#[test]
fn debug_formatting_prints_no_pixels() {
    let pixels = ramp(256 * 256);
    let opts = WriterOptions::new(256, 256, SampleType::U16)
        .compression(Compression::Lzw)
        .rows_per_strip(64);
    let stack = TiffStack::from_bytes(write_u16(opts, &[&pixels])).unwrap();
    let frame = stack.frame(0).unwrap();
    let text = format!("{frame:?}");
    assert!(text.len() < 2000, "{} characters", text.len());
    assert!(
        text.contains(&format!("len: {}", stack.data.len())),
        "{text}"
    );
    let mut scratch = DecodeScratch::new();
    let mut out = Vec::new();
    frame.read(File, 0, &mut out, &mut scratch).unwrap();
    assert!(scratch.held_bytes() >= 256 * 64 * 2);
    let text = format!("{scratch:?}");
    assert!(text.len() < 200, "{text}");
}
