//! Encoder unit tests: everything stays in memory (Cursor), and pixel checks
//! round-trip through the *public decoder* — the strongest guarantee that what
//! the writer emits is exactly what the reader consumes.

use super::*;
use crate::ifd::{self, ByteOrder};
use crate::index::{FrameInfo, SampleFormat};
use crate::metadata::{DisplayMode, StackMetaWrite};
use crate::test_reads as reads;
use crate::units::{Display, File, Stored};
use crate::{DecodeScratch, Frame};
use std::io::Cursor;

/// Write `frames` through a fully-configured writer into an in-memory buffer.
fn write_stack(options: WriterOptions, frames: &[Vec<u8>]) -> Vec<u8> {
    let mut w = TiffWriter::new(Cursor::new(Vec::new()), options).unwrap();
    for f in frames {
        w.write_frame_bytes(f).unwrap();
    }
    w.finish().unwrap().into_inner()
}

/// Minimal reader-side parse of one IFD into a `FrameInfo` (the same defaults
/// `index::frame_info_from_entries` uses), so unit tests can decode written
/// bytes without touching the filesystem.
fn parse_frames(bytes: &[u8]) -> (Vec<FrameInfo>, ByteOrder) {
    let (order, flavor, first) = ifd::read_header(bytes).unwrap();
    let mut frames = Vec::new();
    let mut offset = first as usize;
    while offset != 0 {
        let parsed = ifd::read_ifd(bytes, offset, order, flavor).unwrap();
        // The spec requires ascending tag order; verify on every IFD we parse.
        let tags: Vec<u16> = parsed.entries.iter().map(|e| e.tag).collect();
        let mut sorted = tags.clone();
        sorted.sort_unstable();
        assert_eq!(tags, sorted, "IFD entries must be in ascending tag order");

        let mut width = 0;
        let mut height = 0;
        let mut bits = 16u16;
        let mut spp = 1u16;
        let mut format = 1u16;
        let mut compression = 1u16;
        let mut predictor = 1u16;
        let mut photometric = 1u16;
        let mut rows_per_strip = u32::MAX;
        let mut strip_offsets = Vec::new();
        let mut strip_byte_counts = Vec::new();
        for e in &parsed.entries {
            match e.tag {
                256 => width = e.as_u32(bytes, order).unwrap(),
                257 => height = e.as_u32(bytes, order).unwrap(),
                258 => bits = e.as_u32(bytes, order).unwrap() as u16,
                259 => compression = e.as_u32(bytes, order).unwrap() as u16,
                262 => photometric = e.as_u32(bytes, order).unwrap() as u16,
                273 => strip_offsets = e.as_u32_array(bytes, order).unwrap(),
                277 => spp = e.as_u32(bytes, order).unwrap() as u16,
                278 => rows_per_strip = e.as_u32(bytes, order).unwrap(),
                279 => strip_byte_counts = e.as_u32_array(bytes, order).unwrap(),
                317 => predictor = e.as_u32(bytes, order).unwrap() as u16,
                339 => format = e.as_u32(bytes, order).unwrap() as u16,
                _ => {}
            }
        }
        if rows_per_strip == u32::MAX {
            rows_per_strip = height;
        }
        frames.push(FrameInfo {
            width,
            height,
            bits_per_sample: bits,
            samples_per_pixel: spp,
            sample_format: match format {
                2 => SampleFormat::SignedInt,
                3 => SampleFormat::Float,
                _ => SampleFormat::UnsignedInt,
            },
            compression: match compression {
                1 => Compression::None,
                5 => Compression::Lzw,
                32773 => Compression::PackBits,
                8 | 32946 => Compression::Deflate,
                50000 | 34926 => Compression::Zstd,
                other => Compression::Other(other),
            },
            predictor,
            photometric,
            planar_config: 1,
            tile_size: None,
            ink_set: 1,
            strip_offsets: strip_offsets.into_iter().map(u64::from).collect(),
            strip_byte_counts: strip_byte_counts.into_iter().map(u64::from).collect(),
            rows_per_strip,
        });
        offset = parsed.next_offset as usize;
    }
    (frames, order)
}

fn le_bytes_u16(vals: &[u16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn header_and_chain_structure() {
    let opts = WriterOptions::new(2, 2, SampleType::U8);
    let bytes = write_stack(opts, &[vec![1, 2, 3, 4], vec![5, 6, 7, 8]]);

    assert_eq!(&bytes[0..2], b"II", "always little-endian");
    let (frames, order) = parse_frames(&bytes);
    assert_eq!(order, ByteOrder::Little);
    assert_eq!(frames.len(), 2);
    assert_eq!((frames[0].width, frames[0].height), (2, 2));
    assert_eq!(frames[0].bits_per_sample, 8);
    assert_eq!(frames[0].compression, Compression::None);
    // Uncompressed default: the whole frame as one strip.
    assert_eq!(frames[0].strip_offsets.len(), 1);
    assert_eq!(&frames[1].strip_byte_counts[..], &[4]);
}

#[test]
fn uncompressed_u16_is_the_readers_zero_copy_layout() {
    let pixels: Vec<u16> = (0..12).map(|v| v * 1000).collect();
    let mut w = TiffWriter::new(
        Cursor::new(Vec::new()),
        WriterOptions::new(4, 3, SampleType::U16),
    )
    .unwrap();
    w.write_frame_u16(&pixels).unwrap();
    let bytes = w.finish().unwrap().into_inner();

    let (frames, order) = parse_frames(&bytes);
    let mut out = Vec::new();
    let (decoded, _) = Frame::new(&bytes, &frames[0], order)
        .read(Display::default(), 0, &mut out, &mut DecodeScratch::new())
        .unwrap();
    assert_eq!(&*decoded, &pixels[..]);
    // Single uncompressed native-order strip: the read borrows, no decode.
    #[cfg(target_endian = "little")]
    assert!(
        decoded.is_source(),
        "uncompressed single-strip output must hit the reader's zero-copy path"
    );
}

#[test]
fn all_codecs_roundtrip_with_and_without_predictor() {
    // Gradient + repetition: exercises literal and run PackBits records and
    // gives the predictor something to shrink.
    let pixels: Vec<u16> = (0..6 * 5).map(|i| 500 + (i as u16 % 7) * 3).collect();
    let data = le_bytes_u16(&pixels);

    // ZSTD only when its codec is compiled in — the pure-Rust codecs must still
    // be exercised in a `--no-default-features` (wasm-shaped) build.
    // `mut` only when the ZSTD push below is compiled in; without the
    // attribute this is the one warning in the `--no-default-features` build,
    // which is exactly the configuration that should stay clean so a real new
    // warning there is visible.
    #[cfg_attr(not(feature = "codec-zstd"), allow(unused_mut))]
    let mut codecs = vec![
        Compression::None,
        Compression::Lzw,
        Compression::Deflate,
        Compression::PackBits,
    ];
    #[cfg(feature = "codec-zstd")]
    codecs.push(Compression::Zstd);
    for compression in codecs {
        for predictor in [false, true] {
            let opts = WriterOptions::new(6, 5, SampleType::U16)
                .compression(compression)
                .predictor(predictor)
                // 2 rows per strip over height 5: multi-strip with a short
                // last strip — the layout that once broke naive readers.
                .rows_per_strip(2);
            let bytes = write_stack(opts, std::slice::from_ref(&data));
            let (frames, order) = parse_frames(&bytes);
            assert_eq!(frames[0].strip_offsets.len(), 3, "{compression:?}");
            let decoded = reads::plane(
                &Frame::new(&bytes, &frames[0], order),
                Display::default(),
                0,
            )
            .unwrap();
            assert_eq!(
                &decoded[..],
                &pixels[..],
                "roundtrip failed for {compression:?}, predictor={predictor}"
            );
        }
    }
}

#[test]
fn packbits_handles_long_runs_and_literals() {
    // One row of 300 bytes: a >128-byte run (needs record splitting), then
    // varied literals, then a short run.
    let mut row = vec![7u8; 150];
    row.extend((0..140).map(|i| (i * 13 % 251) as u8));
    row.extend([9u8; 10]);
    let opts = WriterOptions::new(300, 1, SampleType::U8).compression(Compression::PackBits);
    let bytes = write_stack(opts, &[row.clone()]);
    let (frames, order) = parse_frames(&bytes);
    let decoded = reads::stored_frame(&Frame::new(&bytes, &frames[0], order), order).unwrap();
    assert_eq!(&decoded[..], &row[..]);
}

#[test]
fn chunky_rgb8_reads_back_per_plane() {
    // 2 pixels: (10,20,30), (40,50,60) — chunky RGB.
    let opts = WriterOptions::new(2, 1, SampleType::U8).samples_per_pixel(3);
    let bytes = write_stack(opts, &[vec![10, 20, 30, 40, 50, 60]]);
    let (frames, order) = parse_frames(&bytes);
    assert!(
        frames[0].is_rgb(),
        "spp=3 chunky must be tagged photometric=RGB"
    );
    assert_eq!(
        reads::plane(&Frame::new(&bytes, &frames[0], order), Stored(order), 0).unwrap(),
        vec![10, 40]
    );
    assert_eq!(
        reads::plane(&Frame::new(&bytes, &frames[0], order), Stored(order), 2).unwrap(),
        vec![30, 60]
    );
}

#[test]
fn f32_frames_roundtrip_bit_exact() {
    let pixels: Vec<f32> = vec![-0.5, 0.0, 1.25, 1e-7, 3.4e38, -2.5];
    let mut w = TiffWriter::new(
        Cursor::new(Vec::new()),
        WriterOptions::new(3, 2, SampleType::F32),
    )
    .unwrap();
    w.write_frame_f32(&pixels).unwrap();
    let bytes = w.finish().unwrap().into_inner();
    let (frames, order) = parse_frames(&bytes);
    assert_eq!(frames[0].sample_format, SampleFormat::Float);
    let decoded = reads::plane(&Frame::new(&bytes, &frames[0], order), File, 0).unwrap();
    assert_eq!(&decoded[..], &pixels[..]);
}

#[test]
fn signed_i16_maps_into_display_space_like_imagej() {
    // Written via the raw-bytes escape hatch; the reader offsets signed data
    // into unsigned display space (-72 -> 32696), matching ImageJ.
    let values: [i16; 4] = [-72, 0, 878, -32768];
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let opts = WriterOptions::new(2, 2, SampleType::I16);
    let bytes = write_stack(opts, &[data]);
    let (frames, order) = parse_frames(&bytes);
    assert_eq!(frames[0].sample_format, SampleFormat::SignedInt);
    let decoded = reads::plane(
        &Frame::new(&bytes, &frames[0], order),
        Display::default(),
        0,
    )
    .unwrap();
    assert_eq!(&decoded[..], &[32696, 32768, 33646, 0]);
}

#[test]
fn imagej_description_lands_on_first_ifd_only() {
    let opts = WriterOptions::new(2, 1, SampleType::U16).metadata(
        StackMetaWrite::new(2, 1)
            .mode(DisplayMode::Composite)
            .fps(12.5)
            .unit("um")
            .range(10.0, 200.0)
            .calibration(2.0, 0.5),
    );
    let frame = le_bytes_u16(&[1, 2]);
    let bytes = write_stack(opts, &[frame.clone(), frame.clone(), frame.clone(), frame]);

    let (order, flavor, first) = ifd::read_header(&bytes).unwrap();
    let ifd0 = ifd::read_ifd(&bytes, first as usize, order, flavor).unwrap();
    let desc_entry = ifd0
        .entries
        .iter()
        .find(|e| e.tag == 270)
        .expect("first IFD carries tag 270");
    let desc = desc_entry.as_ascii(&bytes, order).unwrap();
    for expected in [
        "ImageJ=",
        "images=4",
        "channels=2",
        "frames=2",
        "mode=composite",
        "unit=um",
        "fps=12.5",
        "min=10",
        "max=200",
        "cf=0",
        "c0=2",
        "c1=0.5",
    ] {
        assert!(
            desc.contains(expected),
            "description missing {expected:?}:\n{desc}"
        );
    }
    let ifd1 = ifd::read_ifd(&bytes, ifd0.next_offset as usize, order, flavor).unwrap();
    assert!(
        ifd1.entries.iter().all(|e| e.tag != 270),
        "later IFDs must not repeat the description"
    );
}

#[test]
fn predictor_covers_all_sample_widths_and_floats() {
    // 32-bit integers: Predictor 2 with 4-byte differencing (libtiff parity).
    let ints: [i32; 6] = [-1_000_000, -999_800, 0, 7, 2_000_000_000, 1_999_999_500];
    let data: Vec<u8> = ints.iter().flat_map(|v| v.to_le_bytes()).collect();
    let opts = WriterOptions::new(3, 2, SampleType::I32)
        .compression(Compression::Deflate)
        .predictor(true);
    let bytes = write_stack(opts, &[data]);
    let (frames, order) = parse_frames(&bytes);
    assert_eq!(frames[0].predictor, 2, "integer data gets predictor 2");
    let decoded = reads::plane(&Frame::new(&bytes, &frames[0], order), File, 0).unwrap();
    let expected: Vec<f32> = ints.iter().map(|&v| v as f32).collect();
    assert_eq!(&decoded[..], &expected[..]);

    // f32: Predictor 3 (TechNote 3 floating-point differencing), compressed
    // and uncompressed — uncompressed also proves the reader's zero-copy fast
    // path correctly steps aside for predictor-differenced data.
    let floats: Vec<f32> = (0..8).map(|i| -2.5 + i as f32 * 0.75).collect();
    let data: Vec<u8> = floats.iter().flat_map(|v| v.to_le_bytes()).collect();
    for compression in [Compression::None, Compression::Deflate] {
        let opts = WriterOptions::new(4, 2, SampleType::F32)
            .compression(compression)
            .predictor(true);
        let bytes = write_stack(opts, std::slice::from_ref(&data));
        let (frames, order) = parse_frames(&bytes);
        assert_eq!(frames[0].predictor, 3, "float data gets predictor 3");
        let decoded = reads::plane(&Frame::new(&bytes, &frames[0], order), File, 0).unwrap();
        assert_eq!(&decoded[..], &floats[..], "{compression:?}");
    }

    // Predictor without compression on u16: the zero-copy borrow must step
    // aside and undo the differencing.
    let pixels: Vec<u16> = vec![100, 105, 90, 200, 1000, 999];
    let opts = WriterOptions::new(3, 2, SampleType::U16).predictor(true);
    let bytes = write_stack(opts, &[le_bytes_u16(&pixels)]);
    let (frames, order) = parse_frames(&bytes);
    let decoded = reads::plane(
        &Frame::new(&bytes, &frames[0], order),
        Display::default(),
        0,
    )
    .unwrap();
    assert_eq!(&decoded[..], &pixels[..]);

    // Chunky RGB16 + predictor + LZW: differencing must stride by
    // samples-per-pixel so each color plane differences independently.
    let rgb: Vec<u16> = vec![1000, 2000, 3000, 1010, 1990, 3020, 990, 2020, 2980];
    let opts = WriterOptions::new(3, 1, SampleType::U16)
        .samples_per_pixel(3)
        .compression(Compression::Lzw)
        .predictor(true);
    let bytes = write_stack(opts, &[le_bytes_u16(&rgb)]);
    let (frames, order) = parse_frames(&bytes);
    let red = reads::plane(
        &Frame::new(&bytes, &frames[0], order),
        Display::default(),
        0,
    )
    .unwrap();
    assert_eq!(red, vec![1000, 1010, 990]);
    let blue = reads::plane(
        &Frame::new(&bytes, &frames[0], order),
        Display::default(),
        2,
    )
    .unwrap();
    assert_eq!(blue, vec![3000, 3020, 2980]);
    // The batched planes reader fuses the predictor undo into its gather —
    // it must agree exactly with the unfused per-plane reads.
    let planes = reads::all(&Frame::new(&bytes, &frames[0], order), Display::default()).unwrap();
    for (p, _plane) in planes.iter().enumerate().take(3) {
        assert_eq!(
            planes[p],
            reads::plane(
                &Frame::new(&bytes, &frames[0], order),
                Display::default(),
                p
            )
            .unwrap(),
            "fused vs unfused predictor-2 plane {p}"
        );
    }

    // Same fusion check for raw 8-bit RGB planes.
    let rgb8: Vec<u8> = vec![10, 20, 30, 14, 18, 33, 9, 22, 28];
    let opts = WriterOptions::new(3, 1, SampleType::U8)
        .samples_per_pixel(3)
        .compression(Compression::Deflate)
        .predictor(true);
    let bytes = write_stack(opts, &[rgb8]);
    let (frames, order) = parse_frames(&bytes);
    let planes = reads::all(&Frame::new(&bytes, &frames[0], order), Stored(order)).unwrap();
    assert_eq!(planes[0], vec![10, 14, 9]);
    for (p, _plane) in planes.iter().enumerate().take(3) {
        assert_eq!(
            planes[p],
            reads::plane(&Frame::new(&bytes, &frames[0], order), Stored(order), p).unwrap(),
            "fused vs unfused 8-bit predictor-2 plane {p}"
        );
    }
}

#[test]
fn f64_frames_downcast_to_f32() {
    // Values chosen to prove a genuine f64->f32 downcast: 0.1 and 1/3 aren't
    // exactly f32-representable, 1e300 overflows f32 to +inf, and 1e-300
    // underflows to 0. The reader exposes 64-bit data through the same f32 GPU
    // path as 32-bit float, so the decode is exactly `v as f32`.
    let pixels: Vec<f64> = vec![0.1, 1.0 / 3.0, 1e300, -1e-300, 2.5, -7.25];
    let mut w = TiffWriter::new(
        Cursor::new(Vec::new()),
        WriterOptions::new(3, 2, SampleType::F64),
    )
    .unwrap();
    w.write_frame_f64(&pixels).unwrap();
    let bytes = w.finish().unwrap().into_inner();
    let (frames, order) = parse_frames(&bytes);
    assert_eq!(frames[0].bits_per_sample, 64);
    assert_eq!(frames[0].sample_format, SampleFormat::Float);
    let decoded = reads::plane(&Frame::new(&bytes, &frames[0], order), File, 0).unwrap();
    let expected: Vec<f32> = pixels.iter().map(|&v| v as f32).collect();
    assert_eq!(&decoded[..], &expected[..]);
}

#[test]
fn u64_i64_rescale_into_display_space() {
    // 64-bit integers take the same u16-rescale path as 32-bit ints: auto-range
    // to the frame's own min/max onto 0..65535. Endpoints map to 0 and 65535;
    // a mid value maps by linear interpolation (rounded).
    let unsigned: [u64; 4] = [0, 250, 500, 1000];
    let data: Vec<u8> = unsigned.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bytes = write_stack(WriterOptions::new(4, 1, SampleType::U64), &[data]);
    let (frames, order) = parse_frames(&bytes);
    assert_eq!(frames[0].bits_per_sample, 64);
    assert_eq!(frames[0].sample_format, SampleFormat::UnsignedInt);
    let decoded = reads::plane(
        &Frame::new(&bytes, &frames[0], order),
        Display::default(),
        0,
    )
    .unwrap();
    // 250/1000 -> 16384, 500/1000 -> 32768 (round-half-up), 1000 -> 65535.
    assert_eq!(&decoded[..], &[0, 16384, 32768, 65535]);

    // Signed 64-bit: values span negatives; the same auto-range applies.
    let signed: [i64; 4] = [-2_000_000_000_000, -1_000_000_000_000, 0, 2_000_000_000_000];
    let data: Vec<u8> = signed.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bytes = write_stack(WriterOptions::new(4, 1, SampleType::I64), &[data]);
    let (frames, order) = parse_frames(&bytes);
    assert_eq!(frames[0].sample_format, SampleFormat::SignedInt);
    let decoded = reads::plane(
        &Frame::new(&bytes, &frames[0], order),
        Display::default(),
        0,
    )
    .unwrap();
    // Range is [-2e12, 2e12] (span 4e12): -1e12 -> 0.25 -> 16384, 0 -> 0.5 -> 32768.
    assert_eq!(&decoded[..], &[0, 16384, 32768, 65535]);
}

#[test]
fn predictor_roundtrips_64bit_int_and_float() {
    // 64-bit integer: Predictor 2 with 8-byte differencing, compressed. Reading
    // back as f32 proves the bytes round-tripped exactly (any predictor slip
    // would change the i64 value, hence its f32 cast). Values stay under 2^24 so
    // `i64 as f32` is lossless and the assert is exact.
    let ints: [i64; 6] = [-1000, -800, 0, 7, 16_000_000, 15_999_500];
    let data: Vec<u8> = ints.iter().flat_map(|v| v.to_le_bytes()).collect();
    let opts = WriterOptions::new(3, 2, SampleType::I64)
        .compression(Compression::Deflate)
        .predictor(true);
    let bytes = write_stack(opts, &[data]);
    let (frames, order) = parse_frames(&bytes);
    assert_eq!(
        frames[0].predictor, 2,
        "64-bit integer data gets predictor 2"
    );
    let decoded = reads::plane(&Frame::new(&bytes, &frames[0], order), File, 0).unwrap();
    let expected: Vec<f32> = ints.iter().map(|&v| v as f32).collect();
    assert_eq!(&decoded[..], &expected[..]);

    // 64-bit float: Predictor 3 (TechNote 3), compressed and uncompressed.
    // Multiples of 0.25 downcast to f32 losslessly, so a byte-plane slip in the
    // width-generic float predictor would show up exactly.
    let floats: Vec<f64> = (0..8).map(|i| -3.0 + i as f64 * 0.75).collect();
    let data: Vec<u8> = floats.iter().flat_map(|v| v.to_le_bytes()).collect();
    for compression in [Compression::None, Compression::Deflate] {
        let opts = WriterOptions::new(4, 2, SampleType::F64)
            .compression(compression)
            .predictor(true);
        let bytes = write_stack(opts, std::slice::from_ref(&data));
        let (frames, order) = parse_frames(&bytes);
        assert_eq!(frames[0].predictor, 3, "64-bit float data gets predictor 3");
        let decoded = reads::plane(&Frame::new(&bytes, &frames[0], order), File, 0).unwrap();
        let expected: Vec<f32> = floats.iter().map(|&v| v as f32).collect();
        assert_eq!(&decoded[..], &expected[..], "{compression:?}");
    }
}

#[test]
fn unknown_predictor_errors_instead_of_garbage() {
    // A frame claiming predictor 9: the reader must refuse, not decode wrong.
    let pixels: Vec<u16> = vec![1, 2, 3, 4];
    let bytes = write_stack(
        WriterOptions::new(2, 2, SampleType::U16),
        &[le_bytes_u16(&pixels)],
    );
    let (mut frames, order) = parse_frames(&bytes);
    frames[0].predictor = 9;
    assert!(reads::plane(
        &Frame::new(&bytes, &frames[0], order),
        Display::default(),
        0
    )
    .is_err());
}

#[test]
fn description_carries_spacing_loop_and_extra_keys() {
    let opts = WriterOptions::new(1, 1, SampleType::U8).metadata(
        StackMetaWrite::new(1, 2)
            .spacing(1.5)
            .loop_playback(true)
            .extra("vunit", "V")
            .extra("tunit", "s"),
    );
    let bytes = write_stack(opts, &[vec![0], vec![1]]);
    let (order, flavor, first) = ifd::read_header(&bytes).unwrap();
    let ifd0 = ifd::read_ifd(&bytes, first as usize, order, flavor).unwrap();
    let desc = ifd0
        .entries
        .iter()
        .find(|e| e.tag == 270)
        .unwrap()
        .as_ascii(&bytes, order)
        .unwrap();
    for expected in ["spacing=1.5", "loop=true", "vunit=V", "tunit=s", "slices=2"] {
        assert!(
            desc.contains(expected),
            "description missing {expected:?}:\n{desc}"
        );
    }
}

#[test]
fn classic_stays_classic_and_forced_bigtiff_roundtrips() {
    let pixels: Vec<u16> = (0..12).map(|v| v * 900).collect();

    // Default small file: classic header (magic 42), 8 zero pad bytes after
    // it (data starts at 16 under both flavors), and normal decode.
    let bytes = write_stack(
        WriterOptions::new(4, 3, SampleType::U16),
        &[le_bytes_u16(&pixels)],
    );
    let (order, flavor, _) = ifd::read_header(&bytes).unwrap();
    assert_eq!(order.u16(&bytes[2..4]), 42);
    assert_eq!(flavor, crate::ifd::TiffFlavor::Classic);
    assert_eq!(
        &bytes[8..16],
        &[0u8; 8],
        "classic keeps the reserved bytes as legal padding"
    );

    // Forced BigTIFF: magic 43, 8-byte offsets, LONG8 strip locations — and
    // the same pixels decode back through the flavor-aware parser.
    let opts = WriterOptions::new(4, 3, SampleType::U16).bigtiff(true);
    let bytes = write_stack(opts, &[le_bytes_u16(&pixels), le_bytes_u16(&pixels)]);
    let (order, flavor, _) = ifd::read_header(&bytes).unwrap();
    assert_eq!(order.u16(&bytes[2..4]), 43);
    assert_eq!(flavor, crate::ifd::TiffFlavor::Big);
    let (frames, order) = parse_frames(&bytes);
    assert_eq!(frames.len(), 2);
    for f in &frames {
        let decoded = reads::plane(&Frame::new(&bytes, f, order), Display::default(), 0).unwrap();
        assert_eq!(&decoded[..], &pixels[..]);
    }

    // BigTIFF works with the whole codec/predictor machinery too.
    let opts = WriterOptions::new(4, 3, SampleType::U16)
        .bigtiff(true)
        .compression(Compression::Deflate)
        .predictor(true);
    let bytes = write_stack(opts, &[le_bytes_u16(&pixels)]);
    let (frames, order) = parse_frames(&bytes);
    let decoded = reads::plane(
        &Frame::new(&bytes, &frames[0], order),
        Display::default(),
        0,
    )
    .unwrap();
    assert_eq!(&decoded[..], &pixels[..]);
}

#[test]
fn compression_level_knob_roundtrips() {
    let pixels: Vec<u16> = (0..8 * 4).map(|i| (i as u16 * 37) % 500).collect();
    let data = le_bytes_u16(&pixels);
    #[cfg_attr(not(feature = "codec-zstd"), allow(unused_mut))]
    let mut cases = vec![(Compression::Deflate, 1), (Compression::Deflate, 9)];
    #[cfg(feature = "codec-zstd")]
    cases.extend([(Compression::Zstd, 1), (Compression::Zstd, 19)]);
    for (compression, level) in cases {
        let opts = WriterOptions::new(8, 4, SampleType::U16)
            .compression(compression)
            .compression_level(level);
        let bytes = write_stack(opts, std::slice::from_ref(&data));
        let (frames, order) = parse_frames(&bytes);
        let decoded = reads::plane(
            &Frame::new(&bytes, &frames[0], order),
            Display::default(),
            0,
        )
        .unwrap();
        assert_eq!(&decoded[..], &pixels[..], "{compression:?} level {level}");
    }
}

#[test]
fn four_sample_chunky_declares_extra_samples() {
    // 2 pixels x 4 samples (e.g. RGBA-shaped): photometric stays RGB and the
    // 4th sample must be declared in ExtraSamples (tag 338) per TIFF6.
    let data: Vec<u8> = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let opts = WriterOptions::new(2, 1, SampleType::U8).samples_per_pixel(4);
    let bytes = write_stack(opts, &[data]);

    let (order, flavor, first) = ifd::read_header(&bytes).unwrap();
    let ifd0 = ifd::read_ifd(&bytes, first as usize, order, flavor).unwrap();
    let extra = ifd0
        .entries
        .iter()
        .find(|e| e.tag == 338)
        .expect("ExtraSamples tag present");
    assert_eq!(
        extra.as_u32_array(&bytes, order).unwrap(),
        vec![0],
        "one unspecified extra sample"
    );

    // And the 4th plane still reads back.
    let (frames, order) = parse_frames(&bytes);
    assert_eq!(
        reads::plane(&Frame::new(&bytes, &frames[0], order), Stored(order), 3).unwrap(),
        vec![4, 8]
    );
}

#[test]
fn rejects_nul_and_newline_in_metadata_strings() {
    // NUL in a verbatim description would truncate on read-back.
    assert!(TiffWriter::new(
        Cursor::new(Vec::new()),
        WriterOptions::new(1, 1, SampleType::U8).description("bad\0text")
    )
    .is_err());
    // Newline in the ImageJ unit would corrupt the key=value lines.
    assert!(TiffWriter::new(
        Cursor::new(Vec::new()),
        WriterOptions::new(1, 1, SampleType::U8).metadata(StackMetaWrite::new(1, 1).unit("u\nm"))
    )
    .is_err());
    // '=' in an extra key would parse back as the wrong key.
    assert!(TiffWriter::new(
        Cursor::new(Vec::new()),
        WriterOptions::new(1, 1, SampleType::U8)
            .metadata(StackMetaWrite::new(1, 1).extra("a=b", "c"))
    )
    .is_err());
}

#[test]
fn rejects_invalid_configurations_and_data() {
    // Wrong frame length.
    let mut w = TiffWriter::new(
        Cursor::new(Vec::new()),
        WriterOptions::new(4, 4, SampleType::U16),
    )
    .unwrap();
    assert!(w.write_frame_bytes(&[0u8; 3]).is_err());
    // Typed method on the wrong sample type.
    assert!(w.write_frame_u8(&[0u8; 32]).is_err());
    // Unknown compression code.
    assert!(TiffWriter::new(
        Cursor::new(Vec::new()),
        WriterOptions::new(2, 2, SampleType::U8).compression(Compression::Other(7))
    )
    .is_err());
    // metadata + description both set.
    assert!(TiffWriter::new(
        Cursor::new(Vec::new()),
        WriterOptions::new(2, 2, SampleType::U8)
            .metadata(StackMetaWrite::new(1, 1))
            .description("x")
    )
    .is_err());
    // Zero frames.
    let w = TiffWriter::new(
        Cursor::new(Vec::new()),
        WriterOptions::new(2, 2, SampleType::U8),
    )
    .unwrap();
    assert!(w.finish().is_err());
    // Plane count not divisible by channels x slices.
    let mut w = TiffWriter::new(
        Cursor::new(Vec::new()),
        WriterOptions::new(1, 1, SampleType::U8).metadata(StackMetaWrite::new(2, 1)),
    )
    .unwrap();
    w.write_frame_u8(&[1]).unwrap();
    w.write_frame_u8(&[2]).unwrap();
    w.write_frame_u8(&[3]).unwrap();
    assert!(w.finish().is_err(), "3 planes into 2 channels must fail");
}

/// A frame whose size in bytes does not fit in memory is refused when the
/// writer is made. Unchecked, the multiplication wrapped in a release build to
/// a small size, every frame of that size was accepted, and the file left
/// behind was one the reader refuses.
#[test]
fn a_frame_too_large_to_address_is_refused() {
    for (w, h, spp, ty) in [
        (u32::MAX, u32::MAX, 1, SampleType::F64),
        // 968973220 * 384773 * 49477 is 2^64 + 4: wraps to four bytes.
        (968_973_220, 384_773, 49_477, SampleType::U8),
    ] {
        let options = WriterOptions::new(w, h, ty).samples_per_pixel(spp);
        let made = TiffWriter::new(Cursor::new(Vec::new()), options);
        let err = made.err().expect("refused").to_string();
        assert!(err.contains("overflows"), "{err}");
    }
}

/// An IJMetadata tag pair as read: the byte counts (50838) and the blob (50839).
type IjMetadataTags = (Vec<u32>, Vec<u8>);

/// The raw IJMetadata pair of the first IFD, and whether any later IFD carries
/// either tag.
fn ij_metadata_tags(bytes: &[u8]) -> (Option<IjMetadataTags>, bool) {
    let (order, flavor, first) = ifd::read_header(bytes).unwrap();
    let ifd0 = ifd::read_ifd(bytes, first as usize, order, flavor).unwrap();
    let find = |tag: u16| ifd0.entries.iter().find(|e| e.tag == tag);
    let pair = find(50838).zip(find(50839)).map(|(counts, blob)| {
        (
            counts.as_u32_array(bytes, order).unwrap(),
            blob.owned_bytes(bytes, order).unwrap(),
        )
    });
    let mut later = false;
    let mut next = ifd0.next_offset;
    while next != 0 {
        let parsed = ifd::read_ifd(bytes, next as usize, order, flavor).unwrap();
        later |= parsed
            .entries
            .iter()
            .any(|e| e.tag == 50838 || e.tag == 50839);
        next = parsed.next_offset;
    }
    (pair, later)
}

/// An overlay set on the metadata reaches the file: one `over` entry per ROI
/// with points, after the LUTs, on the first IFD only — and the file still
/// opens with its LUTs.
#[test]
fn an_overlay_is_written_into_the_first_ifds_ij_metadata() {
    use crate::metadata::roi::{PointRoi, RoiPoint};
    let mut magenta = [[0u8; 3]; 256];
    for (i, px) in magenta.iter_mut().enumerate() {
        *px = [i as u8, 0, i as u8];
    }
    let points = vec![
        RoiPoint {
            x: 0.5,
            y: 0.5,
            position: 1,
        },
        RoiPoint {
            x: 1.5,
            y: 0.5,
            position: 3,
        },
    ];
    let rois = vec![
        PointRoi {
            hyperstack_position: [0; 3],
            name: "Group 1".into(),
            color: [0xe4, 0x1a, 0x1c],
            points,
        },
        // No points: nothing ImageJ could show, so nothing written.
        PointRoi {
            hyperstack_position: [0; 3],
            name: "Group 2".into(),
            color: [0x37, 0x7e, 0xb8],
            points: vec![],
        },
    ];
    let encoded = rois[0].to_imagej_bytes();
    let opts = WriterOptions::new(2, 1, SampleType::U16).metadata(
        StackMetaWrite::new(1, 1)
            .channel_lut(magenta)
            .overlay(rois.clone()),
    );
    let frame = le_bytes_u16(&[1, 2]);
    let bytes = write_stack(opts, &[frame.clone(), frame.clone(), frame]);

    let (pair, later) = ij_metadata_tags(&bytes);
    let (counts, blob) = pair.expect("the first IFD carries the IJMetadata pair");
    assert!(!later, "only the first IFD carries it");
    assert_eq!(counts, vec![20, 768, encoded.len() as u32]);
    assert_eq!(&blob[..4], b"JIJI");
    assert_eq!(&blob[4..12], b"stul\x01\0\0\0");
    assert_eq!(&blob[12..20], b"revo\x01\0\0\0");
    assert_eq!(&blob[20 + 768..], &encoded[..]);

    let stack = crate::TiffStack::from_bytes(bytes).unwrap();
    assert!(stack.meta.has_explicit_luts, "the LUT still reads back");
    assert_eq!(stack.meta.channel_display[0].lut[255], [255, 0, 255]);
    // And so does the overlay, the empty ROI that was never written aside.
    assert_eq!(stack.meta.overlay, vec![rois[0].clone()]);
}

/// No overlay and no LUT: no block at all, as before.
#[test]
fn no_overlay_and_no_luts_writes_no_ij_metadata() {
    let opts = WriterOptions::new(2, 1, SampleType::U16).metadata(StackMetaWrite::new(1, 1));
    let bytes = write_stack(opts, &[le_bytes_u16(&[1, 2])]);
    assert!(ij_metadata_tags(&bytes).0.is_none());
}

/// The overlay is an ImageJ thing: written as OME, the file has no block.
#[test]
fn an_ome_file_carries_no_overlay() {
    use crate::metadata::roi::{PointRoi, RoiPoint};
    let roi = PointRoi {
        hyperstack_position: [0; 3],
        name: "G".into(),
        color: [1, 2, 3],
        points: vec![RoiPoint {
            x: 0.5,
            y: 0.5,
            position: 0,
        }],
    };
    let opts = WriterOptions::new(2, 1, SampleType::U16)
        .metadata(StackMetaWrite::new(1, 1).overlay([roi]))
        .metadata_format(MetadataFormat::Ome);
    let bytes = write_stack(opts, &[le_bytes_u16(&[1, 2])]);
    assert!(ij_metadata_tags(&bytes).0.is_none());
    let stack = crate::TiffStack::from_bytes(bytes).unwrap();
    assert!(stack.meta.overlay.is_empty());
}

/// Metadata set after the frames is the metadata the file has: nothing of it
/// is written before `finish`, so a stream that only learns its colours or
/// calibration part-way can still say so.
#[test]
fn metadata_set_after_the_frames_is_what_the_file_says() {
    let mut magenta = [[0u8; 3]; 256];
    for (i, px) in magenta.iter_mut().enumerate() {
        *px = [i as u8, 0, i as u8];
    }
    let opts = WriterOptions::new(2, 1, SampleType::U16).description("placeholder");
    let mut w = TiffWriter::new(Cursor::new(Vec::new()), opts).unwrap();
    let frame = le_bytes_u16(&[1, 2]);
    w.write_frame_bytes(&frame).unwrap();
    w.write_frame_bytes(&frame).unwrap();
    // Checked as at construction.
    assert!(w
        .set_metadata(StackMetaWrite::new(1, 1).unit("a\nb"))
        .is_err());
    w.set_metadata(
        StackMetaWrite::new(1, 1)
            .unit("micron")
            .pixel_size(0.5, 0.25)
            .channel_lut(magenta),
    )
    .unwrap();
    let bytes = w.finish().unwrap().into_inner();
    let stack = crate::TiffStack::from_bytes(bytes).unwrap();
    assert_eq!(stack.frames.len(), 2);
    assert!(stack.meta.has_explicit_luts, "the late LUT is in the file");
    assert_eq!(stack.meta.channel_display[0].lut[255], [255, 0, 255]);
    assert_eq!(stack.meta.unit.as_deref(), Some("micron"));
    assert_eq!(stack.meta.pixel_width, Some(0.5));
    assert_eq!(stack.meta.pixel_height, Some(0.25));
    assert_ne!(stack.description.as_deref(), Some("placeholder"));

    // And the other way: structured metadata replaced by verbatim text.
    let opts = WriterOptions::new(2, 1, SampleType::U16).metadata(StackMetaWrite::new(1, 1));
    let mut w = TiffWriter::new(Cursor::new(Vec::new()), opts).unwrap();
    w.write_frame_bytes(&frame).unwrap();
    assert!(w.set_description("a\0b").is_err());
    w.set_description("said late").unwrap();
    let stack = crate::TiffStack::from_bytes(w.finish().unwrap().into_inner()).unwrap();
    assert_eq!(stack.description.as_deref(), Some("said late"));
}

/// The bit rule for which integers a double is, held to 128-bit arithmetic,
/// where neither the cast there nor the cast back can saturate.
#[test]
fn exact_in_f64_is_the_round_trip_in_wider_arithmetic() {
    let exact = |v: u64| (v as f64) as u128 == u128::from(v);
    let mut values = vec![0, u64::MAX, i64::MAX as u64];
    for shift in 0..64 {
        // Around every power of two, and 53 and 54 bits wide below it.
        let top = 1u64 << shift;
        for near in 0..70 {
            values.extend([top.wrapping_sub(near), top.wrapping_add(near)]);
        }
        for low in 45..64 {
            values.push(top | (top >> low.min(shift)));
        }
    }
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for i in 0..20_000 {
        x = x.wrapping_mul(0x2545_f491_4f6c_dd1d) ^ (x >> 29);
        values.push(x >> (i % 64) << (i / 64 % 64));
    }
    let (mut yes, mut no) = (0, 0);
    for v in values {
        assert_eq!(exact_in_f64(v), exact(v), "{v:#x}");
        *(if exact(v) { &mut yes } else { &mut no }) += 1;
    }
    assert!(yes > 1000 && no > 1000, "{yes} exact, {no} not");
    // What the cast there and back says of the ends, and why it is not asked.
    assert_eq!(u64::MAX as f64 as u64, u64::MAX);
    assert_eq!(i64::MAX as f64 as i64, i64::MAX);
    assert!(!exact_in_f64(u64::MAX) && !exact_in_f64(i64::MAX as u64));
    assert!(exact_in_f64(i64::MIN.unsigned_abs()));
}
