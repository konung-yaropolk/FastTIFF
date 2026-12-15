use super::*;
use crate::index::Strips;
use crate::test_reads as reads;
use crate::units::{Display, File, Stored};
use crate::{DecodeScratch, Frame};

#[test]
fn packbits_literal_run() {
    // n=2 (literal run of 3 bytes) then n=-2 (repeat next byte 3 times)
    let input = [2u8, 0xAA, 0xBB, 0xCC, (-2i8) as u8, 0xFF];
    let out = packbits_decode(&input, 6);
    assert_eq!(out, vec![0xAA, 0xBB, 0xCC, 0xFF, 0xFF, 0xFF]);
}

#[test]
fn packbits_noop_byte_is_skipped() {
    let input = [0u8, 0x42, (-128i8) as u8, 0u8, 0x99];
    let out = packbits_decode(&input, 3);
    // first record: literal run of 1 byte (0x42)
    // second record: -128 is a documented no-op, skipped entirely
    // third record: literal run of 1 byte (0x99)
    assert_eq!(out, vec![0x42, 0x99]);
}

fn make_frame(width: u32, height: u32, predictor: u16) -> FrameInfo {
    FrameInfo {
        width,
        height,
        bits_per_sample: 16,
        samples_per_pixel: 1,
        sample_format: crate::index::SampleFormat::UnsignedInt,
        compression: Compression::None,
        predictor,
        photometric: 1,
        planar_config: 1,
        tile_size: None,
        ink_set: 1,
        strip_offsets: vec![0].into(),
        strip_byte_counts: vec![(width * height * 2) as u64].into(),
        rows_per_strip: height,
    }
}

#[test]
fn predictor_undo_le_roundtrip() {
    // Two rows of 4 pixels each. Original values:
    let original: [u16; 8] = [100, 105, 90, 200, 1000, 999, 999, 1005];
    let frame = make_frame(4, 2, 2);

    // Encode (horizontal differencing) to build the "compressed" input.
    let mut differenced = [0u16; 8];
    for row in 0..2 {
        let base = row * 4;
        differenced[base] = original[base];
        for i in 1..4 {
            differenced[base + i] = original[base + i].wrapping_sub(original[base + i - 1]);
        }
    }
    let mut bytes = Vec::new();
    for v in differenced {
        bytes.extend_from_slice(&v.to_le_bytes());
    }

    let restored = undo_predictor(bytes, &frame, 2, ByteOrder::Little).unwrap();
    let mut out = [0u16; 8];
    for (i, chunk) in restored.as_chunks::<2>().0.iter().enumerate() {
        out[i] = ByteOrder::Little.u16(chunk);
    }
    assert_eq!(out, original);
}

#[test]
fn predictor_undo_be_roundtrip() {
    // Same as above but file byte order is big-endian — this is exactly
    // the bug that was caught and fixed: undo must read/write in the
    // file's declared order, not native order.
    let original: [u16; 4] = [5000, 5010, 4990, 5200];
    let frame = make_frame(4, 1, 2);

    let mut differenced = [0u16; 4];
    differenced[0] = original[0];
    for i in 1..4 {
        differenced[i] = original[i].wrapping_sub(original[i - 1]);
    }
    let mut bytes = Vec::new();
    for v in differenced {
        bytes.extend_from_slice(&v.to_be_bytes());
    }

    let restored = undo_predictor(bytes, &frame, 2, ByteOrder::Big).unwrap();
    let mut out = [0u16; 4];
    for (i, chunk) in restored.as_chunks::<2>().0.iter().enumerate() {
        out[i] = ByteOrder::Big.u16(chunk);
    }
    assert_eq!(out, original);
}

#[test]
fn minmax_f32_handles_normal_nan_and_constant_data() {
    assert_eq!(minmax_f32(&[1.5, -2.0, 3.25, f32::NAN]), (-2.0, 3.25));
    assert_eq!(minmax_f32(&[]), (0.0, 1.0));
    assert_eq!(minmax_f32(&[f32::NAN, f32::NAN]), (0.0, 1.0));
    assert_eq!(minmax_f32(&[4.0, 4.0, 4.0]), (0.0, 1.0)); // constant -- no usable span
}

fn float_frame(width: u32, height: u32) -> FrameInfo {
    FrameInfo {
        width,
        height,
        bits_per_sample: 32,
        samples_per_pixel: 1,
        sample_format: SampleFormat::Float,
        compression: Compression::None,
        predictor: 1,
        photometric: 1,
        planar_config: 1,
        tile_size: None,
        ink_set: 1,
        strip_offsets: vec![0].into(),
        strip_byte_counts: vec![(width * height * 4) as u64].into(),
        rows_per_strip: height,
    }
}

#[test]
fn float_data_rescales_like_imagej_auto_contrast() {
    // Not 0..65535-shaped at all -- a realistic ratiometric range.
    let values: [f32; 4] = [-0.5, 0.0, 1.0, 2.5];
    let mut file = Vec::new();
    for v in values {
        file.extend_from_slice(&v.to_le_bytes());
    }
    let frame = float_frame(2, 2);

    // float_range = None -> auto-ranges to this frame's own min/max,
    // same as ImageJ auto-contrasting a float image to its own data.
    let pixels = reads::plane(
        &Frame::new(&file, &frame, ByteOrder::Little),
        Display::default(),
        0,
    )
    .unwrap();
    assert_eq!(pixels[0], 0, "min value should map to 0");
    assert_eq!(pixels[3], 65535, "max value should map to 65535");
    // 0.0 is 1/6 of the way from -0.5 to 2.5.
    let expected_mid = (65535.0_f64 * (1.0 / 6.0)).round() as u16;
    assert!(
        pixels[1].abs_diff(expected_mid) <= 1,
        "got {}, expected close to {expected_mid}",
        pixels[1]
    );
}

#[test]
fn float_data_respects_an_explicit_range() {
    // A fixed display range, e.g. one established from the first frame
    // and reused for every subsequent frame in the same channel so
    // contrast doesn't jump around as you scrub.
    let values: [f32; 2] = [0.0, 10.0];
    let mut file = Vec::new();
    for v in values {
        file.extend_from_slice(&v.to_le_bytes());
    }
    let frame = float_frame(2, 1);

    let pixels = reads::plane(
        &Frame::new(&file, &frame, ByteOrder::Little),
        Display {
            range: Some((0.0, 100.0)),
        },
        0,
    )
    .unwrap();
    assert_eq!(pixels[0], 0);
    // 10.0 out of a 0..100 range is exactly 10%.
    let expected = (65535.0_f64 * 0.10).round() as u16;
    assert!(pixels[1].abs_diff(expected) <= 1);
}

#[test]
fn rgb8_deinterleaves_into_color_planes() {
    // Two pixels, chunky RGB8: pixel0 = (10,20,30), pixel1 = (40,50,60).
    let mut frame = make_frame(2, 1, 1);
    frame.bits_per_sample = 8;
    frame.samples_per_pixel = 3;
    frame.photometric = 2;
    frame.strip_byte_counts = vec![6].into();
    let file: Vec<u8> = vec![10, 20, 30, 40, 50, 60];

    let up = |b: u8| ((b as u16) << 8) | b as u16;
    let red = reads::plane(
        &Frame::new(&file, &frame, ByteOrder::Little),
        Display::default(),
        0,
    )
    .unwrap();
    let green = reads::plane(
        &Frame::new(&file, &frame, ByteOrder::Little),
        Display::default(),
        1,
    )
    .unwrap();
    let blue = reads::plane(
        &Frame::new(&file, &frame, ByteOrder::Little),
        Display::default(),
        2,
    )
    .unwrap();
    assert_eq!(red, vec![up(10), up(40)]);
    assert_eq!(green, vec![up(20), up(50)]);
    assert_eq!(blue, vec![up(30), up(60)]);
}

#[test]
fn rgb8_plane_u8_keeps_raw_bytes() {
    // Same chunky RGB8 as `rgb8_deinterleaves_into_color_planes`, but the u8
    // plane reader returns the bytes un-widened — the R8Uint upload path.
    let mut frame = make_frame(2, 1, 1);
    frame.bits_per_sample = 8;
    frame.samples_per_pixel = 3;
    frame.photometric = 2;
    frame.strip_byte_counts = vec![6].into();
    let file: Vec<u8> = vec![10, 20, 30, 40, 50, 60];

    let red = reads::plane(
        &Frame::new(&file, &frame, ByteOrder::Little),
        Stored(ByteOrder::Little),
        0,
    )
    .unwrap();
    let green = reads::plane(
        &Frame::new(&file, &frame, ByteOrder::Little),
        Stored(ByteOrder::Little),
        1,
    )
    .unwrap();
    let blue = reads::plane(
        &Frame::new(&file, &frame, ByteOrder::Little),
        Stored(ByteOrder::Little),
        2,
    )
    .unwrap();
    assert_eq!(red, vec![10, 40]);
    assert_eq!(green, vec![20, 50]);
    assert_eq!(blue, vec![30, 60]);
}

#[test]
fn unsigned_int32_rescales_into_texture_range() {
    // 32-bit unsigned integers must be rescaled (not reinterpreted as
    // float). With an explicit range the mapping is linear into 0..65535.
    let mut frame = make_frame(2, 1, 1);
    frame.bits_per_sample = 32;
    frame.sample_format = SampleFormat::UnsignedInt;
    frame.strip_byte_counts = vec![8].into();
    let values: [u32; 2] = [0, 1000];
    let mut file = Vec::new();
    for v in values {
        file.extend_from_slice(&v.to_le_bytes());
    }
    let pixels = reads::plane(
        &Frame::new(&file, &frame, ByteOrder::Little),
        Display {
            range: Some((0.0, 1000.0)),
        },
        0,
    )
    .unwrap();
    assert_eq!(pixels[0], 0);
    assert_eq!(pixels[1], 65535);
}

#[test]
fn signed_int16_is_offset_into_unsigned_display_space() {
    // ImageJ stores signed-16 images and windows them in unsigned+32768
    // space. A signed -72 must decode to 32696, signed 0 to 32768, etc. —
    // so a signed file lines up with the equivalent unsigned+calibration
    // file (and the same min=/max= window applies to both).
    let mut frame = make_frame(2, 2, 1);
    frame.sample_format = SampleFormat::SignedInt;
    let values: [i16; 4] = [-72, 0, 878, -32768];
    let mut file = Vec::new();
    for v in values {
        file.extend_from_slice(&v.to_le_bytes());
    }
    let pixels = reads::plane(
        &Frame::new(&file, &frame, ByteOrder::Little),
        Display::default(),
        0,
    )
    .unwrap();
    assert_eq!(&*pixels, &[32696u16, 32768, 33646, 0]);
}

#[test]
fn value_range_matches_actual_data() {
    let values: [f32; 3] = [-3.0, 0.5, 7.0];
    let mut file = Vec::new();
    for v in values {
        file.extend_from_slice(&v.to_le_bytes());
    }
    let frame = float_frame(3, 1);
    let range = Frame::new(&file, &frame, ByteOrder::Little)
        .value_range(&mut DecodeScratch::new())
        .unwrap();
    assert_eq!(range, Some((-3.0, 7.0)));
}

/// The values as they are, so a frame of one value can be told from one
/// that spans `0..=1`; and nothing for a frame with no finite value.
#[test]
fn value_range_is_the_values_of_a_constant_frame_and_none_without_any() {
    let range = |values: [f32; 3]| {
        let file: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Frame::new(&file, &float_frame(3, 1), ByteOrder::Little)
            .value_range(&mut DecodeScratch::new())
            .unwrap()
    };
    assert_eq!(range([2.5, 2.5, f32::NAN]), Some((2.5, 2.5)));
    assert_eq!(range([0.0, 1.0, 0.5]), Some((0.0, 1.0)));
    assert_eq!(range([f32::NAN, f32::INFINITY, f32::NEG_INFINITY]), None);
}

#[test]
fn value_range_is_none_for_integer_frames() {
    let frame = make_frame(2, 2, 1);
    let file = vec![0u8; 8];
    assert_eq!(
        Frame::new(&file, &frame, ByteOrder::Little)
            .value_range(&mut DecodeScratch::new())
            .unwrap(),
        None
    );
}

/// The actual bug: two strips, each independently LZW-compressed (a
/// fresh `Encoder` per strip, exactly like a real multi-strip TIFF
/// writer would produce). Concatenating the *compressed* bytes and
/// decompressing once — the old behavior — silently stops at roughly
/// strip 1's data. This proves the per-strip fix actually decodes both.
#[test]
fn multi_strip_lzw_decodes_past_the_first_strip() {
    let width = 4usize;
    let height = 4usize; // two 2-row strips
    let rows_per_strip = 2usize;

    let top: Vec<u16> = (0..(width * rows_per_strip) as u16).collect(); // 0..8
    let bottom: Vec<u16> = (100..100 + (width * rows_per_strip) as u16).collect(); // 100..108

    let encode_strip = |pixels: &[u16]| -> Vec<u8> {
        let mut raw_bytes = Vec::new();
        for &v in pixels {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        weezl::encode::Encoder::new(weezl::BitOrder::Msb, 8)
            .encode(&raw_bytes)
            .expect("LZW encode failed in test setup")
    };

    let top_compressed = encode_strip(&top);
    let bottom_compressed = encode_strip(&bottom);

    // Lay the two compressed strips out in a fake "file" buffer.
    let mut fake_file = Vec::new();
    fake_file.extend_from_slice(&top_compressed);
    let bottom_offset = fake_file.len() as u64;
    fake_file.extend_from_slice(&bottom_compressed);

    let frame = FrameInfo {
        width: width as u32,
        height: height as u32,
        bits_per_sample: 16,
        samples_per_pixel: 1,
        sample_format: SampleFormat::UnsignedInt,
        compression: Compression::Lzw,
        predictor: 1,
        photometric: 1,
        planar_config: 1,
        tile_size: None,
        ink_set: 1,
        strip_offsets: vec![0, bottom_offset].into(),
        strip_byte_counts: vec![top_compressed.len() as u64, bottom_compressed.len() as u64].into(),
        rows_per_strip: rows_per_strip as u32,
    };

    let pixels = reads::plane(
        &Frame::new(&fake_file, &frame, ByteOrder::Little),
        Display::default(),
        0,
    )
    .expect("decode failed");
    let mut expected = top.clone();
    expected.extend_from_slice(&bottom);
    assert_eq!(
        &*pixels,
        expected.as_slice(),
        "bottom strip's pixels are missing or wrong"
    );
}

/// A read of every plane (one decompression pass for all of them) must
/// produce exactly what the per-plane reads produce.
#[test]
fn every_plane_at_once_matches_per_plane_reads() {
    // Chunky RGB8: pixel0 = (10,20,30), pixel1 = (40,50,60).
    let mut frame = make_frame(2, 1, 1);
    frame.bits_per_sample = 8;
    frame.samples_per_pixel = 3;
    frame.photometric = 2;
    frame.strip_byte_counts = vec![6].into();
    let file: Vec<u8> = vec![10, 20, 30, 40, 50, 60];

    let planes8 = reads::all(
        &Frame::new(&file, &frame, ByteOrder::Little),
        Stored(ByteOrder::Little),
    )
    .unwrap();
    let planes16 = reads::all(
        &Frame::new(&file, &frame, ByteOrder::Little),
        Display::default(),
    )
    .unwrap();
    assert_eq!(planes8.len(), 3);
    assert_eq!(planes16.len(), 3);
    for p in 0..3 {
        assert_eq!(
            planes8[p],
            reads::plane(
                &Frame::new(&file, &frame, ByteOrder::Little),
                Stored(ByteOrder::Little),
                p
            )
            .unwrap(),
            "u8 plane {p}"
        );
        assert_eq!(
            planes16[p],
            reads::plane(
                &Frame::new(&file, &frame, ByteOrder::Little),
                Display::default(),
                p
            )
            .unwrap(),
            "u16 plane {p}"
        );
    }

    // Single-sample frames return exactly one plane.
    let frame = make_frame(2, 2, 1);
    let file: Vec<u8> = (0..8).collect();
    let planes = reads::all(
        &Frame::new(&file, &frame, ByteOrder::Little),
        Display::default(),
    )
    .unwrap();
    assert_eq!(planes.len(), 1);
    assert_eq!(
        planes[0],
        reads::plane(
            &Frame::new(&file, &frame, ByteOrder::Little),
            Display::default(),
            0
        )
        .unwrap()
    );
}

/// A planar frame's rows hold one sample each, so Predictor 2 differences with
/// a stride of 1 and resets every `width` samples — `height * spp` rows in all,
/// not `height` rows of `width * spp`. Getting that stride from the chunky rule
/// would leak each plane's first pixels into its neighbours.
#[test]
fn planar_predictor2_differences_per_plane_row() {
    // 2 planes x 2 rows x 3 pixels, stored plane after plane.
    let original: [u8; 12] = [
        10, 12, 15, /* p0 r0 */ 20, 21, 25, /* p0 r1 */
        90, 80, 70, /* p1 r0 */ 60, 50, 40, /* p1 r1 */
    ];
    let mut frame = make_frame(3, 2, 2);
    frame.bits_per_sample = 8;
    frame.samples_per_pixel = 2;
    frame.planar_config = 2;
    frame.strip_byte_counts = vec![12].into();

    // Horizontal-difference each 3-sample row independently.
    let mut differenced = original;
    for row in differenced.as_chunks_mut::<3>().0.iter_mut() {
        for i in (1..3).rev() {
            row[i] = row[i].wrapping_sub(row[i - 1]);
        }
    }
    let restored = undo_predictor(differenced.to_vec(), &frame, 1, ByteOrder::Little).unwrap();
    assert_eq!(restored, original);

    // ...and the plane gathers must pick the right run out of the result.
    let file = restored;
    let up = |b: u8| ((b as u16) << 8) | b as u16;
    let mut plain = frame.clone();
    plain.predictor = 1;
    assert_eq!(
        reads::plane(
            &Frame::new(&file, &plain, ByteOrder::Little),
            Display::default(),
            1
        )
        .unwrap(),
        original[6..].iter().map(|&b| up(b)).collect::<Vec<_>>()
    );
    assert_eq!(
        reads::plane(
            &Frame::new(&file, &plain, ByteOrder::Little),
            Stored(ByteOrder::Little),
            0
        )
        .unwrap(),
        original[..6].to_vec()
    );
}

/// A read into exact slices the caller owns ([`Frame::read_into`]) must be
/// byte-identical to one into a fresh `Vec` ([`Frame::read`]) — across
/// single/multi-strip, byte orders, signedness, and repeated calls into the
/// same buffer, which arrives holding something else.
#[test]
fn read_into_matches_read() {
    let mut scratch = DecodeScratch::new();
    // Multi-strip uncompressed u16 (exercises the direct strip path), both
    // byte orders, signed and unsigned.
    for (order, signed) in [
        (ByteOrder::Little, false),
        (ByteOrder::Little, true),
        (ByteOrder::Big, false),
    ] {
        let mut frame = make_frame(4, 4, 1);
        frame.rows_per_strip = 2;
        if signed {
            frame.sample_format = SampleFormat::SignedInt;
        }
        let values: Vec<u16> = (0..16).map(|v| v * 1000).collect();
        let mut file = Vec::new();
        for v in &values {
            match order {
                ByteOrder::Little => file.extend_from_slice(&v.to_le_bytes()),
                ByteOrder::Big => file.extend_from_slice(&v.to_be_bytes()),
            }
        }
        frame.strip_offsets = vec![0, 16].into();
        frame.strip_byte_counts = vec![16, 16].into();

        let f = Frame::new(&file, &frame, order);
        let expected = reads::plane(&f, Display::default(), 0).unwrap();
        let mut out = vec![9u16; 3]; // wrong-sized, pre-filled: must be fixed up
        let (px, _) = f
            .read(Display::default(), 0, &mut out, &mut scratch)
            .unwrap();
        assert_eq!(&*px, &expected[..], "u16 order={order:?} signed={signed}");
        // Into an exact slice, twice, holding the first answer the second time.
        let mut exact = vec![0xA5A5u16; 16];
        for _ in 0..2 {
            f.read_into(Display::default(), 0, &mut [&mut exact[..]], &mut scratch)
                .unwrap();
            assert_eq!(exact, expected);
        }
    }

    // u8 direct path with PADDED strip byte counts (pad must be dropped).
    let mut frame = make_frame(4, 4, 1);
    frame.bits_per_sample = 8;
    frame.rows_per_strip = 2;
    let mut file: Vec<u8> = (1..=8).collect();
    file.push(0xEE); // pad
    frame.strip_offsets = vec![0, 9].into();
    frame.strip_byte_counts = vec![9, 9].into(); // 8 data + 1 pad each
    file.extend(11..=18u8);
    file.push(0xEE);
    let f = Frame::new(&file, &frame, ByteOrder::Little);
    let expected = reads::stored_frame(&f, ByteOrder::Little).unwrap();
    let mut out8 = vec![0x5Au8; 16];
    f.read_into(
        Stored(ByteOrder::Little),
        0,
        &mut [&mut out8[..]],
        &mut scratch,
    )
    .unwrap();
    assert_eq!(out8, expected, "padded u8 direct path");

    // f32 direct path.
    let values: Vec<f32> = (0..6).map(|i| i as f32 * 0.5 - 1.0).collect();
    let mut file = Vec::new();
    for v in &values {
        file.extend_from_slice(&v.to_le_bytes());
    }
    let frame = float_frame(3, 2);
    let mut outf = vec![f32::NAN; 6];
    Frame::new(&file, &frame, ByteOrder::Little)
        .read_into(File, 0, &mut [&mut outf[..]], &mut scratch)
        .unwrap();
    assert_eq!(outf, values);

    // One plane and every plane of chunky RGB8.
    let mut frame = make_frame(2, 1, 1);
    frame.bits_per_sample = 8;
    frame.samples_per_pixel = 3;
    frame.photometric = 2;
    frame.strip_byte_counts = vec![6].into();
    let file: Vec<u8> = vec![10, 20, 30, 40, 50, 60];
    let f = Frame::new(&file, &frame, ByteOrder::Little);
    let mut planes = vec![vec![1u8; 2]; 3];
    let mut slices: Vec<&mut [u8]> = planes.iter_mut().map(|p| &mut p[..]).collect();
    f.read_into(Stored(ByteOrder::Little), 0, &mut slices, &mut scratch)
        .unwrap();
    assert_eq!(planes, vec![vec![10, 40], vec![20, 50], vec![30, 60]]);
    let mut plane1 = vec![7u16; 2];
    f.read_into(Display::default(), 1, &mut [&mut plane1[..]], &mut scratch)
        .unwrap();
    assert_eq!(plane1, reads::plane(&f, Display::default(), 1).unwrap());
}

/// Some writers pad strips (e.g. to even byte counts). The padding must be
/// dropped when strips are concatenated — counting it would shift every
/// following row sideways.
#[test]
fn padded_strip_byte_counts_dont_shift_rows() {
    // 2x4 u8, two 2-row strips of 8 bytes each; each strip stored with one
    // trailing pad byte (0xEE) included in its byte count.
    let top: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let bottom: [u8; 8] = [11, 12, 13, 14, 15, 16, 17, 18];
    let mut file = Vec::new();
    file.extend_from_slice(&top);
    file.push(0xEE);
    let bottom_offset = file.len() as u64;
    file.extend_from_slice(&bottom);
    file.push(0xEE);

    let mut frame = make_frame(4, 4, 1);
    frame.bits_per_sample = 8;
    frame.rows_per_strip = 2;
    frame.strip_offsets = vec![0, bottom_offset].into();
    frame.strip_byte_counts = vec![9, 9].into(); // 8 data bytes + 1 pad each

    let pixels = reads::stored_frame(
        &Frame::new(&file, &frame, ByteOrder::Little),
        ByteOrder::Little,
    )
    .unwrap();
    let mut expected = top.to_vec();
    expected.extend_from_slice(&bottom);
    assert_eq!(
        &pixels[..],
        expected.as_slice(),
        "pad bytes leaked into the pixel data"
    );
}

/// The `pshufb` de-interleave must agree with the plain one byte for byte, at
/// every length — including the ones that exercise the 16-pixel tail.
///
/// This is not hypothetical: the first version of the masks was written as a
/// clever offset formula and silently produced wrong G and B planes, because a
/// shuffle index of 16 selects lane 0 rather than zeroing the lane. Only a
/// comparison against the scalar path catches that.
#[test]
fn simd_deinterleave_matches_the_scalar_path() {
    for n in [0usize, 1, 3, 15, 16, 17, 31, 32, 33, 100, 256, 1000] {
        let src: Vec<u8> = (0..n * 3).map(|i| ((i * 37 + i / 5) % 256) as u8).collect();

        // Scalar reference, written out here rather than reused so a change to
        // the library's fallback cannot quietly redefine what "correct" means.
        let mut want: Vec<Vec<u8>> = vec![vec![0u8; n]; 3];
        for i in 0..n {
            for (p, plane) in want.iter_mut().enumerate() {
                plane[i] = src[i * 3 + p];
            }
        }

        let mut got: Vec<Vec<u8>> = vec![vec![0u8; n]; 3];
        deinterleave_u8(&src, 3, &mut got).unwrap();
        assert_eq!(got, want, "de-interleave disagrees at n = {n}");
    }
}

/// Four samples per pixel (RGBA) has no SIMD path; it must still come out right.
#[test]
fn deinterleave_handles_sample_counts_without_a_simd_path() {
    let n = 40usize;
    for spp in [2usize, 4, 5] {
        let src: Vec<u8> = (0..n * spp).map(|i| (i % 251) as u8).collect();
        let mut got: Vec<Vec<u8>> = vec![vec![0u8; n]; spp];
        deinterleave_u8(&src, spp, &mut got).unwrap();
        for (p, plane) in got.iter().enumerate() {
            for (i, &v) in plane.iter().enumerate() {
                assert_eq!(v, src[i * spp + p], "spp {spp}, plane {p}, pixel {i}");
            }
        }
    }
}

/// A source too short for the declared planes is an error, not a panic.
#[test]
fn deinterleave_rejects_a_short_source() {
    let src = vec![0u8; 3 * 10 - 1];
    let mut got: Vec<Vec<u8>> = vec![vec![0u8; 10]; 3];
    assert!(deinterleave_u8(&src, 3, &mut got).is_err());
}

/// `Strips` has two spellings for a one-element list, and they must compare
/// equal. The derived `PartialEq` did not: it called `One(5)` and
/// `Many(vec![5])` different, which would have made an `assert_eq!` between two
/// frames' strip lists depend on how each was constructed rather than on what
/// they hold.
#[test]
fn strips_compare_by_content_not_representation() {
    assert_eq!(Strips::One(5), Strips::Many(vec![5]));
    assert_eq!(Strips::Many(vec![5]), Strips::One(5));
    assert_eq!(Strips::None, Strips::Many(vec![]));
    assert_eq!(Strips::from(vec![7u64]), Strips::Many(vec![7]));
    assert_ne!(Strips::One(5), Strips::One(6));
    assert_ne!(Strips::One(5), Strips::Many(vec![5, 5]));
    assert_ne!(Strips::None, Strips::One(0));

    // And the deref view stays the source of truth for both spellings.
    assert_eq!(&Strips::One(9)[..], &[9]);
    assert_eq!(&Strips::Many(vec![9])[..], &[9]);
}

/// Truncation normalises: shortening a multi-strip list to one entry must give
/// something that still compares equal to the single-strip spelling.
#[test]
fn strips_truncate_keeps_the_right_prefix() {
    let mut s = Strips::from(vec![10u64, 20, 30, 40]);
    s.truncate(6); // longer than the list: no change
    assert_eq!(&s[..], &[10, 20, 30, 40]);
    s.truncate(2);
    assert_eq!(&s[..], &[10, 20]);
    s.truncate(1);
    assert_eq!(s, Strips::One(10));
    s.truncate(0);
    assert_eq!(s, Strips::None);
    assert!(s.is_empty());
}

/// The chunky 8-bit plane split, checked against a straightforward reference
/// across widths that do and do not land on the SIMD block boundary (16
/// pixels), several sample counts, and both predictors.
///
/// A `Stored` read of every plane splits them in one pass — with a `pshufb`
/// path for RGB — where it used to gather each plane separately. The shapes
/// that break such a rewrite are the ragged ones: a width of 1, widths either
/// side of 16, and sample counts with no SIMD path at all. Comparing against a
/// reference built the obvious way is what makes those meaningful.
#[test]
fn chunky_u8_plane_split_matches_a_reference_at_every_shape() {
    for &(w, h) in &[
        (1u32, 1u32),
        (15, 2),
        (16, 2),
        (17, 3),
        (33, 1),
        (64, 5),
        (100, 7),
    ] {
        for &spp in &[2u16, 3, 4, 5] {
            for &pred in &[1u16, 2] {
                let n = (w * h) as usize;
                let total = n * spp as usize;
                let mut frame = make_frame(w, h, pred);
                frame.bits_per_sample = 8;
                frame.samples_per_pixel = spp;
                frame.photometric = 2;
                frame.strip_byte_counts = vec![total as u64].into();
                let file: Vec<u8> = (0..total)
                    .map(|i| ((i * 31 + i / 7 + 5) % 256) as u8)
                    .collect();

                // Reference: undo the predictor row-wise on the interleaved
                // buffer, then pick out every spp-th byte.
                let mut und = file.clone();
                if pred == 2 {
                    let row = (w as usize) * spp as usize;
                    for r in 0..h as usize {
                        for k in spp as usize..row {
                            und[r * row + k] =
                                und[r * row + k].wrapping_add(und[r * row + k - spp as usize]);
                        }
                    }
                }
                let want: Vec<Vec<u8>> = (0..spp as usize)
                    .map(|p| (0..n).map(|i| und[i * spp as usize + p]).collect())
                    .collect();

                let got = reads::all(
                    &Frame::new(&file, &frame, ByteOrder::Little),
                    Stored(ByteOrder::Little),
                )
                .unwrap();
                assert_eq!(got.len(), spp as usize, "{w}x{h} spp{spp} pred{pred}");
                assert_eq!(got, want, "planes {w}x{h} spp{spp} pred{pred}");

                // The single-plane entry point must agree with the batch one.
                for (p, want_plane) in want.iter().enumerate() {
                    let single = reads::plane(
                        &Frame::new(&file, &frame, ByteOrder::Little),
                        Stored(ByteOrder::Little),
                        p,
                    )
                    .unwrap();
                    assert_eq!(
                        &single, want_plane,
                        "single {w}x{h} spp{spp} pred{pred} plane{p}"
                    );
                }
            }
        }
    }
}

/// Planar frames must keep taking the per-plane path: their samples are already
/// contiguous, so the de-interleave the chunky path uses would be wrong.
#[test]
fn planar_u8_planes_are_read_contiguously() {
    for &(w, h) in &[(1u32, 1u32), (17, 3), (64, 5)] {
        let spp = 3usize;
        let n = (w * h) as usize;
        let total = n * spp;
        let mut frame = make_frame(w, h, 1);
        frame.bits_per_sample = 8;
        frame.samples_per_pixel = spp as u16;
        frame.photometric = 2;
        frame.planar_config = 2;
        frame.strip_byte_counts = vec![total as u64].into();
        let file: Vec<u8> = (0..total).map(|i| ((i * 17 + 3) % 256) as u8).collect();

        let got = reads::all(
            &Frame::new(&file, &frame, ByteOrder::Little),
            Stored(ByteOrder::Little),
        )
        .unwrap();
        for p in 0..spp {
            let want: Vec<u8> = file[p * n..(p + 1) * n].to_vec();
            assert_eq!(got[p], want, "planar {w}x{h} plane {p}");
            assert_eq!(
                reads::plane(
                    &Frame::new(&file, &frame, ByteOrder::Little),
                    Stored(ByteOrder::Little),
                    p
                )
                .unwrap(),
                want
            );
        }
    }
}

/// A thread's own parallelism choice wins over the process-wide hint, a scope
/// restores what the thread had, and one thread's choice is not another's.
#[test]
fn parallel_decoding_is_chosen_per_thread() {
    set_thread_parallel_decode(Some(true));
    assert!(parallel_decode_enabled());
    {
        let _serial = parallel_decode_scope(false);
        assert!(!parallel_decode_enabled());
        {
            let _again = parallel_decode_scope(true);
            assert!(parallel_decode_enabled());
        }
        assert!(
            !parallel_decode_enabled(),
            "the inner scope restored the outer"
        );
    }
    assert!(
        parallel_decode_enabled(),
        "and the outer restored the thread's own"
    );

    let other = std::thread::spawn(|| {
        set_thread_parallel_decode(Some(false));
        parallel_decode_enabled()
    })
    .join()
    .unwrap();
    assert!(!other, "the other thread decided for itself");
    assert!(parallel_decode_enabled(), "and did not decide for this one");
    set_thread_parallel_decode(None);
}

/// The strip stage checks a strip filled its rows *before* anything runs over
/// them: a strip that decodes short is `Malformed`, and the predictor undo —
/// which would otherwise treat whatever the destination held as data — never
/// sees it.
#[test]
fn a_short_strip_fails_before_its_predictor_runs() {
    use crate::decode::pieces::{decode_strip, StripPlan};
    use std::cell::Cell;

    let (w, h) = (16u32, 9u32);
    let mut frame = make_frame(w, h, 2);
    frame.compression = Compression::Lzw;
    frame.rows_per_strip = 3;
    // Three LZW strips of three rows; the middle one cut short.
    let mut file = Vec::new();
    let (mut offsets, mut counts) = (Vec::new(), Vec::new());
    for k in 0..3 {
        let rows: Vec<u8> = (0..w * 3 * 2).map(|i| (i * 3 + k * 50) as u8).collect();
        let mut packed = Vec::new();
        weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
            .into_stream(&mut packed)
            .encode_all(&rows[..])
            .status
            .unwrap();
        if k == 1 {
            packed.truncate(packed.len() / 3);
        }
        offsets.push(file.len() as u64);
        counts.push(packed.len() as u64);
        file.extend_from_slice(&packed);
    }
    frame.strip_offsets = offsets.into();
    frame.strip_byte_counts = counts.into();
    let whole = crate::Frame::new(&file, &frame, ByteOrder::Little);
    let src = whole.src();
    let plan = StripPlan::of(&frame);
    let row_bytes = w as usize * 2;
    for (k, short) in [(0usize, false), (1, true), (2, false)] {
        let strip = plan.strip(0, k);
        let mut dest = vec![0xA5u8; strip.rows * row_bytes];
        let ran = Cell::new(false);
        let r = decode_strip(&src, &strip, &mut dest, |_| {
            ran.set(true);
            Ok(())
        });
        if short {
            assert_eq!(r.unwrap_err().kind(), crate::ErrorKind::Malformed);
            assert!(!ran.get(), "the predictor ran over a short strip");
        } else {
            r.unwrap();
            assert!(ran.get());
        }
    }
    // And through every reader: the frame is refused, not decoded with a hole.
    assert_eq!(
        reads::plane(
            &Frame::new(&file, &frame, ByteOrder::Little),
            Display::default(),
            0
        )
        .unwrap_err()
        .kind(),
        crate::ErrorKind::Malformed
    );
}

/// The conversions round with `x + 0.5` in `f64`, truncated, instead of
/// calling `roundf`: the same answer for every value they meet (checked
/// exhaustively over every `f32` in `0.0..=65535.0` when it was written), here
/// at and either side of every half.
#[test]
fn the_rounding_shortcut_is_round_exactly() {
    use super::convert::{round_u16, round_u8};
    for i in 0..=131_070u32 {
        let half = i as f32 * 0.5;
        for x in [half.next_down(), half, half.next_up()] {
            if x < 0.0 || x > 65535.0 {
                continue;
            }
            assert_eq!(round_u16(x), x.round() as u16, "{x:?}");
            if x <= 255.0 {
                assert_eq!(round_u8(x), x.round() as u8, "{x:?}");
            }
        }
    }
    for x in [-0.0f32, f32::NAN] {
        assert_eq!(round_u16(x), x.round() as u16);
        assert_eq!(round_u8(x), x.round() as u8);
    }
}

/// ZSTD's fallback for a frame bigger than its piece — a padded strip, a tile
/// hanging off the bottom of the image — streams with a context kept across
/// calls instead of a `zstd::stream::read::Decoder` made per piece. It has to
/// stop where that reader stopped, with the same bytes, and fail where it
/// failed: here over frames longer than the reader's 128 KiB input chunk,
/// concatenated frames, trailing junk, truncations and corruptions, into
/// destinations short of, equal to and past the content.
#[cfg(feature = "codec-zstd")]
#[test]
fn the_zstd_stream_fallback_reads_as_the_stream_reader_did() {
    use std::io::Read;
    fn reader(raw: &[u8], dest: &mut [u8]) -> std::io::Result<usize> {
        let mut r = zstd::stream::read::Decoder::new(raw)?;
        let mut filled = 0;
        while filled < dest.len() {
            match r.read(&mut dest[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(filled)
    }
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let noise: Vec<u8> = (0..400_000)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect();
    let smooth: Vec<u8> = (0..300_000u32).map(|i| (i / 300) as u8).collect();
    let a = zstd::stream::encode_all(&noise[..], 3).unwrap();
    let b = zstd::stream::encode_all(&smooth[..], 3).unwrap();
    assert!(a.len() > zstd::zstd_safe::DCtx::in_size());
    let both = [a.clone(), b.clone()].concat();
    let mut inputs = vec![
        a.clone(),
        b.clone(),
        both.clone(),
        [&a[..], &[1, 2, 3, 4, 5][..]].concat(),
    ];
    for raw in [&a, &b, &both] {
        for cut in [0, 3, raw.len() / 3, raw.len() / 2, raw.len() - 1] {
            inputs.push(raw[..cut].to_vec());
        }
        let mut bad = raw.clone();
        let at = bad.len() / 2;
        bad[at] ^= 0x5A;
        bad[at + 1] ^= 0xFF;
        inputs.push(bad);
    }
    for (i, raw) in inputs.iter().enumerate() {
        for len in [
            0, 1, 1000, 100_000, 300_000, 300_010, 400_000, 700_000, 900_000,
        ] {
            let mut old = vec![0u8; len];
            let mut new = vec![0u8; len];
            match (reader(raw, &mut old), zstd_stream_into(raw, &mut new)) {
                (Ok(n), Ok(m)) => {
                    assert_eq!(n, m, "input {i}, {len}-byte destination");
                    assert!(old[..n] == new[..n], "input {i}, {len}-byte destination");
                }
                (Err(_), Err(_)) => {}
                (o, n) => panic!(
                    "input {i}, {len}-byte destination: reader {:?} / fallback {:?}",
                    o.map_err(|e| e.kind()),
                    n.map_err(|e| e.kind())
                ),
            }
        }
    }
}
