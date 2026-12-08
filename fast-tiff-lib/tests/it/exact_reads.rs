//! The exact reads: [`Native`] (the stored samples as their own type) and
//! [`FileF64`] (`f64` in the file's units), half floats through [`File`], and
//! [`FrameInfo::sample_type`] naming what a frame stores.
//!
//! [`File`] is `f32`, which holds every integer only up to 2^24 and narrows a
//! double; these are the reads that do not.

use crate::common::{open_tiff, reads};
use fast_tiff_lib::units::{File, FileF64, Native, NativeSample, Stored};
use fast_tiff_lib::{
    ByteOrder, Compression, DecodeScratch, ErrorKind, Frame, FrameInfo, MetadataFormat,
    SampleFormat, SampleType, StackMetaWrite, TiffStack, TiffWriter, WriterOptions,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A collision-free scratch path; removed by `Cleanup` even if the test panics.
fn temp_path(name: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "fast_tiff_exact_{}_{}_{}",
        std::process::id(),
        n,
        name
    ))
}

struct Cleanup(PathBuf);
impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// `frames` of little-endian sample bytes written as one stack, then opened
/// from a file the way a viewer opens it (mapped where the build maps).
fn written(options: WriterOptions, frames: &[Vec<u8>], name: &str) -> (TiffStack, Cleanup) {
    let path = temp_path(name);
    let cleanup = Cleanup(path.clone());
    let mut w = TiffWriter::create(&path, options).unwrap();
    for f in frames {
        w.write_frame_bytes(f).unwrap();
    }
    w.finish().unwrap();
    (open_tiff(&path).unwrap(), cleanup)
}

fn le<T: Copy, const N: usize>(values: &[T], to: fn(T) -> [u8; N]) -> Vec<u8> {
    values.iter().flat_map(|&v| to(v)).collect()
}

/// `f64`s by their bits: `NaN == NaN` with its payload, `-0.0 != 0.0`.
fn bits64(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn an_i32_past_2_to_the_24_is_exact_through_native_and_file_f64() {
    let values = [16_777_217i32, -5, i32::MIN, i32::MAX, 0, 16_777_219];
    for compression in [Compression::None, Compression::Deflate] {
        let options = WriterOptions::new(3, 2, SampleType::I32)
            .compression(compression)
            .predictor(compression != Compression::None);
        let (stack, _c) = written(options, &[le(&values, i32::to_le_bytes)], "i32.tif");
        let frame = stack.frame(0).unwrap();
        assert_eq!(frame.info().sample_type().unwrap(), SampleType::I32);

        // `f32` holds integers exactly only up to 2^24: File rounds 2^24 + 1
        // down, as it always has.
        let file = reads::plane(&frame, File, 0).unwrap();
        assert_eq!(file[0], 16_777_216.0, "{compression:?}");

        let native = reads::plane(&frame, Native::<i32>::new(), 0).unwrap();
        assert_eq!(native, values, "{compression:?} Native<i32>");
        let wide = reads::plane(&frame, FileF64, 0).unwrap();
        let want: Vec<f64> = values.iter().map(|&v| v as f64).collect();
        assert_eq!(wide, want, "{compression:?} FileF64");
    }
}

#[test]
fn f64_values_are_bit_exact_through_native_and_file_f64() {
    // A NaN with a payload a narrowing to f32 would lose.
    let nan = f64::from_bits(0x7ff8_0000_dead_beef);
    let values = [
        0.1,
        1e300,
        -0.0,
        nan,
        f64::MIN_POSITIVE / 4.0,
        -f64::INFINITY,
    ];
    for compression in [Compression::None, Compression::Lzw] {
        let options = WriterOptions::new(3, 2, SampleType::F64)
            .compression(compression)
            .predictor(compression != Compression::None);
        let (stack, _c) = written(options, &[le(&values, f64::to_le_bytes)], "f64.tif");
        let frame = stack.frame(0).unwrap();
        assert_eq!(frame.info().sample_type().unwrap(), SampleType::F64);
        let native = reads::plane(&frame, Native::<f64>::new(), 0).unwrap();
        assert_eq!(bits64(&native), bits64(&values), "{compression:?} Native");
        let wide = reads::plane(&frame, FileF64, 0).unwrap();
        assert_eq!(bits64(&wide), bits64(&values), "{compression:?} FileF64");
    }
}

#[test]
fn native_of_another_type_than_the_frame_s_is_invalid_input() {
    let (stack, _c) = written(
        WriterOptions::new(2, 1, SampleType::I32),
        &[le(&[1i32, 2], i32::to_le_bytes)],
        "i32-mismatch.tif",
    );
    let frame = stack.frame(0).unwrap();
    let mut scratch = DecodeScratch::new();
    let kind = |e: fast_tiff_lib::Error| e.kind();
    let mut out16 = Vec::new();
    let e = frame
        .read(Native::<u16>::new(), 0, &mut out16, &mut scratch)
        .map(drop)
        .unwrap_err();
    assert_eq!(kind(e), ErrorKind::InvalidInput);
    // The same width and another sign is another type too.
    let mut out = [0u32; 2];
    let e = frame
        .read_into(Native::<u32>::new(), 0, &mut [&mut out[..]], &mut scratch)
        .unwrap_err();
    assert_eq!(kind(e), ErrorKind::InvalidInput);
    assert_eq!(
        frame.plane_len(Native::<f32>::new()).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert!(!frame.borrows(Native::<u32>::new(), 0));
    assert_eq!(
        stack.preload(Native::<i16>::new()).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        stack.preload(Native::<i32>::new()).unwrap(),
        vec![vec![1, 2]]
    );
}

/// The raw frame and `FrameInfo` of a one-strip uncompressed frame of
/// `samples` stored at byte `offset` of an 8-aligned buffer.
fn placed(sample_type: SampleType, w: u32, h: u32, samples: &[u8], offset: usize) -> Vec<u64> {
    assert_eq!(samples.len(), (w * h) as usize * sample_type.bytes());
    let mut words = vec![0u64; (offset + samples.len()).div_ceil(8)];
    bytemuck::cast_slice_mut::<u64, u8>(&mut words)[offset..offset + samples.len()]
        .copy_from_slice(samples);
    words
}

fn info_of(sample_type: SampleType, w: u32, h: u32, offset: usize) -> FrameInfo {
    let format = match sample_type {
        SampleType::I8 | SampleType::I16 | SampleType::I32 | SampleType::I64 => {
            SampleFormat::SignedInt
        }
        SampleType::F16 | SampleType::F32 | SampleType::F64 => SampleFormat::Float,
        _ => SampleFormat::UnsignedInt,
    };
    FrameInfo {
        width: w,
        height: h,
        bits_per_sample: sample_type.bits(),
        samples_per_pixel: 1,
        sample_format: format,
        compression: Compression::None,
        predictor: 1,
        photometric: 1,
        planar_config: 1,
        tile_size: None,
        ink_set: 1,
        strip_offsets: vec![offset as u64].into(),
        strip_byte_counts: vec![(w * h) as u64 * sample_type.bytes() as u64].into(),
        rows_per_strip: h,
    }
}

/// Borrowed from the source exactly when the run is aligned for `T`, and the
/// same values either way.
fn borrows_when_aligned<T: NativeSample + PartialEq + std::fmt::Debug>(
    sample_type: SampleType,
    samples: &[T],
) {
    let bytes: Vec<u8> = samples
        .iter()
        .flat_map(|v| bytemuck::bytes_of(v).to_vec())
        .collect();
    let n = samples.len() as u32;
    for offset in [8, 1, 2, 4, 16, 3] {
        let words = placed(sample_type, n, 1, &bytes, offset);
        let file: &[u8] = bytemuck::cast_slice(&words);
        let info = info_of(sample_type, n, 1, offset);
        let frame = Frame::new(file, &info, ByteOrder::host());
        let aligned = offset % std::mem::align_of::<T>() == 0;
        let mut out = Vec::new();
        let (px, ()) = frame
            .read(Native::<T>::new(), 0, &mut out, &mut DecodeScratch::new())
            .unwrap();
        assert_eq!(&px[..], samples, "{sample_type:?} at {offset}");
        assert_eq!(px.is_source(), aligned, "{sample_type:?} at {offset}");
        assert_eq!(
            frame.borrows(Native::<T>::new(), 0),
            aligned,
            "{sample_type:?} at {offset}"
        );
        if aligned {
            let at = px.as_ptr() as *const u8;
            assert_eq!(at, file[offset..].as_ptr(), "{sample_type:?} at {offset}");
        }
        // The other byte order is never a borrow, and reads the same values
        // swapped back.
        let swapped: Vec<u8> = bytes
            .chunks_exact(sample_type.bytes())
            .flat_map(|c| c.iter().rev().copied().collect::<Vec<_>>())
            .collect();
        let other = match ByteOrder::host() {
            ByteOrder::Little => ByteOrder::Big,
            ByteOrder::Big => ByteOrder::Little,
        };
        let words = placed(sample_type, n, 1, &swapped, offset);
        let file: &[u8] = bytemuck::cast_slice(&words);
        let frame = Frame::new(file, &info, other);
        let mut out = Vec::new();
        let (px, ()) = frame
            .read(Native::<T>::new(), 0, &mut out, &mut DecodeScratch::new())
            .unwrap();
        assert_eq!(&px[..], samples, "{sample_type:?} at {offset}, swapped");
        assert!(sample_type.bytes() == 1 || !px.is_source());
    }
}

#[test]
fn native_borrows_an_aligned_run_and_copies_an_odd_one() {
    borrows_when_aligned(SampleType::U8, &[0u8, 7, 255, 128]);
    borrows_when_aligned(SampleType::I8, &[0i8, -7, 127, -128]);
    borrows_when_aligned(SampleType::U16, &[0u16, 700, 65535, 1]);
    borrows_when_aligned(SampleType::I16, &[0i16, -700, i16::MIN, 1]);
    borrows_when_aligned(SampleType::U32, &[0u32, u32::MAX, 16_777_217, 1]);
    borrows_when_aligned(SampleType::I32, &[0i32, i32::MIN, -16_777_217, 1]);
    borrows_when_aligned(SampleType::U64, &[0u64, u64::MAX, (1 << 53) + 1, 1]);
    borrows_when_aligned(SampleType::I64, &[0i64, i64::MIN, -(1 << 53) - 1, 1]);
    borrows_when_aligned(SampleType::F32, &[0.0f32, -0.0, f32::MAX, 0.1]);
    borrows_when_aligned(SampleType::F64, &[0.0f64, -0.0, f64::MAX, 0.1]);
}

#[test]
fn a_written_stack_borrows_inside_the_file_s_bytes() {
    // The writer puts the one strip of an uncompressed frame at byte 16, so a
    // mapped file (page-aligned) borrows every type; a buffer of bytes
    // borrows when its own start allows.
    let values = [16_777_217i64, -1, i64::MAX, 3];
    let (stack, _c) = written(
        WriterOptions::new(2, 2, SampleType::I64),
        &[le(&values, i64::to_le_bytes)],
        "i64-borrow.tif",
    );
    let frame = stack.frame(0).unwrap();
    let mut out = Vec::new();
    let (px, ()) = frame
        .read(Native::<i64>::new(), 0, &mut out, &mut DecodeScratch::new())
        .unwrap();
    assert_eq!(&px[..], &values[..]);
    let aligned = (stack.data.as_ptr() as usize + 16).is_multiple_of(8);
    assert_eq!(px.is_source(), aligned);
    if px.is_source() {
        let file = stack.data.as_ptr_range();
        let at = px.as_ptr() as *const u8;
        assert!(file.start <= at && at < file.end);
    }
    if cfg!(feature = "mmap") {
        assert!(px.is_source(), "a mapped file is page-aligned");
    }
}

#[test]
fn file_f64_borrows_a_host_order_double_run() {
    let values = [0.1f64, 2.0, -3.5, 1e-300];
    let words = placed(SampleType::F64, 4, 1, &le(&values, f64::to_ne_bytes), 8);
    let file: &[u8] = bytemuck::cast_slice(&words);
    let info = info_of(SampleType::F64, 4, 1, 8);
    let frame = Frame::new(file, &info, ByteOrder::host());
    assert!(frame.borrows(FileF64, 0));
    let odd = placed(SampleType::F64, 4, 1, &le(&values, f64::to_ne_bytes), 4);
    let info = info_of(SampleType::F64, 4, 1, 4);
    let file: &[u8] = bytemuck::cast_slice(&odd);
    let frame = Frame::new(file, &info, ByteOrder::host());
    assert!(!frame.borrows(FileF64, 0));
    assert_eq!(reads::plane(&frame, FileF64, 0).unwrap(), values);
}

/// What an IEEE half float is, worked out from its fields in `f64` rather than
/// by moving bits, so the reader's bit-level conversion has something
/// independent to agree with. NaN is the one value given as bits: its payload
/// (the ten fraction bits) is kept, at the top of `f32`'s fraction.
fn half_reference(h: u16) -> f32 {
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

#[test]
fn every_half_float_reads_exactly_through_file_and_file_f64() {
    // All 65536 bit patterns: zeros, subnormals, normals, infinities, NaNs.
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let (stack, _c) = written(
        WriterOptions::new(256, 256, SampleType::F16),
        &[le(&all, u16::to_le_bytes)],
        "f16-all.tif",
    );
    let frame = stack.frame(0).unwrap();
    assert_eq!(frame.info().sample_type().unwrap(), SampleType::F16);
    let got = reads::plane(&frame, File, 0).unwrap();
    let wide = reads::plane(&frame, FileF64, 0).unwrap();
    for (&h, (&f, &d)) in all.iter().zip(got.iter().zip(wide.iter())) {
        let want = half_reference(h);
        assert_eq!(f.to_bits(), want.to_bits(), "File of {h:#06x}");
        if want.is_nan() {
            assert!(d.is_nan(), "FileF64 of {h:#06x}");
        } else {
            assert_eq!(d.to_bits(), (want as f64).to_bits(), "FileF64 of {h:#06x}");
        }
    }
    // The stored bits are the samples, through Stored; a half float has no
    // Rust type for Native to read it as.
    let stored = reads::plane(&frame, Stored(ByteOrder::Little), 0).unwrap();
    assert_eq!(stored, le(&all, u16::to_le_bytes));
    assert_eq!(
        frame.plane_len(Native::<u16>::new()).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn half_floats_write_and_read_back_in_every_layout() {
    // Values a half float holds exactly, with a subnormal and both zeros.
    let halves: [u16; 6] = [0x3c00, 0xc000, 0x0001, 0x8000, 0x0000, 0x7bff];
    let values: Vec<f32> = halves.iter().map(|&h| half_reference(h)).collect();
    for (compression, predictor) in [
        (Compression::None, false),
        (Compression::Deflate, true),
        (Compression::Lzw, true),
        (Compression::PackBits, false),
    ] {
        for (spp, planar) in [(1u16, false), (3, false), (3, true)] {
            let n = 6 / spp as usize * spp as usize;
            let (w, h) = if spp == 1 { (3, 2) } else { (2, 1) };
            let mut options = WriterOptions::new(w, h, SampleType::F16)
                .compression(compression)
                .predictor(predictor)
                .samples_per_pixel(spp);
            if planar {
                options = options.planar(true);
            }
            let data = le(&halves[..n], u16::to_le_bytes);
            let label = format!("{compression:?} pred {predictor} spp {spp} planar {planar}");
            let (stack, _c) = written(options, std::slice::from_ref(&data), "f16-layout.tif");
            let frame = stack.frame(0).unwrap();
            // Floats take the floating-point predictor, as libtiff and
            // tifffile write them.
            assert_eq!(
                frame.info().predictor,
                if predictor { 3 } else { 1 },
                "{label}"
            );
            assert_eq!(frame.info().sample_type().unwrap(), SampleType::F16);
            assert_eq!(
                reads::stored_frame(&frame, ByteOrder::Little).unwrap(),
                data,
                "{label}"
            );
            let planes = reads::all(&frame, File).unwrap();
            let wide = reads::all(&frame, FileF64).unwrap();
            let per = (w * h) as usize;
            for (p, (plane, wplane)) in planes.iter().zip(&wide).enumerate() {
                for i in 0..per {
                    let at = if planar {
                        p * per + i
                    } else {
                        i * spp as usize + p
                    };
                    assert_eq!(plane[i].to_bits(), values[at].to_bits(), "{label} {p} {i}");
                    assert_eq!(wplane[i], values[at] as f64, "{label} {p} {i}");
                }
            }
        }
    }
}

#[test]
fn sample_type_follows_the_tags() {
    use SampleFormat::{Float, SignedInt, UnsignedInt};
    let base = info_of(SampleType::U8, 1, 1, 0);
    let cases = [
        (4, UnsignedInt, Some(SampleType::U8)),
        (4, SignedInt, Some(SampleType::U8)),
        (8, UnsignedInt, Some(SampleType::U8)),
        (8, SignedInt, Some(SampleType::I8)),
        (8, Float, None),
        (16, UnsignedInt, Some(SampleType::U16)),
        (16, SignedInt, Some(SampleType::I16)),
        (16, Float, Some(SampleType::F16)),
        (32, UnsignedInt, Some(SampleType::U32)),
        (32, SignedInt, Some(SampleType::I32)),
        (32, Float, Some(SampleType::F32)),
        (64, UnsignedInt, Some(SampleType::U64)),
        (64, SignedInt, Some(SampleType::I64)),
        (64, Float, Some(SampleType::F64)),
        (12, UnsignedInt, None),
        (1, UnsignedInt, None),
        (24, Float, None),
    ];
    for (bits, format, want) in cases {
        let info = FrameInfo {
            bits_per_sample: bits,
            sample_format: format,
            ..base.clone()
        };
        match want {
            Some(t) => {
                assert_eq!(info.sample_type().unwrap(), t, "{bits} {format:?}");
                if bits != 4 {
                    assert_eq!(t.bits(), bits);
                }
            }
            None => assert_eq!(
                info.sample_type().unwrap_err().kind(),
                ErrorKind::Unsupported,
                "{bits} {format:?}"
            ),
        }
    }
}

#[test]
fn f16_is_a_float_of_two_bytes() {
    assert_eq!(SampleType::F16.bits(), 16);
    assert_eq!(SampleType::F16.bytes(), 2);
    // Not a CMYK ink.
    let e = TiffWriter::new(
        std::io::Cursor::new(Vec::new()),
        WriterOptions::new(1, 1, SampleType::F16)
            .samples_per_pixel(4)
            .cmyk(true),
    )
    .map(drop)
    .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidInput);
}

#[test]
fn ome_metadata_of_half_floats_is_refused() {
    // OME-XML's `float` is 32 bits: XML calling 16-bit planes that would be a
    // file at odds with its own tags. ImageJ metadata says nothing of the
    // type, and is written.
    let new = |t: SampleType, format: MetadataFormat| {
        let opts = WriterOptions::new(2, 2, t)
            .metadata(StackMetaWrite::new(1, 1))
            .metadata_format(format);
        TiffWriter::new(std::io::Cursor::new(Vec::new()), opts)
    };
    let e = new(SampleType::F16, MetadataFormat::Ome)
        .map(drop)
        .unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidInput);
    assert!(e.to_string().contains("OME-XML has no F16"), "{e}");
    // Nor given late, which is checked as it is at construction; the writer
    // keeps none, and finishes without a description.
    let opts = WriterOptions::new(2, 2, SampleType::F16).metadata_format(MetadataFormat::Ome);
    let mut w = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    let e = w.set_metadata(StackMetaWrite::new(1, 1)).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidInput);
    assert!(e.to_string().contains("OME-XML has no F16"), "{e}");
    w.write_frame_bytes(&[0u8; 8]).unwrap();
    let stack = TiffStack::from_bytes(w.finish().unwrap().into_inner()).unwrap();
    assert_eq!(stack.description, None);
    let mut w = new(SampleType::F16, MetadataFormat::ImageJ).unwrap();
    w.write_frame_bytes(&[0u8; 8]).unwrap();
    let stack = TiffStack::from_bytes(w.finish().unwrap().into_inner()).unwrap();
    assert_eq!(
        stack.frame(0).unwrap().info().sample_type().unwrap(),
        SampleType::F16
    );
    // A half float's neighbours keep their OME names.
    for t in [SampleType::U16, SampleType::F32] {
        assert!(new(t, MetadataFormat::Ome).is_ok(), "{t:?}");
    }
}
