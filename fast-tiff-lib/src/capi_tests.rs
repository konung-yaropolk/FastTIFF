//! The C interface against the Rust one it wraps: the same answers on the
//! crate's own fixtures and on stacks written through either, and every
//! refusal a status with a reason rather than a crash.

use super::*;
use crate::units::{CmykRgb16, CmykRgb8, Display, File as FileUnits, FileF64, Stored, Units};
use crate::{DecodeScratch, Frame, StackMetaWrite, TiffWriter, WriterOptions};
use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};

fn last_error() -> String {
    unsafe { CStr::from_ptr(ftl_last_error()) }
        .to_string_lossy()
        .into_owned()
}

/// Assert `status` is `want`, with a reason on record.
#[track_caller]
fn refused(status: c_int, want: c_int) {
    assert_eq!(
        status,
        want,
        "status {status}, wanted {want}: {}",
        last_error()
    );
    assert!(!last_error().is_empty(), "a refusal says why");
}

fn fixtures() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("tests/fixtures")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "tif"))
        .collect();
    paths.sort();
    assert!(paths.len() > 20, "the fixture matrix is there");
    paths
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn c_path(p: &Path) -> CString {
    CString::new(p.to_str().unwrap()).unwrap()
}

/// A scratch path no other test uses.
fn temp(name: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("ftl_capi_{}_{nanos}_{name}", std::process::id()))
}

/// Open through C: mapped where this build can, from bytes where it cannot.
fn open_c(path: &Path) -> *mut FtlStack {
    let mut s = null_mut();
    #[cfg(feature = "mmap")]
    let status = unsafe { ftl_open(c_path(path).as_ptr(), &mut s) };
    #[cfg(not(feature = "mmap"))]
    let status = {
        let bytes = std::fs::read(path).unwrap();
        unsafe { ftl_open_bytes(bytes.as_ptr().cast(), bytes.len(), &mut s) }
    };
    assert_eq!(status, FTL_OK, "{}: {}", path.display(), last_error());
    assert!(!s.is_null());
    s
}

fn open_c_bytes(bytes: &[u8]) -> *mut FtlStack {
    let mut s = null_mut();
    let status = unsafe { ftl_open_bytes(bytes.as_ptr().cast(), bytes.len(), &mut s) };
    assert_eq!(status, FTL_OK, "{}", last_error());
    s
}

fn open_rust(path: &Path) -> TiffStack {
    TiffStack::from_bytes(std::fs::read(path).unwrap()).unwrap()
}

fn description(s: *const FtlStack) -> String {
    let n = unsafe { ftl_description(s, null_mut(), 0) };
    assert!(n >= 0, "{n}: {}", last_error());
    let n = n as usize;
    let mut buf = vec![0u8; n + 1];
    assert_eq!(
        unsafe { ftl_description(s, buf.as_mut_ptr().cast(), buf.len()) },
        n as isize
    );
    assert_eq!(buf[n], 0);
    String::from_utf8(buf[..n].to_vec()).unwrap()
}

fn unit(s: *const FtlStack) -> String {
    let mut buf = [0u8; 64];
    let n = unsafe { ftl_metadata_unit(s, buf.as_mut_ptr().cast(), buf.len()) };
    assert!(n >= 0, "{n}: {}", last_error());
    String::from_utf8(buf[..n as usize].to_vec()).unwrap()
}

fn metadata(s: *const FtlStack) -> FtlMetadata {
    let mut m = std::mem::MaybeUninit::uninit();
    assert_eq!(unsafe { ftl_metadata(s, m.as_mut_ptr()) }, FTL_OK);
    unsafe { m.assume_init() }
}

/// Two `FtlMetadata` are the same, NaN for NaN.
#[track_caller]
fn same_metadata(a: &FtlMetadata, b: &FtlMetadata) {
    let bits = |m: &FtlMetadata| {
        [
            m.pixel_width,
            m.pixel_height,
            m.spacing,
            m.calibration[0],
            m.calibration[1],
            m.fps,
            m.frame_interval_s,
        ]
        .map(f64::to_bits)
    };
    assert_eq!(
        (
            a.channels,
            a.slices,
            a.frames,
            a.format,
            a.mode,
            a.loop_playback,
            bits(a)
        ),
        (
            b.channels,
            b.slices,
            b.frames,
            b.format,
            b.mode,
            b.loop_playback,
            bits(b)
        )
    );
}

/// Every plane of `frame` in `units`, one after another, through the Rust
/// API: what the C reader in those units writes.
fn rust_planes<U: Units>(frame: &Frame<'_>, units: U) -> Result<Vec<U::Sample>> {
    let (mut all, mut buf) = (Vec::new(), Vec::new());
    let mut scratch = DecodeScratch::new();
    for plane in 0..frame.planes(units) {
        let (pixels, _) = frame.read(units, plane, &mut buf, &mut scratch)?;
        all.extend_from_slice(&pixels);
    }
    Ok(all)
}

/// What `read` writes for frame `i`, or its status.
fn read_c<T: Copy + Default>(
    read: impl Fn(*mut T, usize) -> c_int,
    len: usize,
) -> Result<Vec<T>, c_int> {
    let mut out = vec![T::default(); len];
    match read(out.as_mut_ptr(), out.len()) {
        FTL_OK => Ok(out),
        status => Err(status),
    }
}

/// Every sample type and its `FTL_TYPE_*`, written out here rather than taken
/// from the module, so the codes are held to the header's numbers.
const TYPES: [(SampleType, c_int); 11] = [
    (SampleType::U8, 0),
    (SampleType::I8, 1),
    (SampleType::U16, 2),
    (SampleType::I16, 3),
    (SampleType::U32, 4),
    (SampleType::I32, 5),
    (SampleType::F32, 6),
    (SampleType::U64, 7),
    (SampleType::I64, 8),
    (SampleType::F64, 9),
    (SampleType::F16, 10),
];

fn code_of(t: SampleType) -> c_int {
    TYPES.iter().find(|(s, _)| *s == t).unwrap().1
}

/// What [`ftl_sample_type`] says of frame `i`, or its status.
fn sample_type_c(s: *const FtlStack, i: usize) -> Result<c_int, c_int> {
    let mut code = -1;
    match unsafe { ftl_sample_type(s, i, &mut code) } {
        FTL_OK => Ok(code),
        status => {
            assert_eq!(code, -1, "a refused call wrote");
            Err(status)
        }
    }
}

/// What [`ftl_read_stored`] of `t` writes for frame `i`, `n` values, as
/// bytes, into a buffer aligned for every type; or its status.
fn stored_c(s: *const FtlStack, i: usize, t: SampleType, n: usize) -> Result<Vec<u8>, c_int> {
    let bytes = n * t.bytes();
    let mut buf = vec![0u64; bytes.div_ceil(8)];
    match unsafe { ftl_read_stored(s, i, code_of(t), buf.as_mut_ptr().cast(), n) } {
        FTL_OK => Ok(bytemuck::cast_slice::<u64, u8>(&buf)[..bytes].to_vec()),
        status => Err(status),
    }
}

/// [`ftl_read_stored`] of `T`, the frame's own type, as values.
fn stored_as<T: crate::units::NativeSample>(s: *const FtlStack, i: usize, n: usize) -> Vec<T> {
    read_c(
        |o: *mut T, l| unsafe { ftl_read_stored(s, i, code_of(T::TYPE), o.cast(), l) },
        n,
    )
    .unwrap_or_else(|status| panic!("status {status}: {}", last_error()))
}

fn bits64(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Every reader on every frame of every fixture — LZW, Deflate and PackBits,
/// tiled, planar, CMYK, 4- to 64-bit, half floats, both byte orders: what C
/// hands back is what [`Frame`]'s reads give, the exact ones included, and
/// where Rust refuses, so does C, with a reason and the status of the Rust
/// error's kind.
#[test]
fn every_fixture_reads_through_c_as_through_rust() {
    for path in fixtures() {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let rust = open_rust(&path);
        let bytes = std::fs::read(&path).unwrap();
        for s in [open_c(&path), open_c_bytes(&bytes)] {
            assert_eq!(unsafe { ftl_frame_count(s) }, rust.frames.len(), "{name}");
            assert_eq!(
                unsafe { ftl_stack_is_bigtiff(s) },
                rust.flavor == TiffFlavor::Big
            );
            assert_eq!(
                unsafe { ftl_stack_is_big_endian(s) },
                rust.byte_order == ByteOrder::Big
            );
            assert_eq!(description(s), rust.description.clone().unwrap_or_default());
            same_metadata(&metadata(s), &FtlMetadata::from(&rust.meta));
            assert_eq!(unit(s), rust.meta.unit.clone().unwrap_or_default());

            for (i, f) in rust.frames.iter().enumerate() {
                let what = format!("{name} frame {i}");
                let mut info = std::mem::MaybeUninit::uninit();
                assert_eq!(unsafe { ftl_frame_info(s, i, info.as_mut_ptr()) }, FTL_OK);
                let info = unsafe { info.assume_init() };
                assert_eq!(info, FtlFrameInfo::from(f));
                assert_eq!(
                    (
                        info.width,
                        info.height,
                        info.bits_per_sample,
                        info.samples_per_pixel
                    ),
                    (f.width, f.height, f.bits_per_sample, f.samples_per_pixel)
                );
                assert_eq!(
                    (info.tiled, info.cmyk, info.rgb),
                    (f.is_tiled(), f.is_cmyk(), f.is_rgb())
                );
                let mut n = 0;
                assert_eq!(unsafe { ftl_sample_count(s, i, &mut n) }, FTL_OK);
                assert_eq!(n, f.sample_count().unwrap());
                let frame = rust.frame(i).unwrap();

                // u16, from each plane's own range.
                let got = read_c(|o, l| unsafe { ftl_read_u16(s, i, null(), o, l) }, n);
                match rust_planes(&frame, Display { range: None }) {
                    Ok(want) => assert_eq!(got.as_deref(), Ok(&want[..]), "{what}"),
                    Err(e) => refused(got.clone().unwrap_err(), status_of(&e)),
                }

                // u8: 8-bit (and 4-bit) only.
                let got = read_c(|o, l| unsafe { ftl_read_u8(s, i, o, l) }, n);
                match f.bits_per_sample {
                    4 | 8 => assert_eq!(
                        got.as_deref(),
                        Ok(&rust_planes(&frame, Stored(rust.byte_order)).unwrap()[..]),
                        "{what}"
                    ),
                    // A depth this reader does not take: the call's mistake,
                    // not the file's.
                    _ => refused(got.unwrap_err(), FTL_INVALID_ARGUMENT),
                }

                // f32: every depth. Compared bit for bit, NaN and all.
                let got = read_c(|o, l| unsafe { ftl_read_f32(s, i, o, l) }, n);
                match rust_planes(&frame, FileUnits) {
                    Ok(want) => {
                        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                        assert_eq!(bits(got.as_ref().unwrap()), bits(&want), "{what}");
                    }
                    Err(e) => refused(*got.as_ref().unwrap_err(), status_of(&e)),
                }
                let floats = got;

                // f64 in the file's units, every depth, bit for bit.
                let got = read_c(|o, l| unsafe { ftl_read_f64(s, i, o, l) }, n);
                match rust_planes(&frame, FileF64) {
                    Ok(want) => assert_eq!(bits64(got.as_ref().unwrap()), bits64(&want), "{what}"),
                    Err(e) => refused(*got.as_ref().unwrap_err(), status_of(&e)),
                }
                let doubles = got;

                // The sample type, and the stored samples as that type in the
                // host's order; any other type is the call's mistake.
                match f.sample_type() {
                    Ok(t) => {
                        assert_eq!(sample_type_c(s, i), Ok(code_of(t)), "{what}");
                        let got = stored_c(s, i, t, n);
                        match rust_planes(&frame, Stored(ByteOrder::host())) {
                            Ok(want) => assert_eq!(got.as_deref(), Ok(&want[..]), "{what}"),
                            Err(e) => refused(got.clone().unwrap_err(), status_of(&e)),
                        }
                        // A float's stored samples are its value, as each
                        // float read gives it.
                        if let (SampleType::F64, Ok(got), Ok(d)) = (t, &got, &doubles) {
                            assert_eq!(&got[..], bytemuck::cast_slice::<f64, u8>(d), "{what}");
                        }
                        if let (SampleType::F32, Ok(got), Ok(f)) = (t, &got, &floats) {
                            assert_eq!(&got[..], bytemuck::cast_slice::<f32, u8>(f), "{what}");
                        }
                        for &(other, _) in TYPES.iter().filter(|(o, _)| *o != t) {
                            refused(stored_c(s, i, other, n).unwrap_err(), FTL_INVALID_ARGUMENT);
                        }
                    }
                    Err(e) => {
                        refused(sample_type_c(s, i).unwrap_err(), status_of(&e));
                        for (t, _) in TYPES {
                            refused(stored_c(s, i, t, n).unwrap_err(), status_of(&e));
                        }
                    }
                }

                // CMYK to RGB: CMYK only.
                let three = 3 * f.pixel_count().unwrap();
                let got8 = read_c(|o, l| unsafe { ftl_read_rgb_u8(s, i, o, l) }, three);
                let got16 = read_c(|o, l| unsafe { ftl_read_rgb_u16(s, i, o, l) }, three);
                match rust_planes(&frame, CmykRgb8) {
                    Ok(want) => assert_eq!(got8.as_deref(), Ok(&want[..]), "{what}"),
                    Err(e) => refused(got8.clone().unwrap_err(), status_of(&e)),
                }
                match rust_planes(&frame, CmykRgb16) {
                    Ok(want) => assert_eq!(got16.as_deref(), Ok(&want[..]), "{what}"),
                    Err(e) => refused(got16.clone().unwrap_err(), status_of(&e)),
                }
                if f.is_cmyk() {
                    assert!(got16.is_ok(), "{what}: CMYK converts");
                } else {
                    assert!(
                        got8 == Err(FTL_INVALID_ARGUMENT) && got16 == Err(FTL_INVALID_ARGUMENT),
                        "{what}: only CMYK converts, and asking of another frame is the call's \
                         mistake"
                    );
                }

                let (mut lo, mut hi) = (0.0f32, 0.0f32);
                assert_eq!(unsafe { ftl_float_minmax(s, i, &mut lo, &mut hi) }, FTL_OK);
                // The frame's range where it has one; `0..=1` for a wide frame
                // without (constant, or nothing finite).
                let wide = matches!(f.bits_per_sample, 32 | 64);
                match frame.value_range(&mut DecodeScratch::new()).unwrap() {
                    Some(want) if want.1 > want.0 => assert_eq!((lo, hi), want, "{what}"),
                    _ if wide => assert_eq!((lo, hi), (0.0, 1.0), "{what}"),
                    _ => assert!(lo.is_nan() && hi.is_nan(), "{what}"),
                }
            }
            unsafe { ftl_stack_free(s) };
        }
    }
}

/// A fixed range scales a wide frame the way the Rust reader does.
#[test]
fn a_given_range_scales_as_in_rust() {
    let path = fixture("tff_f32_spp1_p2_none-le.tif");
    let rust = open_rust(&path);
    let s = open_c(&path);
    let range = [-1.0f32, 3.5];
    for i in 0..rust.frame_count() {
        let units = Display {
            range: Some((range[0], range[1])),
        };
        let want = rust_planes(&rust.frame(i).unwrap(), units).unwrap();
        let got = read_c(
            |o, l| unsafe { ftl_read_u16(s, i, range.as_ptr(), o, l) },
            want.len(),
        );
        assert_eq!(got.as_deref(), Ok(&want[..]));
    }
    unsafe { ftl_stack_free(s) };
}

/// The hyperstack fixture's shape, its resolution, and the plane each
/// position lands on.
#[test]
fn a_hyperstack_maps_positions_to_planes() {
    let path = fixture("ij_u16_spp1_p6_hyperstack.tif");
    let rust = open_rust(&path);
    let s = open_c(&path);
    let m = metadata(s);
    assert_eq!(m.format, FTL_METADATA_IMAGEJ);
    assert_eq!(
        (m.channels, m.slices, m.frames),
        (rust.meta.channels, rust.meta.slices, rust.meta.frames)
    );
    assert_eq!(m.channels * m.slices * m.frames, rust.frames.len());

    let mut seen = vec![false; rust.frames.len()];
    for t in 0..m.frames {
        for z in 0..m.slices {
            for c in 0..m.channels {
                let mut i = usize::MAX;
                assert_eq!(
                    unsafe { ftl_plane_index(s, null(), c, z, t, &mut i) },
                    FTL_OK
                );
                assert_eq!(i, t * m.slices * m.channels + z * m.channels + c);
                seen[i] = true;
            }
        }
    }
    assert!(seen.iter().all(|&b| b), "every plane has a position");

    let mut d = std::mem::MaybeUninit::uninit();
    assert_eq!(
        unsafe { ftl_resolve_dimensions(m.channels, m.slices, m.frames, d.as_mut_ptr()) },
        FTL_OK
    );
    let d = unsafe { d.assume_init() };
    assert_eq!(d, resolve_dimensions(m.channels, m.slices, m.frames).into());
    let mut i = 0;
    assert_eq!(
        unsafe { ftl_plane_index(s, &d, d.channels - 1, d.slices - 1, d.frames - 1, &mut i) },
        FTL_OK
    );
    assert_eq!(i, rust.frames.len() - 1);

    // A label the file got wrong is re-read, never re-counted.
    for (c, z, f) in [(100, 1, 3), (3, 4, 5), (2, 1, 1), (1, 7, 1)] {
        let mut d = std::mem::MaybeUninit::uninit();
        assert_eq!(
            unsafe { ftl_resolve_dimensions(c, z, f, d.as_mut_ptr()) },
            FTL_OK
        );
        assert_eq!(
            unsafe { d.assume_init() },
            resolve_dimensions(c, z, f).into()
        );
    }

    refused(
        unsafe { ftl_plane_index(s, null(), m.channels, 0, 0, &mut i) },
        FTL_INVALID_ARGUMENT,
    );
    let too_many = FtlDims {
        channels: m.channels,
        slices: m.slices,
        frames: m.frames + 1,
        triple_axis_warning: false,
    };
    refused(
        unsafe { ftl_plane_index(s, &too_many, 0, 0, m.frames, &mut i) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_plane_index(s, null(), 0, 0, 0, null_mut()) },
        FTL_INVALID_ARGUMENT,
    );
    unsafe { ftl_stack_free(s) };
}

fn options() -> FtlWriterOptions {
    let mut o = std::mem::MaybeUninit::uninit();
    assert_eq!(
        unsafe { ftl_writer_options_default(o.as_mut_ptr()) },
        FTL_OK
    );
    unsafe { o.assume_init() }
}

/// Write `frames` through C, finishing; the file's bytes.
fn write_c<T>(
    path: &Path,
    o: &FtlWriterOptions,
    frames: &[Vec<T>],
    write: unsafe extern "C" fn(*mut FtlWriter, *const T, usize) -> c_int,
) -> Vec<u8> {
    let mut w = null_mut();
    let status = unsafe { ftl_writer_create(c_path(path).as_ptr(), o, &mut w) };
    assert_eq!(status, FTL_OK, "{}", last_error());
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(
            unsafe { write(w, f.as_ptr(), f.len()) },
            FTL_OK,
            "{}",
            last_error()
        );
        assert_eq!(unsafe { ftl_writer_frames_written(w) }, i + 1);
    }
    assert_eq!(unsafe { ftl_writer_finish(w) }, FTL_OK, "{}", last_error());
    std::fs::read(path).unwrap()
}

/// The same frames through the Rust writer, as raw bytes; the file's bytes.
fn write_rust(path: &Path, o: WriterOptions, frames: &[Vec<u8>]) -> Vec<u8> {
    let mut w = TiffWriter::create(path, o).unwrap();
    for f in frames {
        w.write_frame_bytes(f).unwrap();
    }
    w.finish().unwrap();
    std::fs::read(path).unwrap()
}

/// `file` with its OME `UUID` blanked: the one thing that differs between two
/// writes of the same stack.
fn without_uuid(mut file: Vec<u8>) -> Vec<u8> {
    let key = b"urn:uuid:";
    if let Some(at) = file.windows(key.len()).position(|w| w == key) {
        for b in &mut file[at + key.len()..at + key.len() + 36] {
            *b = b'0';
        }
    }
    file
}

/// [`ftl_writer_write_bytes`] in the shape [`write_c`] takes.
unsafe extern "C" fn write_bytes(w: *mut FtlWriter, data: *const u8, len: usize) -> c_int {
    ftl_writer_write_bytes(w, data.cast(), len)
}

fn le_bytes<T: Copy, const N: usize>(v: &[T], to: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|&x| to(x)).collect()
}

/// A 2-channel, 3-slice, 2-timepoint 16-bit hyperstack with every metadata
/// field set, written through C: byte for byte what the Rust writer makes of
/// the same options, and it reads back through C as through Rust.
#[test]
fn an_imagej_stack_written_through_c_is_the_rust_writers() {
    let (w, h, c, z, t) = (23u32, 17u32, 2usize, 3usize, 2usize);
    let frames: Vec<Vec<u16>> = (0..c * z * t)
        .map(|p| {
            (0..w * h)
                .map(|i| ((i * 37 + p as u32 * 1000) % 65536) as u16)
                .collect()
        })
        .collect();
    let unit_c = CString::new("um").unwrap();
    let o = FtlWriterOptions {
        width: w,
        height: h,
        sample_type: FTL_TYPE_U16,
        compression: FTL_COMPRESSION_DEFLATE,
        compression_level: 9,
        predictor: true,
        rows_per_strip: 5,
        metadata_format: FTL_METADATA_IMAGEJ,
        mode: FTL_MODE_COMPOSITE,
        channels: c,
        slices: z,
        unit: unit_c.as_ptr(),
        pixel_width: 0.25,
        pixel_height: 0.5,
        spacing: 2.0,
        calibration: [-3.0, 0.5],
        range: [100.0, 60000.0],
        fps: 7.5,
        frame_interval_s: 0.2,
        loop_playback: 1,
        ..options()
    };
    let (pc, pr) = (temp("ij_c.tif"), temp("ij_rust.tif"));
    let from_c = write_c(&pc, &o, &frames, ftl_writer_write_u16);
    let rust_opts = WriterOptions::new(w, h, SampleType::U16)
        .compression(Compression::Deflate)
        .compression_level(9)
        .predictor(true)
        .rows_per_strip(5)
        .metadata(
            StackMetaWrite::new(c, z)
                .mode(DisplayMode::Composite)
                .unit("um")
                .pixel_size(0.25, 0.5)
                .spacing(2.0)
                .calibration(-3.0, 0.5)
                .range(100.0, 60000.0)
                .fps(7.5)
                .frame_interval_s(0.2)
                .loop_playback(true),
        );
    let as_bytes: Vec<Vec<u8>> = frames
        .iter()
        .map(|f| le_bytes(f, u16::to_le_bytes))
        .collect();
    assert!(
        from_c == write_rust(&pr, rust_opts, &as_bytes),
        "the same file"
    );

    let s = open_c(&pc);
    let rust = open_rust(&pc);
    assert_eq!(unsafe { ftl_frame_count(s) }, c * z * t);
    for (i, want) in frames.iter().enumerate() {
        let got = read_c(
            |o, l| unsafe { ftl_read_u16(s, i, null(), o, l) },
            want.len(),
        );
        assert_eq!(got.as_deref(), Ok(&want[..]), "frame {i}");
    }
    let m = metadata(s);
    same_metadata(&m, &FtlMetadata::from(&rust.meta));
    assert_eq!((m.channels, m.slices, m.frames), (c, z, t));
    assert_eq!(
        (m.format, m.mode),
        (FTL_METADATA_IMAGEJ, FTL_MODE_COMPOSITE)
    );
    assert!((m.pixel_width - 0.25).abs() < 1e-9 && (m.pixel_height - 0.5).abs() < 1e-9);
    assert_eq!((m.spacing, m.calibration, m.fps), (2.0, [-3.0, 0.5], 7.5));
    assert_eq!((m.frame_interval_s, m.loop_playback), (0.2, 1));
    assert_eq!(unit(s), rust.meta.unit.clone().unwrap());
    let mut info = std::mem::MaybeUninit::uninit();
    assert_eq!(unsafe { ftl_frame_info(s, 0, info.as_mut_ptr()) }, FTL_OK);
    let info = unsafe { info.assume_init() };
    assert_eq!(
        (info.compression, info.predictor, info.rows_per_strip),
        (FTL_COMPRESSION_DEFLATE, 2, 5)
    );
    unsafe { ftl_stack_free(s) };
    let _ = std::fs::remove_file(pc);
    let _ = std::fs::remove_file(pr);
}

/// OME, float, named channels: the same file as the Rust writer's, and the
/// names land in the OME-XML.
#[test]
fn an_ome_stack_with_named_channels_matches_rust() {
    let (w, h) = (16u32, 9u32);
    let frames: Vec<Vec<f32>> = (0..4)
        .map(|p| {
            (0..w * h)
                .map(|i| i as f32 * 0.5 - p as f32 * 3.25)
                .collect()
        })
        .collect();
    let names = [CString::new("DAPI").unwrap(), CString::new("GFP").unwrap()];
    let name_ptrs = [names[0].as_ptr(), names[1].as_ptr()];
    let colors = [0u8, 0, 255, 0, 255, 0];
    let o = FtlWriterOptions {
        width: w,
        height: h,
        sample_type: FTL_TYPE_F32,
        compression: FTL_COMPRESSION_LZW,
        predictor: true,
        metadata_format: FTL_METADATA_OME,
        mode: FTL_MODE_COMPOSITE,
        channels: 2,
        pixel_width: 0.1,
        pixel_height: 0.1,
        channel_names: name_ptrs.as_ptr(),
        channel_colors: colors.as_ptr(),
        named_channels: 2,
        ..options()
    };
    let (pc, pr) = (temp("ome_c.tif"), temp("ome_rust.tif"));
    let from_c = write_c(&pc, &o, &frames, ftl_writer_write_f32);
    let rust_opts = WriterOptions::new(w, h, SampleType::F32)
        .compression(Compression::Lzw)
        .predictor(true)
        .metadata_format(MetadataFormat::Ome)
        .metadata(
            StackMetaWrite::new(2, 1)
                .mode(DisplayMode::Composite)
                .pixel_size(0.1, 0.1)
                .channel("DAPI", [0, 0, 255])
                .channel("GFP", [0, 255, 0]),
        );
    let as_bytes: Vec<Vec<u8>> = frames
        .iter()
        .map(|f| le_bytes(f, f32::to_le_bytes))
        .collect();
    let from_rust = write_rust(&pr, rust_opts, &as_bytes);
    assert!(
        without_uuid(from_c) == without_uuid(from_rust),
        "the same file but its UUID"
    );

    let s = open_c(&pc);
    let m = metadata(s);
    assert_eq!((m.format, m.channels, m.frames), (FTL_METADATA_OME, 2, 2));
    let d = description(s);
    assert!(d.contains("DAPI") && d.contains("GFP"), "{d}");
    for (i, want) in frames.iter().enumerate() {
        let got = read_c(|o, l| unsafe { ftl_read_f32(s, i, o, l) }, want.len());
        assert_eq!(got.as_deref(), Ok(&want[..]), "frame {i}");
    }
    unsafe { ftl_stack_free(s) };
    let _ = std::fs::remove_file(pc);
    let _ = std::fs::remove_file(pr);
}

/// The other layouts and types: planar RGB, CMYK, signed 16-bit through raw
/// bytes, f64, forced BigTIFF, a verbatim description — each the Rust
/// writer's file, each read back through C.
#[test]
fn every_layout_and_type_matches_rust() {
    let (w, h) = (11u32, 6u32);
    let n = (w * h) as usize;
    let rgb: Vec<Vec<u8>> = (0..2)
        .map(|p| (0..3 * n).map(|i| (i * 7 + p * 50) as u8).collect())
        .collect();
    let cmyk: Vec<Vec<u8>> = vec![(0..4 * n).map(|i| (i * 13) as u8).collect()];
    let signed: Vec<Vec<u8>> = vec![le_bytes(
        &(0..n).map(|i| i as i16 * 97 - 3000).collect::<Vec<_>>(),
        i16::to_le_bytes,
    )];
    let doubles: Vec<Vec<f64>> = vec![(0..n).map(|i| i as f64 / 7.0 - 1.0).collect()];
    let text = CString::new("a verbatim description").unwrap();

    let p = |tag: &str| {
        (
            temp(&format!("{tag}_c.tif")),
            temp(&format!("{tag}_rust.tif")),
        )
    };

    // Planar RGB, PackBits.
    let (pc, pr) = p("rgb");
    let o = FtlWriterOptions {
        width: w,
        height: h,
        sample_type: FTL_TYPE_U8,
        samples_per_pixel: 3,
        planar: true,
        compression: FTL_COMPRESSION_PACKBITS,
        ..options()
    };
    let from_c = write_c(&pc, &o, &rgb, ftl_writer_write_u8);
    let ro = WriterOptions::new(w, h, SampleType::U8)
        .samples_per_pixel(3)
        .planar(true)
        .compression(Compression::PackBits);
    assert!(from_c == write_rust(&pr, ro, &rgb));
    let s = open_c(&pc);
    let mut info = std::mem::MaybeUninit::uninit();
    assert_eq!(unsafe { ftl_frame_info(s, 0, info.as_mut_ptr()) }, FTL_OK);
    let info = unsafe { info.assume_init() };
    assert!(info.rgb && info.planar && !info.cmyk);
    for (i, want) in rgb.iter().enumerate() {
        // Planar in, planes out: the same order.
        let got = read_c(|o, l| unsafe { ftl_read_u8(s, i, o, l) }, want.len());
        assert_eq!(got.as_deref(), Ok(&want[..]));
    }
    unsafe { ftl_stack_free(s) };

    // CMYK, interleaved: planes out, and RGB through the conversion.
    let (pc, pr) = p("cmyk");
    let o = FtlWriterOptions {
        width: w,
        height: h,
        sample_type: FTL_TYPE_U8,
        samples_per_pixel: 4,
        cmyk: true,
        ..options()
    };
    let from_c = write_c(&pc, &o, &cmyk, ftl_writer_write_u8);
    let ro = WriterOptions::new(w, h, SampleType::U8)
        .samples_per_pixel(4)
        .cmyk(true);
    assert!(from_c == write_rust(&pr, ro, &cmyk));
    let s = open_c(&pc);
    let rust = open_rust(&pc);
    let got = read_c(|o, l| unsafe { ftl_read_u8(s, 0, o, l) }, 4 * n).unwrap();
    let planar: Vec<u8> = (0..4)
        .flat_map(|k| cmyk[0].iter().skip(k).step_by(4).copied())
        .collect();
    assert_eq!(got, planar, "interleaved in, planes out");
    let got = read_c(|o, l| unsafe { ftl_read_rgb_u8(s, 0, o, l) }, 3 * n).unwrap();
    assert_eq!(got, rust_planes(&rust.frame(0).unwrap(), CmykRgb8).unwrap());
    unsafe { ftl_stack_free(s) };

    // Signed 16-bit, through raw bytes, ZSTD where this build has it.
    let (pc, pr) = p("i16");
    let zstd = cfg!(feature = "codec-zstd");
    let o = FtlWriterOptions {
        width: w,
        height: h,
        sample_type: FTL_TYPE_I16,
        compression: if zstd {
            FTL_COMPRESSION_ZSTD
        } else {
            FTL_COMPRESSION_DEFLATE
        },
        predictor: true,
        ..options()
    };
    let from_c = write_c(&pc, &o, &signed, write_bytes);
    let ro = WriterOptions::new(w, h, SampleType::I16)
        .compression(if zstd {
            Compression::Zstd
        } else {
            Compression::Deflate
        })
        .predictor(true);
    assert!(from_c == write_rust(&pr, ro, &signed));
    let s = open_c(&pc);
    let rust = open_rust(&pc);
    let got = read_c(|o, l| unsafe { ftl_read_u16(s, 0, null(), o, l) }, n);
    let want = rust_planes(&rust.frame(0).unwrap(), Display { range: None }).unwrap();
    assert_eq!(got.as_deref(), Ok(&want[..]));
    unsafe { ftl_stack_free(s) };

    // f64 in a forced BigTIFF with a verbatim description.
    let (pc, pr) = p("f64");
    let o = FtlWriterOptions {
        width: w,
        height: h,
        sample_type: FTL_TYPE_F64,
        bigtiff: true,
        description: text.as_ptr(),
        ..options()
    };
    let from_c = write_c(&pc, &o, &doubles, ftl_writer_write_f64);
    let ro = WriterOptions::new(w, h, SampleType::F64)
        .bigtiff(true)
        .description("a verbatim description");
    let as_bytes: Vec<Vec<u8>> = doubles
        .iter()
        .map(|f| le_bytes(f, f64::to_le_bytes))
        .collect();
    assert!(from_c == write_rust(&pr, ro, &as_bytes));
    let s = open_c(&pc);
    assert!(unsafe { ftl_stack_is_bigtiff(s) });
    assert_eq!(description(s), "a verbatim description");
    let got = read_c(|o, l| unsafe { ftl_read_f32(s, 0, o, l) }, n);
    let want: Vec<f32> = doubles[0].iter().map(|&v| v as f32).collect();
    assert_eq!(got.as_deref(), Ok(&want[..]));
    unsafe { ftl_stack_free(s) };

    for tag in ["rgb", "cmyk", "i16", "f64"] {
        let (pc, pr) = p(tag);
        let _ = (std::fs::remove_file(pc), std::fs::remove_file(pr));
    }
}

/// A string cut short is cut between characters, so C always gets valid
/// UTF-8: a `µ` (two bytes) that does not fit is left out whole.
#[test]
fn a_string_cut_short_is_still_utf8() {
    let opts = WriterOptions::new(2, 2, crate::SampleType::U8).description("ab\u{b5}m and more");
    let mut w = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    w.write_frame_u8(&[0; 4]).unwrap();
    let bytes = w.finish().unwrap().into_inner();
    let s = open_c_bytes(&bytes);
    let full = description(s);
    assert!(full.starts_with("ab\u{b5}m"), "{full:?}");
    // cap 4 leaves room for 3 bytes: "ab" and the first byte of the µ.
    for (cap, want) in [(3, "ab"), (4, "ab"), (5, "ab\u{b5}")] {
        let mut buf = vec![0x55u8; cap];
        assert_eq!(
            unsafe { ftl_description(s, buf.as_mut_ptr().cast(), cap) },
            full.len() as isize
        );
        let got = CStr::from_bytes_until_nul(&buf).unwrap();
        assert_eq!(got.to_str(), Ok(want), "cap {cap}");
    }
    unsafe { ftl_stack_free(s) };
}

/// The snprintf convention, at every edge.
#[test]
fn strings_follow_the_snprintf_convention() {
    let s = open_c(&fixture("ij_u16_spp1_p6_hyperstack.tif"));
    let full = description(s);
    assert!(full.len() > 8);
    let len = full.len() as isize;
    assert_eq!(unsafe { ftl_description(s, null_mut(), 0) }, len);
    let mut buf = [0x55u8; 6];
    assert_eq!(
        unsafe { ftl_description(s, buf.as_mut_ptr().cast(), 0) },
        len
    );
    assert_eq!(buf, [0x55; 6], "cap 0 writes nothing");
    assert_eq!(
        unsafe { ftl_description(s, buf.as_mut_ptr().cast(), 5) },
        len
    );
    // A NULL buffer with room claimed is refused rather than ignored.
    assert_eq!(
        unsafe { ftl_description(s, null_mut(), 5) },
        -(FTL_INVALID_ARGUMENT as isize)
    );
    assert_eq!(&buf[..4], &full.as_bytes()[..4]);
    assert_eq!(buf[4], 0, "cut short, still terminated");
    assert_eq!(buf[5], 0x55, "nothing past cap");
    unsafe { ftl_stack_free(s) };

    // None at all: empty, and length 0.
    let s = open_c(&fixture("tff_u16_spp1_p2_none-le.tif"));
    let mut buf = [0x55u8; 4];
    assert_eq!(
        unsafe { ftl_metadata_unit(s, buf.as_mut_ptr().cast(), buf.len()) },
        0
    );
    assert_eq!(buf[0], 0);
    unsafe { ftl_stack_free(s) };
    // A NULL stack is an invalid argument, with a reason.
    assert_eq!(
        unsafe { ftl_description(null(), buf.as_mut_ptr().cast(), buf.len()) },
        -(FTL_INVALID_ARGUMENT as isize)
    );
    assert!(last_error().contains("NULL"), "{}", last_error());
    assert_eq!(
        unsafe { ftl_metadata_unit(null(), null_mut(), 0) },
        -(FTL_INVALID_ARGUMENT as isize)
    );
}

/// What C can say and Rust cannot, and what neither accepts, comes back as a
/// status and a reason — on the reading side.
#[test]
fn bad_reads_are_refused_with_a_reason() {
    let mut s = null_mut();
    refused(
        unsafe { ftl_open_bytes(b"II".as_ptr().cast(), 2, null_mut()) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_open_bytes(null(), 10, &mut s) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_open_bytes(b"x".as_ptr().cast(), usize::MAX, &mut s) },
        FTL_INVALID_ARGUMENT,
    );
    let not_tiff = b"%PDF-1.7 this is not a TIFF";
    refused(
        unsafe { ftl_open_bytes(not_tiff.as_ptr().cast(), not_tiff.len(), &mut s) },
        FTL_NOT_TIFF,
    );
    assert!(s.is_null());
    let bytes = std::fs::read(fixture("tff_u16_spp1_p2_none-le.tif")).unwrap();
    refused(
        unsafe { ftl_open_bytes(bytes.as_ptr().cast(), 20, &mut s) },
        FTL_FORMAT,
    );

    refused(unsafe { ftl_open(null(), &mut s) }, FTL_INVALID_ARGUMENT);
    let missing = c_path(&temp("does_not_exist.tif"));
    #[cfg(feature = "mmap")]
    {
        let bad_utf8 = [0xffu8, 0xfe, 0];
        refused(unsafe { ftl_open(missing.as_ptr(), &mut s) }, FTL_IO);
        refused(
            unsafe { ftl_open(bad_utf8.as_ptr().cast(), &mut s) },
            FTL_INVALID_ARGUMENT,
        );
        let pdf = temp("not_a.tif");
        std::fs::write(&pdf, not_tiff).unwrap();
        refused(
            unsafe { ftl_open(c_path(&pdf).as_ptr(), &mut s) },
            FTL_NOT_TIFF,
        );
        let _ = std::fs::remove_file(pdf);
    }
    #[cfg(not(feature = "mmap"))]
    refused(
        unsafe { ftl_open(missing.as_ptr(), &mut s) },
        FTL_UNAVAILABLE,
    );
    assert!(s.is_null());

    // NULL handles and outputs.
    let mut info = std::mem::MaybeUninit::uninit();
    let mut n = 0;
    assert_eq!(unsafe { ftl_frame_count(null()) }, 0);
    assert!(
        !unsafe { ftl_stack_is_bigtiff(null()) } && !unsafe { ftl_stack_is_big_endian(null()) }
    );
    refused(
        unsafe { ftl_frame_info(null(), 0, info.as_mut_ptr()) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_metadata(null(), null_mut()) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_sample_count(null(), 0, &mut n) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_read_u16(null(), 0, null(), null_mut(), 0) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_resolve_dimensions(1, 1, 1, null_mut()) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_float_minmax(null(), 0, null_mut(), null_mut()) },
        FTL_INVALID_ARGUMENT,
    );
    unsafe { ftl_stack_free(null_mut()) };

    let s = open_c_bytes(&bytes);
    let count = unsafe { ftl_frame_count(s) };
    refused(
        unsafe { ftl_frame_info(s, 0, null_mut()) },
        FTL_INVALID_ARGUMENT,
    );
    refused(unsafe { ftl_metadata(s, null_mut()) }, FTL_INVALID_ARGUMENT);
    refused(
        unsafe { ftl_sample_count(s, 0, null_mut()) },
        FTL_INVALID_ARGUMENT,
    );

    // An index past the end, everywhere one is taken.
    refused(
        unsafe { ftl_frame_info(s, count, info.as_mut_ptr()) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_sample_count(s, count, &mut n) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_float_minmax(s, count, null_mut(), null_mut()) },
        FTL_INVALID_ARGUMENT,
    );
    assert_eq!(unsafe { ftl_sample_count(s, 0, &mut n) }, FTL_OK);
    let mut out = vec![0u16; n];
    refused(
        unsafe { ftl_read_u16(s, count, null(), out.as_mut_ptr(), n) },
        FTL_INVALID_ARGUMENT,
    );

    // A buffer too small, a NULL one, a range that is not one.
    refused(
        unsafe { ftl_read_u16(s, 0, null(), out.as_mut_ptr(), n - 1) },
        FTL_INVALID_ARGUMENT,
    );
    assert!(last_error().contains(&n.to_string()), "{}", last_error());
    refused(
        unsafe { ftl_read_u16(s, 0, null(), null_mut(), n) },
        FTL_INVALID_ARGUMENT,
    );
    let nan = [f32::NAN, 1.0];
    refused(
        unsafe { ftl_read_u16(s, 0, nan.as_ptr(), out.as_mut_ptr(), n) },
        FTL_INVALID_ARGUMENT,
    );
    // A bigger buffer is fine; only the frame's share is written.
    let mut roomy = vec![7u16; n + 3];
    assert_eq!(
        unsafe { ftl_read_u16(s, 0, null(), roomy.as_mut_ptr(), n + 3) },
        FTL_OK
    );
    assert_eq!(&roomy[n..], &[7, 7, 7]);

    // A 16-bit frame through the 8-bit reader, which refuses it as a frame it
    // does not take, and the float one, which gives the file's own values.
    let mut bytes8 = vec![0u8; 3 * n];
    let mut floats = vec![0f32; n];
    refused(
        unsafe { ftl_read_u8(s, 0, bytes8.as_mut_ptr(), n) },
        FTL_INVALID_ARGUMENT,
    );
    assert_eq!(
        unsafe { ftl_read_f32(s, 0, floats.as_mut_ptr(), n) },
        FTL_OK
    );
    let mut words = vec![0u16; n];
    assert_eq!(
        unsafe { ftl_read_u16(s, 0, null(), words.as_mut_ptr(), n) },
        FTL_OK
    );
    assert!(floats.iter().zip(&words).all(|(&f, &w)| f == w as f32));
    refused(
        unsafe { ftl_read_rgb_u8(s, 0, bytes8.as_mut_ptr(), 3 * n) },
        FTL_INVALID_ARGUMENT,
    );
    unsafe { ftl_stack_free(s) };
}

/// Each kind of Rust error has one status, whichever function it reaches C
/// through.
#[test]
fn every_kind_has_its_status() {
    let of = |kind| status_of(&Error::new(kind, "x"));
    for (kind, want) in [
        (ErrorKind::Io, FTL_IO),
        (ErrorKind::NotTiff, FTL_NOT_TIFF),
        (ErrorKind::Malformed, FTL_FORMAT),
        (ErrorKind::Unsupported, FTL_FORMAT),
        (ErrorKind::Unavailable, FTL_UNAVAILABLE),
        (ErrorKind::TooLarge, FTL_TOO_LARGE),
        (ErrorKind::InvalidInput, FTL_INVALID_ARGUMENT),
        (ErrorKind::Internal, FTL_FAILED),
    ] {
        assert_eq!(of(kind), want, "{kind:?}");
    }
    // The statuses of its own are distinct from each other and from the
    // shared base.
    let own = [FTL_IO, FTL_NOT_TIFF, FTL_FORMAT, FTL_TOO_LARGE];
    assert!(own.iter().all(|&s| s >= status::FIRST_OWN));
    for (i, a) in own.iter().enumerate() {
        assert!(own[i + 1..].iter().all(|b| b != a));
    }
}

/// The header is written by hand: its statuses are read here and held
/// against this module's, so that a status added to one is added to both.
#[test]
fn the_header_has_these_statuses() {
    let header = include_str!("../include/fast_tiff_lib.h");
    let mut defined: Vec<(&str, c_int)> = header
        .lines()
        .filter_map(|l| l.trim().strip_prefix("#define FTL_"))
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            Some((it.next()?, it.next()?.parse().ok()?))
        })
        .collect();
    let first_non_status = defined
        .iter()
        .position(|(name, _)| name.starts_with("SAMPLE_"))
        .expect("the SampleFormat codes follow the statuses");
    defined.truncate(first_non_status);
    assert_eq!(
        defined,
        [
            ("OK", FTL_OK),
            ("CANCELLED", FTL_CANCELLED),
            ("INVALID_ARGUMENT", FTL_INVALID_ARGUMENT),
            ("UNAVAILABLE", FTL_UNAVAILABLE),
            ("FAILED", FTL_FAILED),
            ("IO", FTL_IO),
            ("NOT_TIFF", FTL_NOT_TIFF),
            ("FORMAT", FTL_FORMAT),
            ("TOO_LARGE", FTL_TOO_LARGE),
        ]
    );
}

/// The four failures a C caller meets first, each by its status, through the
/// path and the in-memory entry points both, with the Rust words in
/// `ftl_last_error`.
#[test]
fn opening_says_what_kind_of_failure_it_was() {
    let mut s = null_mut();
    let good = std::fs::read(fixture("tff_u16_spp1_p2_none-le.tif")).unwrap();
    let pdf = b"%PDF-1.7 this is not a TIFF".to_vec();
    let truncated = good[..good.len() / 2].to_vec();
    let cases = [
        (pdf, FTL_NOT_TIFF, "not a TIFF"),
        (truncated, FTL_FORMAT, "out of bounds"),
        (b"II*\0".to_vec(), FTL_FORMAT, "file too small to be a TIFF"),
    ];
    for (bytes, want, says) in &cases {
        refused(
            unsafe { ftl_open_bytes(bytes.as_ptr().cast(), bytes.len(), &mut s) },
            *want,
        );
        assert!(last_error().contains(says), "{}", last_error());
        assert!(s.is_null());
        #[cfg(feature = "mmap")]
        {
            let path = temp("kind_of_failure.tif");
            std::fs::write(&path, bytes).unwrap();
            refused(unsafe { ftl_open(c_path(&path).as_ptr(), &mut s) }, *want);
            assert!(last_error().contains(says), "{}", last_error());
            let _ = std::fs::remove_file(path);
        }
    }

    // A missing file is the operating system's answer, said the way the
    // Rust API says it: what was being done, then why it failed.
    #[cfg(feature = "mmap")]
    {
        let missing = temp("no_such_file.tif");
        let _ = std::fs::remove_file(&missing);
        refused(
            unsafe { ftl_open(c_path(&missing).as_ptr(), &mut s) },
            FTL_IO,
        );
        let why = std::fs::File::open(&missing).unwrap_err();
        assert_eq!(
            last_error(),
            format!("could not open {}: {why}", missing.display())
        );
    }

    // A bad argument never reaches the file.
    refused(
        unsafe { ftl_open_bytes(good.as_ptr().cast(), good.len(), null_mut()) },
        FTL_INVALID_ARGUMENT,
    );
    let st = open_c_bytes(&good);
    let mut n = 0;
    refused(
        unsafe { ftl_sample_count(st, usize::MAX, &mut n) },
        FTL_INVALID_ARGUMENT,
    );
    unsafe { ftl_stack_free(st) };
}

/// A frame too large for the address space is its own status, apart from a
/// damaged file: the fuzz case that declares 2^31 x 2^31 x 4 samples, whose
/// sample count does not fit in a `size_t`.
#[test]
fn a_frame_too_large_to_address_is_too_large() {
    let bytes = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fuzz-regressions/overflow-w2g-h2g-spp4.tif"),
    )
    .unwrap();
    let s = open_c_bytes(&bytes);
    let mut n = 0;
    refused(unsafe { ftl_sample_count(s, 0, &mut n) }, FTL_TOO_LARGE);
    assert!(
        last_error().contains("overflows address space"),
        "{}",
        last_error()
    );
    unsafe { ftl_stack_free(s) };
}

/// The same, on the writing side; and a refused writer leaves no file.
#[test]
fn bad_writes_are_refused_with_a_reason() {
    let path = temp("refused.tif");
    let p = c_path(&path);
    let mut w = null_mut();
    let base = FtlWriterOptions {
        width: 4,
        height: 3,
        ..options()
    };
    let empty = CString::new("").unwrap();
    let bad_utf8 = [0xffu8, 0];
    let one_name = [empty.as_ptr()];

    refused(
        unsafe { ftl_writer_options_default(null_mut()) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_writer_create(p.as_ptr(), &base, null_mut()) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_writer_create(null(), &base, &mut w) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_writer_create(p.as_ptr(), null(), &mut w) },
        FTL_INVALID_ARGUMENT,
    );
    let ij = FtlWriterOptions {
        metadata_format: FTL_METADATA_IMAGEJ,
        ..base
    };
    for broken in [
        FtlWriterOptions {
            sample_type: 42,
            ..base
        },
        FtlWriterOptions {
            compression: 7,
            ..base
        },
        FtlWriterOptions {
            metadata_format: 9,
            ..base
        },
        FtlWriterOptions { mode: 9, ..ij },
        FtlWriterOptions {
            loop_playback: 2,
            ..ij
        },
        FtlWriterOptions { channels: 0, ..ij },
        FtlWriterOptions {
            calibration: [1.0, f64::NAN],
            ..ij
        },
        FtlWriterOptions {
            pixel_width: 0.5,
            ..ij
        },
        FtlWriterOptions {
            fps: f64::INFINITY,
            ..ij
        },
        FtlWriterOptions {
            unit: bad_utf8.as_ptr().cast(),
            ..ij
        },
        FtlWriterOptions {
            named_channels: 1,
            ..ij
        },
        FtlWriterOptions {
            named_channels: 1,
            channel_names: one_name.as_ptr(),
            ..ij
        },
        // What Rust refuses too.
        FtlWriterOptions { width: 0, ..base },
        FtlWriterOptions {
            samples_per_pixel: 3,
            cmyk: true,
            ..base
        },
        FtlWriterOptions {
            description: empty.as_ptr(),
            ..ij
        },
    ] {
        refused(
            unsafe { ftl_writer_create(p.as_ptr(), &broken, &mut w) },
            FTL_INVALID_ARGUMENT,
        );
        assert!(w.is_null());
        assert!(!path.exists(), "a refused writer leaves no file");
    }
    let nowhere = c_path(&temp("no_such_dir").join("x.tif"));
    refused(
        unsafe { ftl_writer_create(nowhere.as_ptr(), &base, &mut w) },
        FTL_IO,
    );

    // Frames of the wrong type or size.
    assert_eq!(
        unsafe { ftl_writer_create(p.as_ptr(), &base, &mut w) },
        FTL_OK
    );
    let frame = [1u16; 12];
    refused(
        unsafe { ftl_writer_write_u8(w, [0u8; 12].as_ptr(), 12) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_writer_write_f32(w, [0f32; 12].as_ptr(), 12) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_writer_write_f64(w, [0f64; 12].as_ptr(), 12) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_writer_write_u16(w, frame.as_ptr(), 11) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_writer_write_u16(w, frame.as_ptr(), usize::MAX) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_writer_write_u16(w, null(), 12) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_writer_write_bytes(w, frame.as_ptr().cast(), 23) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_writer_write_u16(null_mut(), frame.as_ptr(), 12) },
        FTL_INVALID_ARGUMENT,
    );
    assert_eq!(unsafe { ftl_writer_frames_written(w) }, 0);
    // Nothing written: finish refuses, and the handle is gone either way.
    refused(unsafe { ftl_writer_finish(w) }, FTL_INVALID_ARGUMENT);
    refused(
        unsafe { ftl_writer_finish(null_mut()) },
        FTL_INVALID_ARGUMENT,
    );
    assert_eq!(unsafe { ftl_writer_frames_written(null()) }, 0);

    // Three planes do not divide into two channels.
    let two = FtlWriterOptions { channels: 2, ..ij };
    assert_eq!(
        unsafe { ftl_writer_create(p.as_ptr(), &two, &mut w) },
        FTL_OK
    );
    for _ in 0..3 {
        assert_eq!(
            unsafe { ftl_writer_write_u16(w, frame.as_ptr(), 12) },
            FTL_OK
        );
    }
    refused(unsafe { ftl_writer_finish(w) }, FTL_INVALID_ARGUMENT);

    // Abandoned: freed, and NULL is ignored.
    assert_eq!(
        unsafe { ftl_writer_create(p.as_ptr(), &base, &mut w) },
        FTL_OK
    );
    assert_eq!(
        unsafe { ftl_writer_write_u16(w, frame.as_ptr(), 12) },
        FTL_OK
    );
    unsafe { ftl_writer_free(w) };
    unsafe { ftl_writer_free(null_mut()) };
    let _ = std::fs::remove_file(&path);
}

/// The defaults are `WriterOptions::new`'s: the same file either way.
#[test]
fn the_default_options_are_the_writers() {
    let o = FtlWriterOptions {
        width: 5,
        height: 4,
        ..options()
    };
    assert_eq!(o.sample_type, FTL_TYPE_U16);
    let frames = vec![(0..20u16).collect::<Vec<_>>()];
    let (pc, pr) = (temp("default_c.tif"), temp("default_rust.tif"));
    let from_c = write_c(&pc, &o, &frames, ftl_writer_write_u16);
    let as_bytes: Vec<Vec<u8>> = frames
        .iter()
        .map(|f| le_bytes(f, u16::to_le_bytes))
        .collect();
    assert!(from_c == write_rust(&pr, WriterOptions::new(5, 4, SampleType::U16), &as_bytes));
    let _ = (std::fs::remove_file(pc), std::fs::remove_file(pr));
}

/// Parallel decoding is a hint: the pixels do not change.
#[test]
fn parallel_decode_changes_nothing_but_speed() {
    let path = fixture("tff_u16_spp1_p2_zip-rps4.tif");
    let s = open_c(&path);
    let mut n = 0;
    assert_eq!(unsafe { ftl_sample_count(s, 0, &mut n) }, FTL_OK);
    let serial = read_c(|o, l| unsafe { ftl_read_u16(s, 0, null(), o, l) }, n);
    ftl_set_parallel_decode(true);
    let parallel = read_c(|o, l| unsafe { ftl_read_u16(s, 0, null(), o, l) }, n);
    ftl_set_parallel_decode(false);
    assert_eq!(serial, parallel);
    unsafe { ftl_stack_free(s) };
}

#[test]
fn the_version_is_the_crates() {
    let v = unsafe { CStr::from_ptr(ftl_version()) };
    assert_eq!(v.to_str().unwrap(), env!("CARGO_PKG_VERSION"));
}

/// Review findings, each a refusal that used to be an answer.
#[test]
fn the_reviewed_edges_are_refused() {
    // A writer geometry whose frame overflows: refused, and no file left.
    let path = temp("overflow.tif");
    let p = c_path(&path);
    let o = FtlWriterOptions {
        width: 968_973_220,
        height: 384_773,
        samples_per_pixel: 49_477,
        sample_type: FTL_TYPE_U8,
        ..options()
    };
    let mut w = null_mut();
    let status = unsafe { ftl_writer_create(p.as_ptr(), &o, &mut w) };
    refused(status, FTL_TOO_LARGE);
    assert!(last_error().contains("overflows"), "{}", last_error());
    assert!(w.is_null());
    assert!(!path.exists(), "a refused writer left a file behind");

    // Dimensions with no product to keep.
    let mut d = std::mem::MaybeUninit::<FtlDims>::uninit();
    for (c, z, t) in [(0, 1, 1), (1, 0, 1), (1, 1, 0), (usize::MAX, 2, 1)] {
        refused(
            unsafe { ftl_resolve_dimensions(c, z, t, d.as_mut_ptr()) },
            FTL_INVALID_ARGUMENT,
        );
    }
    assert_eq!(
        unsafe { ftl_resolve_dimensions(2, 3, 4, d.as_mut_ptr()) },
        FTL_OK
    );
}

/// One 4 x 2 frame, written in memory by the Rust writer.
fn one_frame(
    sample_type: crate::encode::SampleType,
    write: impl FnOnce(&mut TiffWriter<std::io::Cursor<Vec<u8>>>) -> crate::Result<()>,
) -> Vec<u8> {
    let mut w = TiffWriter::new(
        std::io::Cursor::new(Vec::new()),
        WriterOptions::new(4, 2, sample_type),
    )
    .unwrap();
    write(&mut w).unwrap();
    w.finish().unwrap().into_inner()
}

/// `bytes`, a little-endian classic TIFF, with each entry for `tag` that
/// holds the one SHORT `from` changed to hold `to`: a file the writer would
/// not make.
fn with_short(mut bytes: Vec<u8>, tag: u16, from: u16, to: u16) -> Vec<u8> {
    let mut entry = tag.to_le_bytes().to_vec();
    entry.extend_from_slice(&[0x03, 0x00, 0x01, 0, 0, 0]);
    entry.extend_from_slice(&from.to_le_bytes());
    let mut at = 0;
    while let Some(i) = bytes[at..].windows(entry.len()).position(|w| w == entry) {
        let i = at + i;
        bytes[i + 8..i + 10].copy_from_slice(&to.to_le_bytes());
        at = i + entry.len();
    }
    assert!(at > 0, "no entry for tag {tag} holding {from}");
    bytes
}

/// 4-bit samples are read by the 8-bit, the float and the exact readers, so
/// the 16-bit display reader refusing one is the call's mistake, as an 8-bit
/// reader handed a 16-bit frame is — not a depth the library has no code for.
#[test]
fn a_4_bit_frame_through_the_16_bit_reader_is_the_wrong_reader() {
    use crate::encode::SampleType;
    // Rewritten from 8 bits a sample to 4: the first four bytes of the strip
    // are then the eight indices 0 to 7, two to a byte.
    let packed = [0x01, 0x23, 0x45, 0x67, 0, 0, 0, 0];
    let bytes = with_short(
        one_frame(SampleType::U8, |w| w.write_frame_u8(&packed)),
        258,
        8,
        4,
    );
    let s = open_c_bytes(&bytes);
    let st = unsafe { &(*s).inner };
    let f = &st.frames[0];
    assert_eq!(f.bits_per_sample, 4);
    let want: Vec<u8> = (0..8).collect();

    let got = read_c(|o, l| unsafe { ftl_read_u8(s, 0, o, l) }, 8);
    assert_eq!(got.as_deref(), Ok(&want[..]));
    let got = read_c(|o, l| unsafe { ftl_read_f32(s, 0, o, l) }, 8);
    let floats: Vec<f32> = want.iter().map(|&i| i as f32).collect();
    assert_eq!(got.as_deref(), Ok(&floats[..]));
    // The exact reads take them too: indices one per byte, as FTL_TYPE_U8.
    assert_eq!(sample_type_c(s, 0), Ok(FTL_TYPE_U8));
    assert_eq!(stored_as::<u8>(s, 0, 8), want);
    let got = read_c(|o, l| unsafe { ftl_read_f64(s, 0, o, l) }, 8);
    let doubles: Vec<f64> = want.iter().map(|&i| f64::from(i)).collect();
    assert_eq!(got.as_deref(), Ok(&doubles[..]));

    let mut words = [0u16; 8];
    refused(
        unsafe { ftl_read_u16(s, 0, null(), words.as_mut_ptr(), words.len()) },
        FTL_INVALID_ARGUMENT,
    );
    assert!(
        last_error().contains("ftl_read_u8") && last_error().contains("ftl_read_f32"),
        "{}",
        last_error()
    );
    // The Rust read says the same, by kind.
    let frame = st.frame(0).unwrap();
    let e = rust_planes(&frame, Display { range: None }).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidInput, "{e:#}");
    unsafe { ftl_stack_free(s) };
}

/// ZSTD in a build without the codec is the build's limit, not the file's
/// fault: FTL_UNAVAILABLE from every reader and from the writer. What a call
/// would refuse even with the codec, it refuses for that, with that status.
#[cfg(not(feature = "codec-zstd"))]
#[test]
fn zstd_without_the_codec_is_unavailable() {
    use crate::encode::SampleType;
    // Compression rewritten from 1 (none) to 50000, ZSTD.
    let zstd = |bytes| with_short(bytes, 259, 1, 50000);

    let bytes = zstd(one_frame(SampleType::U8, |w| w.write_frame_u8(&[7; 8])));
    let s = open_c_bytes(&bytes);
    let mut out = [0u8; 8];
    refused(
        unsafe { ftl_read_u8(s, 0, out.as_mut_ptr(), out.len()) },
        FTL_UNAVAILABLE,
    );
    assert!(last_error().contains("codec-zstd"), "{}", last_error());
    // A buffer too small is the caller's mistake whatever the codec: it is
    // checked before anything is decoded.
    refused(
        unsafe { ftl_read_u8(s, 0, out.as_mut_ptr(), 2) },
        FTL_INVALID_ARGUMENT,
    );
    unsafe { ftl_stack_free(s) };

    // So is a frame the reader called does not take.
    let bytes = zstd(one_frame(SampleType::U16, |w| w.write_frame_u16(&[7; 8])));
    let s = open_c_bytes(&bytes);
    refused(
        unsafe { ftl_read_u8(s, 0, out.as_mut_ptr(), out.len()) },
        FTL_INVALID_ARGUMENT,
    );
    let mut words = [0u16; 8];
    refused(
        unsafe { ftl_read_u16(s, 0, null(), words.as_mut_ptr(), words.len()) },
        FTL_UNAVAILABLE,
    );
    unsafe { ftl_stack_free(s) };

    // A float frame's range needs the frame decoded, so it is unavailable too.
    let bytes = zstd(one_frame(SampleType::F32, |w| w.write_frame_f32(&[0.5; 8])));
    let s = open_c_bytes(&bytes);
    let (mut lo, mut hi) = (0f32, 0f32);
    refused(
        unsafe { ftl_float_minmax(s, 0, &mut lo, &mut hi) },
        FTL_UNAVAILABLE,
    );
    assert!(last_error().contains("codec-zstd"), "{}", last_error());
    let mut floats = [0f32; 8];
    refused(
        unsafe { ftl_read_f32(s, 0, floats.as_mut_ptr(), floats.len()) },
        FTL_UNAVAILABLE,
    );
    unsafe { ftl_stack_free(s) };

    // Nor can it be written, which the writer says before making the file.
    let path = temp("zstd_without_the_codec.tif");
    let o = FtlWriterOptions {
        width: 4,
        height: 2,
        sample_type: FTL_TYPE_U8,
        compression: FTL_COMPRESSION_ZSTD,
        ..options()
    };
    let mut w = null_mut();
    refused(
        unsafe { ftl_writer_create(c_path(&path).as_ptr(), &o, &mut w) },
        FTL_UNAVAILABLE,
    );
    assert!(last_error().contains("codec-zstd"), "{}", last_error());
    assert!(w.is_null());
    assert!(!path.exists(), "a refused writer left a file behind");
    // Options the writer refuses whatever the codec are refused first.
    let o = FtlWriterOptions { width: 0, ..o };
    refused(
        unsafe { ftl_writer_create(c_path(&path).as_ptr(), &o, &mut w) },
        FTL_INVALID_ARGUMENT,
    );
    assert!(!path.exists(), "a refused writer left a file behind");
}

/// A stack written in memory by the Rust writer: `frames` frames of `side` x
/// `side` 16- or 32-bit samples, every frame different, LZW in strips of 16
/// rows so a frame is many strips.
fn lzw_stack(st: crate::encode::SampleType, side: u32, frames: usize) -> Vec<u8> {
    let opts = WriterOptions::new(side, side, st)
        .compression(Compression::Lzw)
        .rows_per_strip(16);
    let mut w = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    let n = (side * side) as usize;
    for f in 0..frames {
        let value = |i: usize| ((i * 7 + f * 1013) % 4099 + (i / side as usize) % 17) as u32;
        let px: Vec<u8> = match st.bytes() {
            2 => (0..n)
                .flat_map(|i| (value(i) as u16).to_le_bytes())
                .collect(),
            _ => (0..n)
                .flat_map(|i| (value(i) * 1001).to_le_bytes())
                .collect(),
        };
        w.write_frame_bytes(&px).unwrap();
    }
    w.finish().unwrap().into_inner()
}

/// The readers decode straight into the caller's buffer, so it has to be
/// aligned for the values written into it. One that is not is refused, as a
/// NULL one is, with nothing written; before, it was undefined behaviour.
#[test]
fn a_misaligned_buffer_is_refused_with_nothing_written() {
    use crate::encode::SampleType;
    let n = 64;
    // Room for every read below from `base`, which is one byte past a 4-byte
    // boundary: aligned for no value wider than a byte.
    let mut raw = vec![0xa5u8; 4 * 3 * n + 8];
    let at = raw.as_mut_ptr().align_offset(4) + 1;
    let base = unsafe { raw.as_mut_ptr().add(at) };

    let bytes = lzw_stack(SampleType::U16, 8, 1);
    let s = open_c_bytes(&bytes);
    refused(
        unsafe { ftl_read_u16(s, 0, null(), base.cast(), n) },
        FTL_INVALID_ARGUMENT,
    );
    assert!(last_error().contains("aligned"), "{}", last_error());
    refused(
        unsafe { ftl_read_f32(s, 0, base.cast(), n) },
        FTL_INVALID_ARGUMENT,
    );
    assert!(raw.iter().all(|&b| b == 0xa5), "a refused read wrote");
    // The same buffer one byte earlier is aligned for both, and reads.
    let aligned = unsafe { base.sub(1) };
    assert_eq!(
        unsafe { ftl_read_u16(s, 0, null(), aligned.cast(), n) },
        FTL_OK
    );
    assert_eq!(unsafe { ftl_read_f32(s, 0, aligned.cast(), n) }, FTL_OK);
    unsafe { ftl_stack_free(s) };

    // A CMYK frame the 16-bit RGB reader takes, so only the alignment stands
    // in its way.
    let opts = WriterOptions::new(8, 8, SampleType::U8)
        .samples_per_pixel(4)
        .cmyk(true)
        .compression(Compression::Lzw);
    let mut w = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    let inks: Vec<u8> = (0..4 * n).map(|i| (i * 13) as u8).collect();
    w.write_frame_u8(&inks).unwrap();
    let s = open_c_bytes(&w.finish().unwrap().into_inner());
    raw.fill(0xa5);
    refused(
        unsafe { ftl_read_rgb_u16(s, 0, base.cast(), 3 * n) },
        FTL_INVALID_ARGUMENT,
    );
    assert!(last_error().contains("aligned"), "{}", last_error());
    assert!(raw.iter().all(|&b| b == 0xa5), "a refused read wrote");
    assert_eq!(
        unsafe { ftl_read_rgb_u16(s, 0, aligned.cast(), 3 * n) },
        FTL_OK
    );
    // A byte is aligned wherever it starts: the 8-bit readers take an odd
    // address.
    assert_eq!(base as usize % 2, 1);
    let mut want = vec![0u8; 3 * n];
    assert_eq!(
        unsafe { ftl_read_rgb_u8(s, 0, want.as_mut_ptr(), want.len()) },
        FTL_OK
    );
    raw.fill(0xa5);
    assert_eq!(unsafe { ftl_read_rgb_u8(s, 0, base, 3 * n) }, FTL_OK);
    assert_eq!(
        unsafe { std::slice::from_raw_parts(base, 3 * n) },
        &want[..]
    );
    let mut want = vec![0u8; 4 * n];
    assert_eq!(
        unsafe { ftl_read_u8(s, 0, want.as_mut_ptr(), want.len()) },
        FTL_OK
    );
    assert_eq!(unsafe { ftl_read_u8(s, 0, base, 4 * n) }, FTL_OK);
    assert_eq!(
        unsafe { std::slice::from_raw_parts(base, 4 * n) },
        &want[..]
    );
    unsafe { ftl_stack_free(s) };
}

/// Scratch a stack holds for its readers: how many, and how many bytes.
fn pooled(s: *const FtlStack) -> (usize, usize) {
    let pool = unsafe { (*s).scratch.lock().unwrap() };
    (pool.len(), pool.iter().map(DecodeScratch::held_bytes).sum())
}

/// Reads one after another share one scratch, kept from call to call: a
/// compressed frame read again decodes through what the last read left.
#[test]
fn reads_one_at_a_time_keep_one_scratch() {
    let mut bytes = lzw_stack(crate::encode::SampleType::U32, 64, 4);
    // Frame 3's first strip every byte 0xFF: codes past any table, which LZW
    // refuses once decoding has begun.
    let f = TiffStack::from_bytes(bytes.clone()).unwrap().frames[3].clone();
    let (at, len) = (f.strip_offsets[0] as usize, f.strip_byte_counts[0] as usize);
    bytes[at..at + len].fill(0xff);
    let s = open_c_bytes(&bytes);
    assert_eq!(pooled(s), (0, 0), "nothing before the first read");
    let n = 64 * 64;
    let mut out = vec![0u16; n];
    let mut floats = vec![0f32; n];
    let mut doubles = vec![0f64; n];
    let mut words = vec![0u32; n];
    // A refused read takes no scratch at all. The pool is still empty, so a
    // scratch taken and given back would be left behind in it.
    refused(
        unsafe { ftl_read_u16(s, 0, null(), out.as_mut_ptr(), n - 1) },
        FTL_INVALID_ARGUMENT,
    );
    let mut bytes8 = vec![0u8; n];
    refused(
        unsafe { ftl_read_u8(s, 0, bytes8.as_mut_ptr(), n) },
        FTL_INVALID_ARGUMENT,
    );
    // A type other than the frame's, even one of the same size.
    refused(
        unsafe { ftl_read_stored(s, 0, FTL_TYPE_I32, words.as_mut_ptr().cast(), n) },
        FTL_INVALID_ARGUMENT,
    );
    assert_eq!(pooled(s), (0, 0), "a refused read took a scratch");
    for i in 0..3 {
        assert_eq!(
            unsafe { ftl_read_u16(s, i, null(), out.as_mut_ptr(), n) },
            FTL_OK
        );
        assert_eq!(
            unsafe { ftl_read_f32(s, i, floats.as_mut_ptr(), n) },
            FTL_OK
        );
        assert_eq!(
            unsafe { ftl_float_minmax(s, i, null_mut(), null_mut()) },
            FTL_OK
        );
        assert_eq!(
            unsafe { ftl_read_f64(s, i, doubles.as_mut_ptr(), n) },
            FTL_OK
        );
        assert_eq!(
            unsafe { ftl_read_stored(s, i, FTL_TYPE_U32, words.as_mut_ptr().cast(), n) },
            FTL_OK
        );
    }
    let (count, held) = pooled(s);
    assert_eq!(count, 1, "one scratch for reads one at a time");
    assert!(held > 0, "an LZW strip went through it");
    // A read that fails while decoding gives its scratch back, whichever
    // reader it was.
    refused(
        unsafe { ftl_read_u16(s, 3, null(), out.as_mut_ptr(), n) },
        FTL_FORMAT,
    );
    assert_eq!(pooled(s).0, 1, "a failed u16 read lost its scratch");
    refused(
        unsafe { ftl_read_f32(s, 3, floats.as_mut_ptr(), n) },
        FTL_FORMAT,
    );
    assert_eq!(pooled(s).0, 1, "a failed f32 read lost its scratch");
    refused(
        unsafe { ftl_float_minmax(s, 3, null_mut(), null_mut()) },
        FTL_FORMAT,
    );
    assert_eq!(pooled(s).0, 1, "a failed minmax lost its scratch");
    refused(
        unsafe { ftl_read_f64(s, 3, doubles.as_mut_ptr(), n) },
        FTL_FORMAT,
    );
    assert_eq!(pooled(s).0, 1, "a failed f64 read lost its scratch");
    refused(
        unsafe { ftl_read_stored(s, 3, FTL_TYPE_U32, words.as_mut_ptr().cast(), n) },
        FTL_FORMAT,
    );
    assert_eq!(pooled(s).0, 1, "a failed stored read lost its scratch");
    unsafe { ftl_stack_free(s) };
}

/// The send-able form of a stack handle, for a test's threads.
#[derive(Clone, Copy)]
struct Shared(*const FtlStack);
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// Four threads reading one stack at once, every reader and frame, two of
/// them decoding across cores (the frames are large enough for that): each
/// gets exactly what a serial read alone gets, and the stack ends up holding
/// a scratch for each read that was in flight at once, never more. 16-bit
/// samples decode straight into the buffer; 32-bit ones shown as `u16` with
/// no range are assembled in the scratch first, and have a range to find.
#[test]
fn four_threads_read_one_stack_at_once() {
    for st in [
        crate::encode::SampleType::U16,
        crate::encode::SampleType::U32,
    ] {
        four_threads_read(st);
    }
}

/// What a serial read of one frame gives, through each reader.
struct Want {
    words: Vec<u16>,
    floats: Vec<u32>,
    range: [u32; 2],
    doubles: Vec<u64>,
    stored: Vec<u8>,
}

fn four_threads_read(st: crate::encode::SampleType) {
    const FRAMES: usize = 2;
    // Each thread reads every frame twice, through every reader.
    const READS: usize = 2 * FRAMES;
    let side = 1024u32;
    let n = (side * side) as usize;
    assert!(
        n >= crate::PARALLEL_MIN_PIXELS,
        "frames of {n} pixels never decode across cores"
    );
    let bytes = lzw_stack(st, side, FRAMES);
    let s = open_c_bytes(&bytes);
    let serial = crate::parallel_decode_scope(false);
    let want: Vec<Want> = (0..FRAMES)
        .map(|i| {
            let words = read_c(|o, l| unsafe { ftl_read_u16(s, i, null(), o, l) }, n).unwrap();
            let floats = read_c(|o, l| unsafe { ftl_read_f32(s, i, o, l) }, n).unwrap();
            let (mut lo, mut hi) = (0f32, 0f32);
            assert_eq!(unsafe { ftl_float_minmax(s, i, &mut lo, &mut hi) }, FTL_OK);
            let bits = floats.iter().map(|v| v.to_bits()).collect();
            let doubles = read_c(|o, l| unsafe { ftl_read_f64(s, i, o, l) }, n).unwrap();
            let stored = stored_c(s, i, st, n).unwrap();
            Want {
                words,
                floats: bits,
                range: [lo.to_bits(), hi.to_bits()],
                doubles: bits64(&doubles),
                stored,
            }
        })
        .collect();
    drop(serial);
    let shared = Shared(s);
    std::thread::scope(|scope| {
        for t in 0..4 {
            let want = &want;
            scope.spawn(move || {
                let s = shared;
                let _parallel = crate::parallel_decode_scope(t % 2 == 1);
                let (mut words, mut floats) = (vec![0u16; n], vec![0f32; n]);
                let mut doubles = vec![0f64; n];
                let mut stored = vec![0u64; n * st.bytes() / 8];
                for k in 0..READS {
                    let i = (t + k) % FRAMES;
                    let Want {
                        words: w,
                        floats: f,
                        range,
                        doubles: d,
                        stored: b,
                    } = &want[i];
                    words.fill(0xa5a5);
                    assert_eq!(
                        unsafe { ftl_read_u16(s.0, i, null(), words.as_mut_ptr(), n) },
                        FTL_OK
                    );
                    assert!(words == *w, "{st:?}, thread {t}, frame {i}: u16");
                    floats.fill(f32::NAN);
                    assert_eq!(
                        unsafe { ftl_read_f32(s.0, i, floats.as_mut_ptr(), n) },
                        FTL_OK
                    );
                    assert!(
                        floats.iter().map(|v| v.to_bits()).eq(f.iter().copied()),
                        "{st:?}, thread {t}, frame {i}: f32"
                    );
                    let (mut lo, mut hi) = (0f32, 0f32);
                    assert_eq!(
                        unsafe { ftl_float_minmax(s.0, i, &mut lo, &mut hi) },
                        FTL_OK
                    );
                    assert_eq!([lo.to_bits(), hi.to_bits()], *range);
                    doubles.fill(f64::NAN);
                    assert_eq!(
                        unsafe { ftl_read_f64(s.0, i, doubles.as_mut_ptr(), n) },
                        FTL_OK
                    );
                    assert!(bits64(&doubles) == *d, "{st:?}, thread {t}, frame {i}: f64");
                    stored.fill(0xa5a5_a5a5_a5a5_a5a5);
                    assert_eq!(
                        unsafe {
                            ftl_read_stored(s.0, i, code_of(st), stored.as_mut_ptr().cast(), n)
                        },
                        FTL_OK
                    );
                    assert!(
                        bytemuck::cast_slice::<u64, u8>(&stored) == &b[..],
                        "{st:?}, thread {t}, frame {i}: stored"
                    );
                }
            });
        }
    });
    let (count, _) = pooled(s);
    assert!(
        (1..=4).contains(&count),
        "{st:?}: {count} scratches for four threads"
    );
    unsafe { ftl_stack_free(s) };
}

/// `bytes`, a little-endian classic TIFF, with the first IFD's entry for
/// `tag` saying it holds no values: a tag that is there and says nothing.
fn with_no_values(mut bytes: Vec<u8>, tag: u16) -> Vec<u8> {
    let ifd = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let entries = u16::from_le_bytes(bytes[ifd..ifd + 2].try_into().unwrap()) as usize;
    let e = (0..entries)
        .map(|i| ifd + 2 + 12 * i)
        .find(|&e| u16::from_le_bytes(bytes[e..e + 2].try_into().unwrap()) == tag)
        .expect("the tag is in the first IFD");
    bytes[e + 4..e + 8].copy_from_slice(&0u32.to_le_bytes());
    bytes
}

/// A lone uncompressed strip with a StripByteCounts of no values: the
/// indexer gives it the frame's length when the file holds it, as libtiff
/// does, so every reader reads it. Before 25d only the reader whose units
/// were the frame's own did — `ftl_read_u16` of 16-bit samples,
/// `ftl_read_f32` of floats — through a borrow that trusted the frame's size
/// over the count, and the others refused the frame as short.
#[test]
fn a_strip_with_no_byte_count_reads_through_every_reader() {
    use crate::encode::SampleType;
    let words = [1u16, 2, 3, 4, 500, 600, 700, 65535];
    let bytes = with_no_values(
        one_frame(SampleType::U16, |w| w.write_frame_u16(&words)),
        279,
    );
    let s = open_c_bytes(&bytes);
    let stack = unsafe { &(*s).inner };
    assert_eq!(&stack.frames[0].strip_byte_counts[..], &[16]);
    let got = read_c(|o, l| unsafe { ftl_read_u16(s, 0, null(), o, l) }, 8);
    assert_eq!(got.as_deref(), Ok(&words[..]));
    let got = read_c(|o, l| unsafe { ftl_read_f32(s, 0, o, l) }, 8);
    let floats = words.map(f32::from);
    assert_eq!(got.as_deref(), Ok(&floats[..]), "refused before");
    unsafe { ftl_stack_free(s) };

    let floats = [0.5f32, -1.0, 2.25, 1e6, 0.0, 3.0, -7.5, 9.0];
    let bytes = with_no_values(
        one_frame(SampleType::F32, |w| w.write_frame_f32(&floats)),
        279,
    );
    let s = open_c_bytes(&bytes);
    let got = read_c(|o, l| unsafe { ftl_read_f32(s, 0, o, l) }, 8);
    assert_eq!(got.as_deref(), Ok(&floats[..]));
    let range = [-7.5f32, 1e6];
    let got = read_c(
        |o, l| unsafe { ftl_read_u16(s, 0, range.as_ptr(), o, l) },
        8,
    );
    assert!(got.is_ok(), "refused before");
    let (mut lo, mut hi) = (0f32, 0f32);
    assert_eq!(unsafe { ftl_float_minmax(s, 0, &mut lo, &mut hi) }, FTL_OK);
    assert_eq!((lo, hi), (-7.5, 1e6));
    unsafe { ftl_stack_free(s) };
}

/// A reader refuses a frame of a depth it does not take before decoding
/// anything, damaged or not: the call is the mistake, whatever the file's
/// state. `ftl_read_u8` always did; `ftl_read_rgb_u8`, handed 16-bit CMYK,
/// used to decode the inks first and so said `FTL_FORMAT` of a damaged frame.
#[test]
fn a_depth_the_reader_does_not_take_is_refused_before_decoding() {
    use crate::encode::SampleType;
    let opts = WriterOptions::new(4, 2, SampleType::U16)
        .samples_per_pixel(4)
        .cmyk(true)
        .compression(Compression::Lzw);
    let mut w = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    w.write_frame_u16(&[1000; 32]).unwrap();
    let mut bytes = w.finish().unwrap().into_inner();
    // Every byte of the strip 0xFF: codes past any table, which LZW refuses.
    let f = TiffStack::from_bytes(bytes.clone()).unwrap().frames[0].clone();
    let (at, len) = (f.strip_offsets[0] as usize, f.strip_byte_counts[0] as usize);
    bytes[at..at + len].fill(0xff);
    let s = open_c_bytes(&bytes);
    let mut rgb = [0xa5u8; 24];
    refused(
        unsafe { ftl_read_rgb_u8(s, 0, rgb.as_mut_ptr(), rgb.len()) },
        FTL_INVALID_ARGUMENT,
    );
    assert!(
        last_error().contains("ftl_read_rgb_u16"),
        "{}",
        last_error()
    );
    assert!(rgb.iter().all(|&b| b == 0xa5), "a refused read wrote");
    let mut bytes8 = [0u8; 32];
    refused(
        unsafe { ftl_read_u8(s, 0, bytes8.as_mut_ptr(), bytes8.len()) },
        FTL_INVALID_ARGUMENT,
    );
    // The reader that takes it finds the damage.
    let mut words = [0u16; 24];
    refused(
        unsafe { ftl_read_rgb_u16(s, 0, words.as_mut_ptr(), words.len()) },
        FTL_FORMAT,
    );
    unsafe { ftl_stack_free(s) };
}

/// `values` as the little-endian bytes the writer takes.
fn le_of<T: bytemuck::Pod>(values: &[T]) -> Vec<u8> {
    let mut bytes = bytemuck::cast_slice::<T, u8>(values).to_vec();
    if ByteOrder::host() == ByteOrder::Big {
        for v in bytes.chunks_exact_mut(std::mem::size_of::<T>()) {
            v.reverse();
        }
    }
    bytes
}

/// One 4 x 2 frame of `st` samples, `le` their little-endian bytes, written
/// in memory by the Rust writer, a strip to a row.
fn one_typed_frame(
    st: SampleType,
    le: &[u8],
    compression: Compression,
    predictor: bool,
) -> Vec<u8> {
    let opts = WriterOptions::new(4, 2, st)
        .compression(compression)
        .predictor(predictor)
        .rows_per_strip(1);
    let mut w = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    w.write_frame_bytes(le).unwrap();
    w.finish().unwrap().into_inner()
}

const EXACT_CODECS: [(Compression, bool); 4] = [
    (Compression::None, false),
    (Compression::Deflate, true),
    (Compression::Lzw, false),
    (Compression::PackBits, false),
];

/// Every sample type through the exact reads, uncompressed and compressed:
/// `ftl_read_stored` gives the samples themselves, and `ftl_read_f64` the
/// file's values, exact for every type but a 64-bit integer past 2^53, where
/// `ftl_read_f32` rounds a 32-bit integer past 2^24 and narrows a double.
#[test]
fn exact_reads_give_every_type_as_stored() {
    fn case<T>(values: [T; 8], as_f64: impl Fn(T) -> f64)
    where
        T: crate::units::NativeSample + std::fmt::Debug,
    {
        for (compression, predictor) in EXACT_CODECS {
            let what = format!("{:?}, {compression:?}, predictor {predictor}", T::TYPE);
            let s = open_c_bytes(&one_typed_frame(
                T::TYPE,
                &le_of(&values),
                compression,
                predictor,
            ));
            assert_eq!(sample_type_c(s, 0), Ok(code_of(T::TYPE)), "{what}");
            // Bit for bit, so a float's NaN is its own.
            let got = stored_as::<T>(s, 0, 8);
            assert_eq!(
                bytemuck::cast_slice::<T, u8>(&got),
                bytemuck::cast_slice::<T, u8>(&values),
                "{what}: {got:?}"
            );
            let got = read_c(|o, l| unsafe { ftl_read_f64(s, 0, o, l) }, 8).unwrap();
            for (&d, &v) in got.iter().zip(&values) {
                let want = as_f64(v);
                // A double is its own bits, NaN payload and all; a narrower
                // float's NaN has no one double to be.
                if want.is_nan() && T::TYPE != SampleType::F64 {
                    assert!(d.is_nan(), "{what}: {v:?} gave {d}");
                } else {
                    assert_eq!(d.to_bits(), want.to_bits(), "{what}: {v:?} gave {d}");
                }
            }
            unsafe { ftl_stack_free(s) };
        }
    }
    case([0u8, 1, 127, 128, 200, 254, 255, 42], f64::from);
    case([i8::MIN, -1, 0, 1, i8::MAX, -100, 100, 7], f64::from);
    case([0u16, 1, 255, 256, 32768, 65534, 65535, 1000], f64::from);
    case([i16::MIN, -1, 0, 1, i16::MAX, -12345, 12345, 7], f64::from);
    case(
        [
            0u32,
            1,
            16_777_217,
            16_777_216,
            u32::MAX,
            u32::MAX - 1,
            1 << 31,
            3_000_000_001,
        ],
        f64::from,
    );
    case(
        [
            16_777_217i32,
            -16_777_217,
            i32::MIN,
            i32::MAX,
            0,
            -1,
            1 << 30,
            2_147_483_000,
        ],
        f64::from,
    );
    case(
        [
            0.1f32,
            -0.0,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            -1.5,
        ],
        f64::from,
    );
    case(
        [
            0u64,
            1,
            u64::MAX,
            1 << 53,
            (1 << 53) + 1,
            (1 << 63) + 1,
            4242,
            u64::MAX - 1,
        ],
        |v| v as f64,
    );
    case(
        [i64::MIN, i64::MAX, -(1 << 53) - 1, -1, 0, 1, 1 << 53, -4242],
        |v| v as f64,
    );
    case(
        [
            0.1f64,
            1e300,
            -0.0,
            f64::from_bits(0x7ff8_dead_beef_0001),
            f64::from_bits(0xfff8_0000_0000_1234),
            5e-324,
            f64::NEG_INFINITY,
            f64::MAX,
        ],
        |v| v,
    );

    // What the exact reads are for: a 32-bit label past 2^24, which a float
    // cannot hold.
    let s = open_c_bytes(&one_typed_frame(
        SampleType::I32,
        &le_of(&[16_777_217i32, -16_777_217, 1, 2, 3, 4, 5, 6]),
        Compression::Deflate,
        true,
    ));
    let floats = read_c(|o, l| unsafe { ftl_read_f32(s, 0, o, l) }, 8).unwrap();
    let doubles = read_c(|o, l| unsafe { ftl_read_f64(s, 0, o, l) }, 8).unwrap();
    let labels = stored_as::<i32>(s, 0, 8);
    assert_eq!(
        floats[..2],
        [16_777_216.0, -16_777_216.0],
        "f32 rounds them"
    );
    assert_eq!(doubles[..2], [16_777_217.0, -16_777_217.0]);
    assert_eq!(labels[..2], [16_777_217, -16_777_217]);
    unsafe { ftl_stack_free(s) };

    // A 64-bit integer past 2^53 is exact only as stored.
    let s = open_c_bytes(&one_typed_frame(
        SampleType::U64,
        &le_of(&[(1u64 << 53) + 1; 8]),
        Compression::None,
        false,
    ));
    let doubles = read_c(|o, l| unsafe { ftl_read_f64(s, 0, o, l) }, 8).unwrap();
    assert_eq!(doubles[0], 9_007_199_254_740_992.0, "f64 rounds it");
    assert_eq!(stored_as::<u64>(s, 0, 8)[0], (1 << 53) + 1);
    unsafe { ftl_stack_free(s) };
}

/// What an IEEE half float is, worked out from its fields rather than by
/// moving bits; NaN keeps only its sign.
fn half_value(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((h >> 10) & 0x1f);
    let fraction = f64::from(h & 0x3ff);
    match exponent {
        0 => sign * fraction * 2f64.powi(-24),
        31 if fraction == 0.0 => sign * f64::INFINITY,
        31 => f64::NAN.copysign(sign),
        e => sign * (1.0 + fraction / 1024.0) * 2f64.powi(e - 15),
    }
}

/// Half floats both ways through C: `FTL_TYPE_F16` writes every bit pattern
/// as the Rust writer does, uncompressed and compressed (Deflate with the
/// floating-point predictor), and reads back as its bits through
/// `ftl_read_stored` (and, unmapped, `ftl_read_u16`) and as its exact value
/// through `ftl_read_f64` and `ftl_read_f32`. ImageJ metadata of one writes
/// it the same; OME metadata is
/// `half_floats_with_ome_metadata_go_as_the_switch_says`.
#[test]
fn half_floats_write_and_read_exactly_through_c() {
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let frame = vec![le_of(&all)];
    let n = all.len();
    for (code, compression, predictor) in [
        (FTL_COMPRESSION_NONE, Compression::None, false),
        (FTL_COMPRESSION_DEFLATE, Compression::Deflate, true),
        (FTL_COMPRESSION_LZW, Compression::Lzw, false),
    ] {
        let what = format!("{compression:?}, predictor {predictor}");
        let o = FtlWriterOptions {
            width: 256,
            height: 256,
            sample_type: FTL_TYPE_F16,
            compression: code,
            predictor,
            ..options()
        };
        let (pc, pr) = (temp("f16_c.tif"), temp("f16_rust.tif"));
        let from_c = write_c(&pc, &o, &frame, write_bytes);
        let ro = WriterOptions::new(256, 256, SampleType::F16)
            .compression(compression)
            .predictor(predictor);
        assert!(
            from_c == write_rust(&pr, ro, &frame),
            "{what}: the same file"
        );

        let s = open_c(&pc);
        assert_eq!(sample_type_c(s, 0), Ok(FTL_TYPE_F16), "{what}");
        let bits = read_c(
            |o: *mut u16, l| unsafe { ftl_read_stored(s, 0, FTL_TYPE_F16, o.cast(), l) },
            n,
        );
        assert!(bits.as_deref() == Ok(&all[..]), "{what}: the stored bits");
        // ftl_read_u16 gives the same bits, unmapped, as its docs warn.
        let shown = read_c(
            |o: *mut u16, l| unsafe { ftl_read_u16(s, 0, null(), o, l) },
            n,
        );
        assert!(shown.as_deref() == Ok(&all[..]), "{what}: u16 is the bits");
        let doubles = read_c(|o, l| unsafe { ftl_read_f64(s, 0, o, l) }, n).unwrap();
        let floats = read_c(|o, l| unsafe { ftl_read_f32(s, 0, o, l) }, n).unwrap();
        for (&h, (&d, &f)) in all.iter().zip(doubles.iter().zip(&floats)) {
            let want = half_value(h);
            if want.is_nan() {
                assert!(d.is_nan() && f.is_nan(), "{what}: {h:#06x}");
                assert_eq!(d.is_sign_negative(), want.is_sign_negative());
            } else {
                assert_eq!(d.to_bits(), want.to_bits(), "{what}: f64 of {h:#06x}");
                assert_eq!(
                    f64::from(f).to_bits(),
                    want.to_bits(),
                    "{what}: f32 of {h:#06x}"
                );
            }
        }
        // Their bits are not unsigned 16-bit samples.
        refused(
            stored_c(s, 0, SampleType::U16, n).unwrap_err(),
            FTL_INVALID_ARGUMENT,
        );
        unsafe { ftl_stack_free(s) };
        let _ = (std::fs::remove_file(pc), std::fs::remove_file(pr));
    }

    let path = temp("f16_ij.tif");
    let o = FtlWriterOptions {
        width: 4,
        height: 2,
        sample_type: FTL_TYPE_F16,
        metadata_format: FTL_METADATA_IMAGEJ,
        ..options()
    };
    let halves = vec![le_of(&[
        0x3c00u16, 0xc000, 0x0001, 0x7bff, 0x8000, 0x7c00, 0xfc00, 0x3555,
    ])];
    write_c(&path, &o, &halves, write_bytes);
    let s = open_c(&path);
    assert_eq!(metadata(s).format, FTL_METADATA_IMAGEJ);
    let doubles = read_c(|o, l| unsafe { ftl_read_f64(s, 0, o, l) }, 8).unwrap();
    assert_eq!(
        bits64(&doubles),
        bits64(&[
            1.0,
            -2.0,
            2f64.powi(-24),
            65504.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            half_value(0x3555)
        ])
    );
    unsafe { ftl_stack_free(s) };
    let _ = std::fs::remove_file(path);
}

/// Half floats under OME metadata, through C: `ome_half_floats` left alone
/// stores them as the 32-bit floats they are, and `FTL_OME_HALF_KEEP_F16_MARKED`
/// as themselves, marked. Either is the Rust writer's file and takes the same
/// frames, and both read back as every half's exact value.
#[test]
fn half_floats_with_ome_metadata_go_as_the_switch_says() {
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let frames = vec![le_of(&all); 2];
    let base = FtlWriterOptions {
        width: 256,
        height: 256,
        sample_type: FTL_TYPE_F16,
        compression: FTL_COMPRESSION_LZW,
        predictor: true,
        metadata_format: FTL_METADATA_OME,
        ..options()
    };
    assert_eq!(base.ome_half_floats, FTL_OME_HALF_WIDEN_TO_F32);
    let keep = FtlWriterOptions {
        ome_half_floats: FTL_OME_HALF_KEEP_F16_MARKED,
        ..base
    };
    for (o, how, stored, marked) in [
        (base, OmeHalfFloats::WidenToF32, FTL_TYPE_F32, false),
        (keep, OmeHalfFloats::KeepF16Marked, FTL_TYPE_F16, true),
    ] {
        let (pc, pr) = (temp("f16_ome_c.tif"), temp("f16_ome_rust.tif"));
        let from_c = write_c(&pc, &o, &frames, write_bytes);
        let ro = WriterOptions::new(256, 256, SampleType::F16)
            .compression(Compression::Lzw)
            .predictor(true)
            .metadata(StackMetaWrite::new(1, 1))
            .metadata_format(MetadataFormat::Ome)
            .ome_half_floats(how);
        assert!(
            without_uuid(from_c) == without_uuid(write_rust(&pr, ro, &frames)),
            "{how:?}: the same file but its UUID"
        );

        let s = open_c(&pc);
        let m = metadata(s);
        assert_eq!((m.format, m.frames), (FTL_METADATA_OME, 2), "{how:?}");
        let xml = description(s);
        assert!(xml.contains(r#" Type="float""#), "{xml}");
        assert_eq!(xml.contains("float16"), marked, "{xml}");
        for i in 0..2 {
            assert_eq!(sample_type_c(s, i), Ok(stored), "{how:?}");
            if marked {
                let bits = read_c(
                    |o: *mut u16, l| unsafe { ftl_read_stored(s, i, stored, o.cast(), l) },
                    all.len(),
                );
                assert!(bits.as_deref() == Ok(&all[..]), "{how:?}: the stored bits");
            }
            let values = read_c(|o, l| unsafe { ftl_read_f64(s, i, o, l) }, all.len()).unwrap();
            for (&h, v) in all.iter().zip(values) {
                let want = half_value(h);
                if want.is_nan() {
                    assert!(v.is_nan(), "{how:?}: {h:#06x}");
                } else {
                    assert_eq!(v.to_bits(), want.to_bits(), "{how:?}: {h:#06x}");
                }
            }
        }
        unsafe { ftl_stack_free(s) };
        let _ = (std::fs::remove_file(pc), std::fs::remove_file(pr));
    }

    // A number that is neither is refused before there is a file, where the
    // switch is looked at: with metadata to write.
    let path = temp("f16_ome_bad.tif");
    let p = c_path(&path);
    let mut w = null_mut();
    for bad in [-1, 2] {
        let o = FtlWriterOptions {
            ome_half_floats: bad,
            ..base
        };
        refused(
            unsafe { ftl_writer_create(p.as_ptr(), &o, &mut w) },
            FTL_INVALID_ARGUMENT,
        );
        assert!(last_error().contains("FTL_OME_HALF_"), "{}", last_error());
        assert!(w.is_null() && !path.exists());
    }
}

/// 64-bit integers under OME metadata, through C: stored as doubles while
/// each is one, and `FTL_INVALID_ARGUMENT` naming the frame and the value
/// when one is not, which leaves the writer as it was.
#[test]
fn wide_integers_with_ome_metadata_are_doubles_or_refused() {
    let odd = (1i64 << 53) + 1;
    for (code, good, values, bad, name) in [
        (
            FTL_TYPE_I64,
            le_of(&[0i64, -1, 1 << 53, i64::MIN]),
            [0.0, -1.0, 2f64.powi(53), -(2f64.powi(63))],
            le_of(&[0i64, 0, i64::MAX, 0]),
            i64::MAX.to_string(),
        ),
        (
            FTL_TYPE_I64,
            le_of(&[5i64; 4]),
            [5.0; 4],
            le_of(&[0i64, 0, -odd, 0]),
            (-odd).to_string(),
        ),
        (
            FTL_TYPE_U64,
            le_of(&[0u64, 1, 1 << 53, 1 << 63]),
            [0.0, 1.0, 2f64.powi(53), 2f64.powi(63)],
            le_of(&[0u64, 0, u64::MAX, odd as u64]),
            u64::MAX.to_string(),
        ),
    ] {
        let path = temp("ome_wide.tif");
        let p = c_path(&path);
        let o = FtlWriterOptions {
            width: 2,
            height: 2,
            sample_type: code,
            metadata_format: FTL_METADATA_OME,
            ..options()
        };
        let mut w = null_mut();
        let write = |w, f: &Vec<u8>| unsafe { ftl_writer_write_bytes(w, f.as_ptr().cast(), 32) };
        assert_eq!(
            unsafe { ftl_writer_create(p.as_ptr(), &o, &mut w) },
            FTL_OK,
            "{}",
            last_error()
        );
        assert_eq!(write(w, &good), FTL_OK, "{}", last_error());
        refused(write(w, &bad), FTL_INVALID_ARGUMENT);
        let said = last_error();
        assert!(
            said.contains(&format!("sample 2 of frame 1 is {name},")),
            "{said}"
        );
        assert_eq!(unsafe { ftl_writer_frames_written(w) }, 1);
        assert_eq!(unsafe { ftl_writer_finish(w) }, FTL_OK, "{}", last_error());

        let s = open_c(&path);
        assert_eq!(unsafe { ftl_frame_count(s) }, 1);
        assert_eq!(sample_type_c(s, 0), Ok(FTL_TYPE_F64));
        assert!(description(s).contains(r#" Type="double""#));
        let got = read_c(|o, l| unsafe { ftl_read_f64(s, 0, o, l) }, 4).unwrap();
        assert_eq!(bits64(&got), bits64(&values));
        unsafe { ftl_stack_free(s) };

        // Without OME metadata the same frame is written as it is.
        let o = FtlWriterOptions {
            metadata_format: FTL_METADATA_IMAGEJ,
            ..o
        };
        write_c(&path, &o, std::slice::from_ref(&bad), write_bytes);
        let s = open_c(&path);
        assert_eq!(sample_type_c(s, 0), Ok(code));
        unsafe { ftl_stack_free(s) };
        let _ = std::fs::remove_file(path);
    }
}

/// The alignment a C array of `t`'s values has, as Rust holds it.
fn align_of_type(t: SampleType) -> usize {
    use std::mem::align_of;
    match t {
        SampleType::U8 | SampleType::I8 => 1,
        SampleType::U16 | SampleType::I16 | SampleType::F16 => align_of::<u16>(),
        SampleType::U32 | SampleType::I32 => align_of::<u32>(),
        SampleType::F32 => align_of::<f32>(),
        SampleType::U64 | SampleType::I64 => align_of::<u64>(),
        SampleType::F64 => align_of::<f64>(),
    }
}

/// The exact readers hold to the other readers' buffer rules: a buffer too
/// small, NULL, or not aligned for its values is refused with nothing
/// written, and so is a type other than the frame's, even one of the same
/// size, or a code that is no type at all. A bigger buffer is fine, and only
/// the frame's values are written.
#[test]
fn exact_reads_refuse_a_wrong_buffer_with_nothing_written() {
    let n = 8;
    // Room for `n + 1` doubles from any of the eight bytes past an 8-byte
    // boundary.
    let mut raw = vec![0xa5u8; 8 * (n + 1) + 16];
    let boundary = raw.as_mut_ptr().align_offset(8);
    let base = unsafe { raw.as_mut_ptr().add(boundary) };
    let untouched = |raw: &[u8]| raw.iter().all(|&b| b == 0xa5);

    for (t, code) in TYPES {
        let what = format!("{t:?}");
        let s = open_c_bytes(&one_typed_frame(
            t,
            &vec![0x11; n * t.bytes()],
            Compression::Lzw,
            false,
        ));
        for off in 0..8 {
            raw.fill(0xa5);
            let status = unsafe { ftl_read_stored(s, 0, code, base.add(off).cast(), n) };
            if off % align_of_type(t) == 0 {
                assert_eq!(status, FTL_OK, "{what} at +{off}: {}", last_error());
            } else {
                refused(status, FTL_INVALID_ARGUMENT);
                assert!(last_error().contains("aligned"), "{}", last_error());
                assert!(untouched(&raw), "{what} at +{off}: a refused read wrote");
            }
            raw.fill(0xa5);
            let status = unsafe { ftl_read_f64(s, 0, base.add(off).cast(), n) };
            if off % std::mem::align_of::<f64>() == 0 {
                assert_eq!(status, FTL_OK, "{what} as f64 at +{off}: {}", last_error());
            } else {
                refused(status, FTL_INVALID_ARGUMENT);
                assert!(last_error().contains("aligned"), "{}", last_error());
                assert!(
                    untouched(&raw),
                    "{what} as f64 at +{off}: a refused read wrote"
                );
            }
        }

        // One value short, and NULL.
        raw.fill(0xa5);
        refused(
            unsafe { ftl_read_stored(s, 0, code, base.cast(), n - 1) },
            FTL_INVALID_ARGUMENT,
        );
        assert!(last_error().contains(&n.to_string()), "{}", last_error());
        refused(
            unsafe { ftl_read_f64(s, 0, base.cast(), n - 1) },
            FTL_INVALID_ARGUMENT,
        );
        assert!(untouched(&raw), "{what}: a refused read wrote");
        refused(
            unsafe { ftl_read_stored(s, 0, code, null_mut(), n) },
            FTL_INVALID_ARGUMENT,
        );
        refused(
            unsafe { ftl_read_f64(s, 0, null_mut(), n) },
            FTL_INVALID_ARGUMENT,
        );

        // A value longer: the frame's share written, the rest left alone.
        raw.fill(0xa5);
        let status = unsafe { ftl_read_stored(s, 0, code, base.cast(), n + 1) };
        assert_eq!(status, FTL_OK, "{what}: {}", last_error());
        let written = unsafe { std::slice::from_raw_parts(base, (n + 1) * t.bytes()) };
        assert!(
            written[..n * t.bytes()].iter().all(|&b| b == 0x11),
            "{what}"
        );
        assert!(
            untouched(&written[n * t.bytes()..]),
            "{what}: wrote past the frame"
        );
        raw.fill(0xa5);
        let status = unsafe { ftl_read_f64(s, 0, base.cast(), n + 1) };
        assert_eq!(status, FTL_OK, "{what}: {}", last_error());
        assert!(
            untouched(&raw[boundary + 8 * n..]),
            "{what}: f64 wrote past the frame"
        );

        // Every other type, before anything is decoded: the one the frame
        // has and the one asked for, by name.
        for (other, other_code) in TYPES.into_iter().filter(|&(o, _)| o != t) {
            raw.fill(0xa5);
            refused(
                unsafe { ftl_read_stored(s, 0, other_code, base.cast(), n) },
                FTL_INVALID_ARGUMENT,
            );
            let why = last_error();
            assert!(
                why.contains(&format!("FTL_TYPE_{t:?}"))
                    && why.contains(&format!("FTL_TYPE_{other:?}")),
                "{why}"
            );
            assert!(untouched(&raw), "{what} as {other:?}: a refused read wrote");
        }
        unsafe { ftl_stack_free(s) };
    }

    // Codes that are no type, NULL handles and outputs, indices past the end.
    let s = open_c_bytes(&one_typed_frame(
        SampleType::I32,
        &[0; 32],
        Compression::None,
        false,
    ));
    raw.fill(0xa5);
    for bad in [-1, 11, 42] {
        refused(
            unsafe { ftl_read_stored(s, 0, bad, base.cast(), n) },
            FTL_INVALID_ARGUMENT,
        );
        assert!(last_error().contains("FTL_TYPE_"), "{}", last_error());
    }
    assert!(untouched(&raw), "a refused read wrote");
    let mut code = -1;
    refused(
        unsafe { ftl_sample_type(null(), 0, &mut code) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_sample_type(s, 1, &mut code) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_sample_type(s, 0, null_mut()) },
        FTL_INVALID_ARGUMENT,
    );
    assert_eq!(code, -1);
    refused(
        unsafe { ftl_read_stored(null(), 0, FTL_TYPE_I32, base.cast(), n) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_read_stored(s, 1, FTL_TYPE_I32, base.cast(), n) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_read_f64(null(), 0, base.cast(), n) },
        FTL_INVALID_ARGUMENT,
    );
    refused(
        unsafe { ftl_read_f64(s, 1, base.cast(), n) },
        FTL_INVALID_ARGUMENT,
    );
    assert!(untouched(&raw), "a refused read wrote");
    unsafe { ftl_stack_free(s) };
}

/// A frame of 8-bit floats has no sample type, which has no one meaning: a
/// TIFF this library cannot read, `FTL_FORMAT`, from the call that asks its
/// type and from every reader of its values.
#[test]
fn a_frame_with_no_sample_type_is_one_it_cannot_read() {
    // SampleFormat rewritten from 1 (unsigned) to 3 (float).
    let bytes = with_short(
        one_frame(SampleType::U8, |w| w.write_frame_u8(&[1; 8])),
        339,
        1,
        3,
    );
    let s = open_c_bytes(&bytes);
    refused(sample_type_c(s, 0).unwrap_err(), FTL_FORMAT);
    for (t, _) in TYPES {
        refused(stored_c(s, 0, t, 8).unwrap_err(), FTL_FORMAT);
    }
    refused(
        read_c(|o, l| unsafe { ftl_read_f64(s, 0, o, l) }, 8).unwrap_err(),
        FTL_FORMAT,
    );
    refused(
        read_c(|o, l| unsafe { ftl_read_f32(s, 0, o, l) }, 8).unwrap_err(),
        FTL_FORMAT,
    );
    unsafe { ftl_stack_free(s) };
}

/// The header is written by hand: its `FTL_TYPE_*` codes are held against
/// this module's, and every function this module exports has to be declared
/// in it.
#[test]
fn the_header_declares_every_type_and_function() {
    let header = include_str!("../include/fast_tiff_lib.h");
    let defined: Vec<(&str, c_int)> = header
        .lines()
        .filter_map(|l| l.trim().strip_prefix("#define FTL_TYPE_"))
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            Some((it.next()?, it.next()?.parse().ok()?))
        })
        .collect();
    let module = [
        ("U8", FTL_TYPE_U8),
        ("I8", FTL_TYPE_I8),
        ("U16", FTL_TYPE_U16),
        ("I16", FTL_TYPE_I16),
        ("U32", FTL_TYPE_U32),
        ("I32", FTL_TYPE_I32),
        ("F32", FTL_TYPE_F32),
        ("U64", FTL_TYPE_U64),
        ("I64", FTL_TYPE_I64),
        ("F64", FTL_TYPE_F64),
        ("F16", FTL_TYPE_F16),
    ];
    assert_eq!(defined, module);
    for ((name, code), (t, want)) in module.iter().zip(TYPES) {
        assert_eq!((*name, *code), (format!("{t:?}").as_str(), want));
    }

    let exported: Vec<&str> = include_str!("capi.rs")
        .lines()
        .filter_map(|l| l.split_once("extern \"C\" fn "))
        .filter(|(before, _)| before.trim_start().starts_with("pub "))
        .filter_map(|(_, rest)| rest.split_once('('))
        .map(|(name, _)| name)
        .collect();
    assert!(exported.len() > 30, "{exported:?}");
    for name in exported {
        let call = format!("{name}(");
        assert!(
            header.lines().any(|l| {
                let l = l.trim();
                !l.starts_with('*')
                    && !l.starts_with("/*")
                    && l.contains(&call)
                    && l.ends_with(");")
            }),
            "{name} is not declared in the header"
        );
    }
}

/// And its `FtlWriterOptions`: the same fields in the same order, which is
/// all that holds the two structures together, and the same codes for the
/// half floats of an OME file.
#[test]
fn the_header_has_the_writers_options() {
    let header = include_str!("../include/fast_tiff_lib.h");
    let block = |text: &'static str, open: &str| {
        let body = text.split_once(open).expect(open).1;
        body.split_once("\n}").expect("a closing brace").0
    };
    // `name;` or `name[2];`, whatever its type; comments have no `;` last.
    let in_c: Vec<&str> = block(header, "typedef struct FtlWriterOptions {")
        .lines()
        .filter_map(|l| l.split("/*").next()?.trim().strip_suffix(';'))
        .filter_map(|l| l.split_whitespace().last())
        .map(|l| l.trim_start_matches('*').split('[').next().unwrap())
        .collect();
    let in_rust: Vec<&str> = block(include_str!("capi.rs"), "pub struct FtlWriterOptions {")
        .lines()
        .filter_map(|l| l.trim().strip_prefix("pub "))
        .filter_map(|l| l.split_once(':'))
        .map(|(name, _)| name)
        .collect();
    assert!(in_c.len() > 20 && in_c.contains(&"ome_half_floats"));
    assert_eq!(in_c, in_rust);

    let defined: Vec<(&str, c_int)> = header
        .lines()
        .filter_map(|l| l.trim().strip_prefix("#define FTL_OME_HALF_"))
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            Some((it.next()?, it.next()?.parse().ok()?))
        })
        .collect();
    assert_eq!(
        defined,
        [
            ("WIDEN_TO_F32", FTL_OME_HALF_WIDEN_TO_F32),
            ("KEEP_F16_MARKED", FTL_OME_HALF_KEEP_F16_MARKED)
        ]
    );
}
