//! The tools that move samples rather than compute with them — Crop, Slice
//! Keeper, Slice Remover, Slice Order Invert, Split channels and Split Stack
//! — on every file, run as the app runs them: through the registry, so
//! across the C boundary, into a host that streams each result to a TIFF,
//! which is then reopened.
//!
//! Until item 25h they read each plane as `f32` and rounded it back to the
//! stack's type; now they read it in that type and hand it on as it came.
//! What they make is held to what they made before, two ways:
//!
//! - live, against the same run on a host that answers the native read as a
//!   host without one does — the plane read as `f32` and narrowed, which is
//!   what the tools did themselves — and which must agree case by case;
//! - and against [`DIGESTS`], taken from the tools as they were before the
//!   move, at 25g's tree, on the same files and the same cases.
//!
//! And the run that reads natively must ask for no `f32` plane at all.
//!
//! The files are every fixture, fuzz seed and fuzz regression of
//! `fast-tiff-lib`, and a synthetic matrix of depths and signs — 8-bit, 16-
//! and 32-bit, signed and not, float — in a 4D stack of two channels, a
//! movie, and RGB chunky and planar, uncompressed and LZW with the predictor
//! in several strips. A digest is of each result as it reopens: its shape and
//! type, every plane's samples in the file's units, and its colour tables;
//! or that a run or a reopening failed, and how — the kind of error, not its
//! words, which name the read that failed, and the native read is another
//! read. The case list must not change: a digest is only as good as the code
//! it was taken from.
#![cfg(feature = "plugin-image-tools")]

use fast_tiff_lib::{Compression, SampleType, StackMetaWrite, TiffWriter, WriterOptions};
use fast_tiff_viewer::plugins::{describe_view, Registry, ResultDest, StackHost};
use fast_tiff_viewer::Document;
use fasttiff_builtin_plugins as builtin;
use fasttiff_plugin_api::{
    HostContext, HostContextExt, ImageInfo, ImageSpec, Lut, NativeMut, Outcome, ParamValue, Params,
    Plane, PlaneRef, Plugin, PluginError, Roi, StackInfo, StreamTarget, ViewParams, VolumeMode,
    VolumeView,
};
use std::path::{Path, PathBuf};

const VIEW: VolumeView = VolumeView {
    mode: VolumeMode::Mip,
    density: 1.0,
    iso: 0.5,
    eye: [0.0; 3],
    forward: [0.0, 0.0, 1.0],
    up: [0.0, 1.0, 0.0],
    right: [1.0, 0.0, 0.0],
};

// ------------------------------------------------------------------ files

fn lib_dir(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../fast-tiff-lib")
        .join(sub)
}

/// Every TIFF in `dir`, by name, whether or not it opens.
fn files_in(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "tif" || x == "tiff"))
        .collect();
    paths.sort();
    paths
        .into_iter()
        .filter_map(|p| {
            let name = format!(
                "{}/{}",
                dir.file_name()?.to_string_lossy(),
                p.file_name()?.to_string_lossy()
            );
            Some((name, std::fs::read(&p).ok()?))
        })
        .collect()
}

/// A 13 x 10 stack of `planes` planes with ImageJ's `channels` and
/// `slices`, every byte of it different, floats kept finite and modest.
fn written(
    st: SampleType,
    (spp, planar): (u16, bool),
    (channels, slices, planes): (usize, usize, usize),
    lzw: bool,
) -> Vec<u8> {
    let (w, h) = (13u32, 10u32);
    let mut opts = WriterOptions::new(w, h, st)
        .samples_per_pixel(spp)
        .planar(planar)
        .metadata(StackMetaWrite::new(channels, slices));
    if lzw {
        opts = opts
            .compression(Compression::Lzw)
            .predictor(true)
            .rows_per_strip(3);
    }
    let mut wr = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    let n = (w * h) as usize * spp as usize * st.bytes();
    for f in 0..planes {
        let bytes: Vec<u8> = (0..n)
            .map(|i| {
                (i as u8)
                    .wrapping_mul(37)
                    .wrapping_add((f as u8).wrapping_mul(101))
                    ^ (i >> 8) as u8
            })
            .map(|b| if st == SampleType::F32 { b & 0x3f } else { b })
            .collect();
        wr.write_frame_bytes(&bytes).unwrap();
    }
    wr.finish().unwrap().into_inner()
}

fn synthetic() -> Vec<(String, Vec<u8>)> {
    let types = [
        SampleType::U8,
        SampleType::I8,
        SampleType::U16,
        SampleType::I16,
        SampleType::U32,
        SampleType::F32,
    ];
    // (samples per pixel, planar), (channels, slices, planes), and a label.
    type Layout = ((u16, bool), (usize, usize, usize), &'static str);
    let layouts: [Layout; 4] = [
        ((1, false), (2, 3, 18), "2ch 4D"),
        ((1, false), (1, 1, 5), "movie"),
        ((3, false), (1, 1, 4), "rgb"),
        ((3, true), (1, 1, 4), "rgb planar"),
    ];
    let mut out = Vec::new();
    for st in types {
        for (pixel, shape, label) in layouts {
            for lzw in [false, true] {
                let name = format!(
                    "synthetic/{st:?} {label} {}",
                    if lzw { "LZW+pred rps3" } else { "none" }
                );
                out.push((name, written(st, pixel, shape, lzw)));
            }
        }
    }
    out
}

fn every_file() -> Vec<(String, Vec<u8>)> {
    let mut all = files_in(&lib_dir("tests/fixtures"));
    all.extend(files_in(&lib_dir("tests/fuzz-regressions")));
    all.extend(files_in(&lib_dir("fuzz/seeds")));
    all.extend(synthetic());
    all
}

// ------------------------------------------------------------------ host

/// The viewer's host, streaming its results into memory, behind one that
/// counts the plane reads asked of it and answers the native read either by
/// passing it on or — `native` false — as a host without one does, which is
/// [`HostContext::read_plane_native`]'s provided answer: the plane read as
/// `f32` and narrowed, or for 32-bit integers and doubles read as `f64`.
struct Probe {
    inner: StackHost,
    native: bool,
    f32_reads: usize,
}

impl Probe {
    fn new(doc: &Document, native: bool, rect: Option<Roi>) -> Self {
        let mut inner = StackHost::new(doc, describe_view(doc, 0, false, VIEW))
            .streaming_to(ResultDest::Memory);
        if let Some(r) = rect {
            inner = inner.with_selection(vec![r]);
        }
        Probe {
            inner,
            native,
            f32_reads: 0,
        }
    }
}

impl HostContext for Probe {
    fn image(&self) -> ImageInfo {
        self.inner.image()
    }
    fn frame_axis_is_z(&self) -> bool {
        self.inner.frame_axis_is_z()
    }
    fn view(&self) -> &ViewParams {
        self.inner.view()
    }
    fn stack_info(&self) -> &StackInfo {
        self.inner.stack_info()
    }
    fn selection(&self) -> fasttiff_plugin_api::Selection<'_> {
        self.inner.selection()
    }
    fn pending_params(&self) -> &Params {
        self.inner.pending_params()
    }
    fn read_plane_u16_into(&mut self, p: Plane, out: &mut [u16]) -> Result<(), PluginError> {
        self.inner.read_plane_u16_into(p, out)
    }
    fn read_plane_f32_into(&mut self, p: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        self.f32_reads += 1;
        self.inner.read_plane_f32_into(p, out)
    }
    fn read_plane_native(&mut self, p: Plane, mut out: NativeMut<'_>) -> Result<(), PluginError> {
        if self.native {
            return self.inner.read_plane_native(p, out);
        }
        let image = self.image();
        out.fits(&image, p)?;
        if out.is_wide() {
            let mut values = vec![0.0; out.len()];
            self.inner.read_plane_f64_into(p, &mut values)?;
            return out.narrow_from_f64(image.pixel_type, &values);
        }
        let mut values = vec![0.0; out.len()];
        self.inner.read_plane_f32_into(p, &mut values)?;
        out.narrow_from(image.pixel_type, &values)
    }
    fn read_plane_f64_into(&mut self, p: Plane, out: &mut [f64]) -> Result<(), PluginError> {
        self.inner.read_plane_f64_into(p, out)
    }
    fn check_plane(&self, p: Plane) -> Result<usize, PluginError> {
        self.inner.check_plane(p)
    }
    fn progress(&mut self, fraction: f32) -> bool {
        self.inner.progress(fraction)
    }
    fn log(&mut self, message: &str) {
        self.inner.log(message)
    }
    fn streams_results(&self) -> bool {
        self.inner.streams_results()
    }
    fn begin_image(&mut self, spec: &ImageSpec) -> Result<(), PluginError> {
        self.inner.begin_image(spec)
    }
    fn describe_image(&mut self, spec: &ImageSpec) -> Result<(), PluginError> {
        HostContext::describe_image(&mut self.inner, spec)
    }
    fn push_plane(&mut self, plane: PlaneRef<'_>) -> Result<(), PluginError> {
        self.inner.push_plane(plane)
    }
    fn set_result_luts(&mut self, luts: Vec<Lut>) -> Result<(), PluginError> {
        HostContext::set_result_luts(&mut self.inner, luts)
    }
    fn finish_document(&mut self) -> Result<(), PluginError> {
        HostContext::finish_document(&mut self.inner)
    }
}

// ------------------------------------------------------------------ digests

/// 64-bit FNV-1a.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, bs: &[u8]) {
        for &b in bs {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
}

/// An error's kind, which is what is compared: its words name the read
/// that failed.
fn kind(e: &PluginError) -> &'static str {
    match e {
        PluginError::Unsupported(_) => "unsupported",
        PluginError::OutOfRange(_) => "out of range",
        PluginError::Failed(_) => "failed",
    }
}

/// A result as it reopens: its name, then its shape and type, its colour
/// tables and every plane's samples in the file's units; or that it did not
/// reopen, or a plane did not read.
fn digest_result(name: &str, bytes: Option<&[u8]>, h: &mut Fnv) {
    h.bytes(name.as_bytes());
    let Some(bytes) = bytes else {
        h.bytes(b"no bytes");
        return;
    };
    let Ok(doc) = Document::from_bytes(bytes.to_vec(), PathBuf::from(name), false) else {
        h.bytes(b"does not reopen");
        return;
    };
    let mut host = StackHost::new(&doc, describe_view(&doc, 0, false, VIEW));
    let info = host.image();
    h.bytes(format!("{info:?}").as_bytes());
    for lut in doc.display().luts() {
        for rgb in lut {
            h.bytes(rgb);
        }
    }
    let mut buf = Vec::new();
    for t in 0..info.frames {
        for z in 0..info.slices {
            for c in 0..info.channels {
                match host.read_plane_f32(Plane::new(c, z, t), &mut buf) {
                    Ok(()) => buf.iter().for_each(|v| h.u64(v.to_bits() as u64)),
                    Err(e) => h.bytes(kind(&e).as_bytes()),
                }
            }
        }
    }
}

/// The digest of a run's outcome and of what it streamed into `host`, and
/// how many results it made.
fn digest_outcome(out: Result<Outcome, PluginError>, host: &mut StackHost) -> (u64, usize) {
    let mut h = Fnv::new();
    let mut made = 0;
    match out {
        Err(e) => h.bytes(kind(&e).as_bytes()),
        Ok(Outcome::Streamed {
            target: StreamTarget::NewDocuments,
        }) => {
            for result in host.take_documents() {
                digest_result(result.name(), result.bytes(), &mut h);
                made += 1;
            }
        }
        Ok(Outcome::Streamed { target }) => {
            h.bytes(format!("{target:?}").as_bytes());
            match host.take_result() {
                Some(Ok(result)) => {
                    digest_result(result.name(), result.bytes(), &mut h);
                    made += 1;
                }
                Some(Err(_)) => h.bytes(b"not finished"),
                None => h.bytes(b"nothing streamed"),
            }
        }
        Ok(other) => h.bytes(format!("{other:?}").as_bytes()),
    }
    (h.0, made)
}

/// The cases each file is run through: a tool, the values its dialog is
/// given, and the rectangle drawn for a crop.
fn cases(doc: &Document) -> Vec<(&'static str, &'static str, Params, Option<Roi>)> {
    let host = StackHost::new(doc, describe_view(doc, 0, false, VIEW));
    let info = host.image();
    let answered = |p: &dyn Plugin, set: &[(&str, ParamValue)]| {
        let decls = p.params(&host);
        let mut params = Params::defaults(&decls);
        for (key, value) in set {
            params.set(*key, value.clone());
        }
        params.clamp_to(&decls)
    };
    let (w, h) = (info.width, info.height);
    // The middle half. A damaged file can claim a plane wider than a region's
    // coordinates reach, so it is drawn as a drag would be, cut to them.
    let (x0, y0) = ((w / 4) as i64, (h / 4) as i64);
    let rect = Roi::from_corners(
        (x0, y0),
        (x0 + (w / 2).max(1) as i64, y0 + (h / 2).max(1) as i64),
        w,
        h,
    );
    let int = ParamValue::Int;
    vec![
        ("crop", "dev.fasttiff.crop", Params::new(), rect),
        (
            "keep every other from the second",
            "dev.fasttiff.stacktools.keeper",
            answered(
                &builtin::SliceKeeper,
                &[("first", int(2)), ("increment", int(2))],
            ),
            None,
        ),
        (
            "remove the first",
            "dev.fasttiff.stacktools.remover",
            answered(
                &builtin::SliceRemover,
                &[("first", int(1)), ("last", int(1))],
            ),
            None,
        ),
        (
            "reverse",
            "dev.fasttiff.stacktools.order",
            answered(&builtin::SliceOrderInvert, &[]),
            None,
        ),
        (
            "split channels",
            "dev.fasttiff.stacktools.split-channels",
            Params::new(),
            None,
        ),
        (
            "split stack",
            "dev.fasttiff.stacktools.split-stack",
            answered(&builtin::SplitStack, &[]),
            None,
        ),
    ]
}

/// What a run of every case on every file found besides the digests.
#[derive(Default)]
struct Found {
    /// What went wrong live.
    wrong: Vec<String>,
    /// The cases whose native run read planes as `f32`, and how many.
    read_f32: Vec<String>,
    /// How many results were made, by the type of the stack they were made
    /// from.
    made: std::collections::BTreeMap<String, usize>,
}

/// The digest of every case on one file.
fn check_file(reg: &mut Registry, name: &str, bytes: &[u8], found: &mut Found) -> u64 {
    let mut h = Fnv::new();
    let Ok(doc) = Document::from_bytes(bytes.to_vec(), PathBuf::from(name), false) else {
        h.bytes(b"does not open");
        return h.0;
    };
    let source = StackHost::new(&doc, describe_view(&doc, 0, false, VIEW));
    let ty = format!("{:?}", source.image().pixel_type);
    // Whether the viewer's host refuses the first plane's header — a fuzz
    // input claiming a plane of billions of samples over a few bytes. Such a
    // file used to be run without the C table, which then had no call to ask
    // this through, so a tool across it grew its buffer to gigabytes before
    // the read refused. Now it asks `FtHost::check_plane` first, and every
    // file crosses; the bit is still hashed, so the digests taken when that
    // split was made still hold.
    let readable = source.check_plane(Plane::new(0, 0, 0)).is_ok();
    h.bytes(&[readable as u8]);
    for (label, id, params, rect) in cases(&doc) {
        let mut run = |native| {
            let mut host = Probe::new(&doc, native, rect.clone());
            let index = reg
                .find(id)
                .unwrap_or_else(|| panic!("{id} is not installed"));
            let out = reg.get_mut(index).unwrap().plugin.run(&mut host, &params);
            (digest_outcome(out, &mut host.inner), host.f32_reads)
        };
        let ((native, made), f32_reads) = run(true);
        let ((narrowed, _), _) = run(false);
        if native != narrowed {
            found.wrong.push(format!(
                "{name}, {label}: not what reading the file's units and narrowing gives"
            ));
        }
        if f32_reads != 0 {
            found
                .read_f32
                .push(format!("{name}, {label}: read {f32_reads} plane(s) as f32"));
        }
        *found.made.entry(ty.clone()).or_default() += made;
        h.bytes(label.as_bytes());
        h.u64(native);
    }
    h.0
}

/// Printed by `FASTTIFF_PRINT_DIGESTS=1 cargo test -p
/// fasttiff-builtin-plugins --test it data_movement -- --nocapture`, at
/// 25g's tree (df3ab01), where these tools read `f32` and narrowed. The
/// `tff_f16_*` and `tff_f64_*` rows came at B1, from B1's tree: half floats
/// were refused before, and are `F32` stacks now, whose values the tools
/// move unrounded. The rows of 32-bit integer and double stacks — the
/// `tff_i32_*`, `tff_u32_*` and `tff_f64_*` fixtures and the synthetic `U32`
/// ones — were taken again when those stacks came to be reported in their
/// own types rather than as `F32`: a result is now stored in the source's
/// type, so the type its digest hashes changed. Its values did not: with
/// those three types hashed as `F32`, every row hashed as it did before. The
/// rows they replaced are kept, as what a tool built before the wide types
/// must still make ([`DIGESTS_BEFORE_THE_WIDE_TYPES`]).
const DIGESTS: &[(&str, u64)] = &[
    ("fixtures/ij_u16_spp1_p6_hyperstack.tif", 0x6009dbf7bd224fa9),
    ("fixtures/pil_u16_spp1_p1_lzw.tif", 0x1cb02c84c8a6787a),
    ("fixtures/pil_u8_spp1_p1_lzw.tif", 0x18047fe2ff06a5fb),
    ("fixtures/pil_u8_spp1_p1_pb.tif", 0x2263fe52ec7489a9),
    ("fixtures/pil_u8_spp3_p1_zip.tif", 0xe9efbee1f692dc85),
    ("fixtures/pil_u8_spp4_p1_cmyk-lzw.tif", 0x39cbbdf940d41052),
    ("fixtures/tff_f16_spp1_p2_none-be.tif", 0x4300b8157b8c43b8),
    ("fixtures/tff_f16_spp1_p2_none-le.tif", 0xbe1964acd5580363),
    ("fixtures/tff_f16_spp1_p2_zip-pred3.tif", 0x3a666d119bc9d395),
    (
        "fixtures/tff_f32_spp1_p1_tiled-zip-pred3.tif",
        0xc1b7f5495363554b,
    ),
    ("fixtures/tff_f32_spp1_p2_lzw-pred3.tif", 0x4a06f09af1f97ede),
    ("fixtures/tff_f32_spp1_p2_none-le.tif", 0x103841d257e44028),
    (
        "fixtures/tff_f32_spp1_p2_zip-pred3-be.tif",
        0xf83f995db73e770d,
    ),
    ("fixtures/tff_f32_spp1_p2_zip-pred3.tif", 0xbe14850c4dacbeee),
    ("fixtures/tff_f64_spp1_p2_none-le.tif", 0x43f4371a3c9c107d),
    (
        "fixtures/tff_f64_spp1_p2_zip-pred3-be.tif",
        0xe12e9a68978d8344,
    ),
    ("fixtures/tff_i16_spp1_p2_lzw-pred2.tif", 0x85a1b39a8be08ec3),
    ("fixtures/tff_i16_spp1_p2_none-be.tif", 0xf7f27b75fc414253),
    ("fixtures/tff_i16_spp1_p2_none-le.tif", 0x02eb03956c8cd440),
    ("fixtures/tff_i32_spp1_p2_none-le.tif", 0xe3b955a3fe189f96),
    ("fixtures/tff_i8_spp1_p2_none-le.tif", 0xf23be5e049824175),
    ("fixtures/tff_u16_spp1_p1_tiled.tif", 0xe48566d07d17608d),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-be.tif",
        0x896d2693d56fff88,
    ),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-rps4.tif",
        0xd87e0f4482f53496,
    ),
    ("fixtures/tff_u16_spp1_p2_lzw-rps4.tif", 0xe2acc0e4f2600ee6),
    ("fixtures/tff_u16_spp1_p2_none-be.tif", 0x7dc77bf4e4495fe1),
    ("fixtures/tff_u16_spp1_p2_none-le.tif", 0x3bef61d77fdb9940),
    ("fixtures/tff_u16_spp1_p2_pb-rps4.tif", 0x54be10ccd9a9542b),
    ("fixtures/tff_u16_spp1_p2_zip-pred2.tif", 0x92156c9871f6349b),
    ("fixtures/tff_u16_spp1_p2_zip-rps4.tif", 0xc49794480f528a89),
    ("fixtures/tff_u16_spp3_p2_zip-pred2.tif", 0xf19d80d11575869c),
    (
        "fixtures/tff_u16_spp4_p1_cmyk-zip-pred2.tif",
        0x0a2b95233194019f,
    ),
    ("fixtures/tff_u16_spp4_p1_cmyk.tif", 0xe2fef4680fbe6a22),
    ("fixtures/tff_u32_spp1_p2_none-le.tif", 0xdfdd5756087fd97c),
    ("fixtures/tff_u32_spp1_p2_zip-pred2.tif", 0xad91d09eb01836ae),
    ("fixtures/tff_u8_spp1_p2_none-le.tif", 0x144b5d0bff400766),
    ("fixtures/tff_u8_spp1_p2_zip-pred2.tif", 0x277786843cfb9471),
    (
        "fixtures/tff_u8_spp3_p1_tiled-lzw-pred2.tif",
        0x43ad804e7178e61f,
    ),
    ("fixtures/tff_u8_spp3_p2_lzw-pred2.tif", 0xc83db3129bd510dd),
    ("fixtures/tff_u8_spp3_p2_none.tif", 0x95d64ebc3d0d8a50),
    ("fixtures/tff_u8_spp4_p1_cmyk-lzw.tif", 0xc8acf51961fb99e5),
    ("fixtures/tff_u8_spp4_p1_cmyk.tif", 0x150e75d26f94c7c0),
    (
        "fixtures/tff_u8_spp4_p2_cmyk-planar.tif",
        0xffcc077a96b5f1c6,
    ),
    ("fixtures/tld_u16_spp1_p1_grid-lzw.tif", 0xe6c1f01189901327),
    ("fixtures/tld_u16_spp1_p1_grid.tif", 0xc1b83708d5fb0d91),
    (
        "fixtures/tld_u8_spp3_p1_grid-planar.tif",
        0xe2f02258c4d05b3d,
    ),
    ("fixtures/tld_u8_spp3_p1_grid-pred2.tif", 0xd4259fc7adaf9336),
    (
        "fuzz-regressions/overflow-crop-rows-height-u32max.tif",
        0xe64d38781236bf21,
    ),
    (
        "fuzz-regressions/overflow-strip-band-h4g-rps2g.tif",
        0xe64d38781236bf21,
    ),
    (
        "fuzz-regressions/overflow-tiled-crop-h4g-tile2g.tif",
        0xe64d38781236bf21,
    ),
    (
        "fuzz-regressions/overflow-w2g-h2g-spp4.tif",
        0xdeb9c510d96d35d7,
    ),
    ("fuzz-regressions/slow-tall-tile.tif", 0x4413500830c35898),
    ("fuzz-regressions/slow-tile-grid.tif", 0xdeb9c510d96d35d7),
    ("seeds/bigtiff.tif", 0x2e9784c5c2dfd4c3),
    ("seeds/cmyk16_lzw.tif", 0x26a087872c3d7f4b),
    ("seeds/cmyk_chunky.tif", 0x25db267aa0a7ba4b),
    ("seeds/cmyk_planar.tif", 0x18fbcad90c91264a),
    ("seeds/float32.tif", 0x13ab23f26d069170),
    ("seeds/float32_zlib_pred.tif", 0xab91ef76d2a37da7),
    ("seeds/gray16.tif", 0x6603506e93f144e0),
    ("seeds/gray16_be.tif", 0x2567acb9ef5f7d9d),
    ("seeds/gray16_lzw.tif", 0x184ec665430d090b),
    ("seeds/gray16_packbits.tif", 0x8aa47d4d01304783),
    ("seeds/gray16_strips.tif", 0x8991b77fd915ffe1),
    ("seeds/gray16_zlib.tif", 0x21e40f69e3eb0e16),
    ("seeds/gray16_zlib_pred.tif", 0x7bafe809248500d4),
    ("seeds/gray8.tif", 0x531f3210aedfaa07),
    ("seeds/imagej_hyperstack.tif", 0xbdb055377b15ef16),
    ("seeds/imagej_lut.tif", 0x4b27b3590c3b7c06),
    ("seeds/ome.tif", 0xe9eac321dbc8449e),
    ("seeds/palette4.tif", 0x6fd289c1fa64bfb2),
    ("seeds/palette8.tif", 0x5d29a379a474e3b9),
    ("seeds/regression-oom-huge-width.tif", 0xe64d38781236bf21),
    ("seeds/rgb_chunky.tif", 0x1a6d291cac69bdb5),
    ("seeds/rgb_planar.tif", 0x31bc6ef749d58ada),
    ("seeds/stack3.tif", 0x069bb59ee12db390),
    ("seeds/tiled16.tif", 0x20a84c8adec3d79d),
    ("seeds/tiled16_lzw.tif", 0x00964b1d7597e3ed),
    ("seeds/tiled_planar.tif", 0x7394ed2690bd11e3),
    ("seeds/tiled_rgb_pred.tif", 0xc6c0169c51b8cf60),
    ("synthetic/U8 2ch 4D none", 0xdcfafe6ed1c642e7),
    ("synthetic/U8 2ch 4D LZW+pred rps3", 0x8b5adbfb2b12a750),
    ("synthetic/U8 movie none", 0x1dd3bda889fbdff7),
    ("synthetic/U8 movie LZW+pred rps3", 0x1d04ac5c2bbfce9b),
    ("synthetic/U8 rgb none", 0x96da4a9d8c561442),
    ("synthetic/U8 rgb LZW+pred rps3", 0xf1c13905db306e1f),
    ("synthetic/U8 rgb planar none", 0xb6969f9d75d4d688),
    ("synthetic/U8 rgb planar LZW+pred rps3", 0x4856596c8a8d000d),
    ("synthetic/I8 2ch 4D none", 0x458f00d3886d5424),
    ("synthetic/I8 2ch 4D LZW+pred rps3", 0xcf5e07ac3b05b5ad),
    ("synthetic/I8 movie none", 0x1e599e6ddf2b2c89),
    ("synthetic/I8 movie LZW+pred rps3", 0xeac0031b6fb9b66e),
    ("synthetic/I8 rgb none", 0x7b74418bd0c7aaa5),
    ("synthetic/I8 rgb LZW+pred rps3", 0x97eb5770a860bf46),
    ("synthetic/I8 rgb planar none", 0xaef9b30c7b37d9e2),
    ("synthetic/I8 rgb planar LZW+pred rps3", 0x821ae6017ca54faf),
    ("synthetic/U16 2ch 4D none", 0x1e379961d0c64489),
    ("synthetic/U16 2ch 4D LZW+pred rps3", 0x4e851890f166c536),
    ("synthetic/U16 movie none", 0x76caa82ee10bd975),
    ("synthetic/U16 movie LZW+pred rps3", 0x1e0313f5277aed49),
    ("synthetic/U16 rgb none", 0x9f3eff45f40e8270),
    ("synthetic/U16 rgb LZW+pred rps3", 0xf00af62dcda48fb5),
    ("synthetic/U16 rgb planar none", 0xdb3a766c3825feb0),
    ("synthetic/U16 rgb planar LZW+pred rps3", 0x40d735bd0a0f9566),
    ("synthetic/I16 2ch 4D none", 0x5b6ac3d065c0eefb),
    ("synthetic/I16 2ch 4D LZW+pred rps3", 0xb959da586f08c37f),
    ("synthetic/I16 movie none", 0x74b07828c9f5fb16),
    ("synthetic/I16 movie LZW+pred rps3", 0xceb1c4d59b162f3f),
    ("synthetic/I16 rgb none", 0xabefb36da407869a),
    ("synthetic/I16 rgb LZW+pred rps3", 0xe94b98057d246bdc),
    ("synthetic/I16 rgb planar none", 0x49978bb092d4a527),
    ("synthetic/I16 rgb planar LZW+pred rps3", 0x087931ae2df8a7ab),
    ("synthetic/U32 2ch 4D none", 0xfb5e3fcdf06bad51),
    ("synthetic/U32 2ch 4D LZW+pred rps3", 0xfe44de0021bcb04e),
    ("synthetic/U32 movie none", 0x4b45a59b09716e17),
    ("synthetic/U32 movie LZW+pred rps3", 0x32e51a24f1ea94ba),
    ("synthetic/U32 rgb none", 0x834ca295d274df2e),
    ("synthetic/U32 rgb LZW+pred rps3", 0x7e6965e89c99ae82),
    ("synthetic/U32 rgb planar none", 0xca9a4f91acb50883),
    ("synthetic/U32 rgb planar LZW+pred rps3", 0x2548e8cdae96eaa6),
    ("synthetic/F32 2ch 4D none", 0xd85e89a5067eea71),
    ("synthetic/F32 2ch 4D LZW+pred rps3", 0xdac99c401ce81ec8),
    ("synthetic/F32 movie none", 0xb6c6d6973c2bf73d),
    ("synthetic/F32 movie LZW+pred rps3", 0x1f122bc9cbe22798),
    ("synthetic/F32 rgb none", 0xf7340df918de85b1),
    ("synthetic/F32 rgb LZW+pred rps3", 0xb370a6e128661580),
    ("synthetic/F32 rgb planar none", 0x721f39dc800fda29),
    ("synthetic/F32 rgb planar LZW+pred rps3", 0xf9e214eecd658e91),
];

/// Every case on every file gives what the tools gave when they read `f32`,
/// both live and as digested before the move, and asks for no `f32` plane.
#[test]
fn the_tools_that_move_samples_give_what_they_gave_reading_f32() {
    let files = every_file();
    assert!(
        files.len() > 100,
        "only {} files: the fixtures are missing",
        files.len()
    );
    let mut reg = Registry::new(builtin::register);
    let mut found = Found::default();
    let results: Vec<(String, u64)> = files
        .iter()
        .map(|(name, bytes)| (name.clone(), check_file(&mut reg, name, bytes, &mut found)))
        .collect();
    if std::env::var_os("FASTTIFF_PRINT_DIGESTS").is_some() {
        let rows: Vec<String> = results
            .iter()
            .map(|(name, digest)| format!("    ({name:?}, {digest:#018x}),"))
            .collect();
        println!(
            "const DIGESTS: &[(&str, u64)] = &[\n{}\n];",
            rows.join("\n")
        );
    }
    assert!(found.wrong.is_empty(), "{}", found.wrong.join("\n"));
    assert!(found.read_f32.is_empty(), "{}", found.read_f32.join("\n"));
    // Not vacuous: every type made results, many times over.
    for ty in ["U8", "U16", "I16", "F32"] {
        assert!(
            found.made.get(ty).is_some_and(|&n| n > 30),
            "too few results from {ty} stacks: {:?}",
            found.made
        );
    }
    for (name, digest) in &results {
        let want = DIGESTS.iter().find(|(n, _)| n == name).map(|&(_, d)| d);
        assert_eq!(want, Some(*digest), "{name}: not what it gave before");
    }
    let unchecked: Vec<&str> = DIGESTS
        .iter()
        .map(|&(name, _)| name)
        .filter(|name| !results.iter().any(|(n, _)| n == name))
        .collect();
    assert!(
        unchecked.is_empty(),
        "stored answers no file was checked against: {unchecked:?}"
    );
}

/// The rows of [`DIGESTS`] for the stacks of 32-bit integers and doubles as
/// they were before a plugin was told those types: `F32` stacks then, and
/// what the tools made of them `F32` results of the `f32` reads. A tool built
/// before the wide types is still told so, and must still make exactly that
/// ([`a_tool_built_before_the_wide_types_makes_what_it_made`]).
const DIGESTS_BEFORE_THE_WIDE_TYPES: &[(&str, u64)] = &[
    ("fixtures/tff_f64_spp1_p2_none-le.tif", 0xd3e11934d46efad8),
    (
        "fixtures/tff_f64_spp1_p2_zip-pred3-be.tif",
        0xaef3e6ee81f47067,
    ),
    ("fixtures/tff_i32_spp1_p2_none-le.tif", 0xc9e6e81595ff0b67),
    ("fixtures/tff_u32_spp1_p2_none-le.tif", 0x6bf102edace0a161),
    ("fixtures/tff_u32_spp1_p2_zip-pred2.tif", 0x9f45988871f622e5),
    ("synthetic/U32 2ch 4D none", 0x7a6efdb3a07f2f05),
    ("synthetic/U32 2ch 4D LZW+pred rps3", 0x34981b0d6322d35f),
    ("synthetic/U32 movie none", 0xad22000fc05a6598),
    ("synthetic/U32 movie LZW+pred rps3", 0x5bbf0628cf17ea42),
    ("synthetic/U32 rgb none", 0x6f8aed16b49f811a),
    ("synthetic/U32 rgb LZW+pred rps3", 0xee4d901731769de2),
    ("synthetic/U32 rgb planar none", 0x96992a8201d58469),
    ("synthetic/U32 rgb planar LZW+pred rps3", 0x7e887d107435829b),
];

/// The six tools [`cases`] runs, registered as a library built against ABI
/// minor 9, the last before the wide types, would register them: through the
/// same registration, its minor then written back to 9.
unsafe extern "C" fn tools_of_minor_9(
    reg: *mut fasttiff_plugin::abi::FtRegistrar,
) -> fasttiff_plugin::abi::FtStatus {
    use fasttiff_plugin::{abi::FtStatus, register_plugin};
    // SAFETY: the registrar the host handed this call.
    let reg = unsafe { &mut *reg };
    for st in [
        register_plugin::<builtin::Crop>(reg),
        register_plugin::<builtin::SliceKeeper>(reg),
        register_plugin::<builtin::SliceRemover>(reg),
        register_plugin::<builtin::SliceOrderInvert>(reg),
        register_plugin::<builtin::SplitChannels>(reg),
        register_plugin::<builtin::SplitStack>(reg),
    ] {
        if st != FtStatus::Ok {
            return st;
        }
    }
    reg.plugin_abi_minor = 9;
    FtStatus::Ok
}

/// A tool built before the wide types, told `F32` for a stack of 32-bit
/// integers or doubles, makes exactly what the tools made when every plugin
/// was told so: on every such file and case, the digests taken then. Its
/// native read is the plane's `f32` values, which is what a host answers an
/// `F32` read with — so it reads `f32` planes, as it did.
#[test]
fn a_tool_built_before_the_wide_types_makes_what_it_made() {
    // SAFETY: the registration is this test binary's own, linked into it for
    // its whole life.
    let loaded = unsafe {
        fast_tiff_viewer::plugins::library::register_from(
            tools_of_minor_9,
            Path::new("minor-9-tools.dll"),
        )
    }
    .expect("registers");
    let mut reg = Registry::empty();
    for p in loaded.plugins {
        assert_eq!(p.plugin_abi_minor(), 9);
        assert!(reg.add_loaded(p, fast_tiff_viewer::plugins::Origin::Library));
    }
    let files: Vec<(String, Vec<u8>)> = every_file()
        .into_iter()
        .filter(|(name, _)| DIGESTS_BEFORE_THE_WIDE_TYPES.iter().any(|(n, _)| n == name))
        .collect();
    assert_eq!(
        files.len(),
        DIGESTS_BEFORE_THE_WIDE_TYPES.len(),
        "a file of a stored answer is missing"
    );
    let mut found = Found::default();
    for (name, bytes) in &files {
        let digest = check_file(&mut reg, name, bytes, &mut found);
        let want = DIGESTS_BEFORE_THE_WIDE_TYPES
            .iter()
            .find(|(n, _)| n == name)
            .map(|&(_, d)| d);
        assert_eq!(want, Some(digest), "{name}: not what it made before");
    }
    assert!(found.wrong.is_empty(), "{}", found.wrong.join("\n"));
    assert!(
        !found.read_f32.is_empty(),
        "a tool of minor 9 read no f32 plane: it was given the stacks' own samples"
    );
    assert!(
        found.made.get("U32").is_some_and(|&n| n > 30),
        "too few results from U32 stacks: {:?}",
        found.made
    );
}

/// Every plane of `doc`, in `xyczt` order, read in the stack's own type and
/// taken as the signed values an `I16` stack's `U16` lane carries the bits
/// of.
fn signed_planes(doc: &Document) -> Vec<Vec<i16>> {
    let mut host = StackHost::new(doc, describe_view(doc, 0, false, VIEW));
    let info = host.image();
    assert_eq!(info.pixel_type, fasttiff_plugin_api::PixelType::I16);
    let mut buf = fasttiff_plugin_api::NativeBuf::new();
    let mut planes = Vec::new();
    for t in 0..info.frames {
        for z in 0..info.slices {
            for c in 0..info.channels {
                match host.read_plane_native_buf(Plane::new(c, z, t), &mut buf) {
                    Ok(PlaneRef::U16(s)) => planes.push(s.iter().map(|&v| v as i16).collect()),
                    other => panic!("an I16 plane travels in U16: {other:?}"),
                }
            }
        }
    }
    planes
}

/// Crop and Slice Keeper of signed stacks — 16-bit, little- and big-endian,
/// uncompressed and LZW with the predictor, and 8-bit, which reaches a
/// plugin as `I16` — run through the boundary as the app runs them, reading
/// no `f32` plane: what reopens holds the source's samples, negatives and
/// all, bit for bit.
#[test]
fn crop_and_keep_slices_of_a_signed_stack_keep_its_negatives_bit_for_bit() {
    let mut reg = Registry::new(builtin::register);
    for name in [
        "tff_i16_spp1_p2_none-le.tif",
        "tff_i16_spp1_p2_none-be.tif",
        "tff_i16_spp1_p2_lzw-pred2.tif",
        "tff_i8_spp1_p2_none-le.tif",
    ] {
        let bytes = std::fs::read(lib_dir("tests/fixtures").join(name)).unwrap();
        let doc = Document::from_bytes(bytes, PathBuf::from(name), false).unwrap();
        let source = signed_planes(&doc);
        assert_eq!(source.len(), 2, "{name}: two planes");
        let info = StackHost::new(&doc, describe_view(&doc, 0, false, VIEW)).image();
        let (w, h) = (info.width as usize, info.height as usize);
        let rect = Roi::rect(1, 1, info.width - 2, info.height - 1).expect("a rectangle");
        let mut run = |id: &str, params: &Params, rect: Option<Roi>| {
            let mut host = Probe::new(&doc, true, rect);
            let index = reg.find(id).unwrap();
            let out = reg.get_mut(index).unwrap().plugin.run(&mut host, params);
            assert!(
                matches!(out, Ok(Outcome::Streamed { .. })),
                "{name} {id}: {out:?}"
            );
            assert_eq!(host.f32_reads, 0, "{name} {id} read f32");
            let result = host.inner.take_result().unwrap().unwrap();
            let reopened =
                Document::from_bytes(result.bytes().unwrap().to_vec(), name.into(), false).unwrap();
            signed_planes(&reopened)
        };

        let cropped = run("dev.fasttiff.crop", &Params::new(), Some(rect));
        assert_eq!(cropped.len(), 2, "{name}: every plane cropped");
        for (plane, whole) in cropped.iter().zip(&source) {
            let want: Vec<i16> = whole
                .chunks_exact(w)
                .skip(1)
                .flat_map(|row| row[1..w - 1].iter().copied())
                .collect();
            assert_eq!(plane, &want, "{name}: cropped");
            assert_eq!(want.len(), (w - 2) * (h - 1));
        }

        let mut keep = Params::new();
        keep.set("axis", ParamValue::Choice(0));
        keep.set("first", ParamValue::Int(2));
        keep.set("last", ParamValue::Int(2));
        let kept = run("dev.fasttiff.stacktools.keeper", &keep, None);
        assert_eq!(kept, source[1..], "{name}: kept");

        let negative = |planes: &[Vec<i16>]| planes.iter().flatten().filter(|&&v| v < 0).count();
        assert!(negative(&cropped) > 0, "{name}: no negative sample cropped");
        assert!(negative(&kept) > 0, "{name}: no negative sample kept");
    }
}

/// Every plane of `doc`, in `xyczt` order, read in the stack's own type, as
/// the bytes of its lane, and that type.
fn native_planes(doc: &Document) -> (fasttiff_plugin_api::PixelType, Vec<Vec<u8>>) {
    let mut host = StackHost::new(doc, describe_view(doc, 0, false, VIEW));
    let info = host.image();
    let mut buf = fasttiff_plugin_api::NativeBuf::new();
    let mut planes = Vec::new();
    for t in 0..info.frames {
        for z in 0..info.slices {
            for c in 0..info.channels {
                let plane = host
                    .read_plane_native_buf(Plane::new(c, z, t), &mut buf)
                    .unwrap();
                let bytes = match plane {
                    PlaneRef::U8(s) => s.to_vec(),
                    PlaneRef::U16(s) => s.iter().flat_map(|v| v.to_ne_bytes()).collect(),
                    PlaneRef::F32(s) => s.iter().flat_map(|v| v.to_ne_bytes()).collect(),
                    PlaneRef::U32(s) => s.iter().flat_map(|v| v.to_ne_bytes()).collect(),
                    PlaneRef::F64(s) => s.iter().flat_map(|v| v.to_ne_bytes()).collect(),
                };
                planes.push(bytes);
            }
        }
    }
    (info.pixel_type, planes)
}

/// A two-plane 5 x 3 stack of 32-bit integers or doubles holding what `f32`
/// cannot: 2^24 + 1 and the ends of the range, a double's last digits, and
/// a `NaN` with a payload.
fn wide_stack(st: SampleType, lzw: bool) -> Vec<u8> {
    let (w, h) = (5u32, 3u32);
    let n = (w * h) as usize;
    let mut opts = WriterOptions::new(w, h, st).metadata(StackMetaWrite::new(1, 1));
    if lzw {
        opts = opts
            .compression(Compression::Lzw)
            .predictor(true)
            .rows_per_strip(2);
    }
    let mut wr = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    for f in 0..2u32 {
        let bytes: Vec<u8> = (0..n as u32)
            .flat_map(|i| {
                let k = i + 100 * f;
                match st {
                    SampleType::I32 => {
                        let v = match i {
                            0 => i32::MIN,
                            1 => i32::MAX,
                            2 => 16_777_217,
                            3 => -16_777_217,
                            _ => (k as i32 - 7) * 2_000_003,
                        };
                        v.to_le_bytes().to_vec()
                    }
                    SampleType::U32 => {
                        let v = match i {
                            0 => u32::MAX,
                            1 => 16_777_217,
                            _ => k.wrapping_mul(2_654_435_761),
                        };
                        v.to_le_bytes().to_vec()
                    }
                    _ => {
                        let v = match i {
                            0 => f64::from_bits(0x7ff8_0000_dead_beef),
                            1 => -0.0,
                            2 => 16_777_217.5,
                            _ => 0.1 * k as f64 - 1e-300,
                        };
                        v.to_le_bytes().to_vec()
                    }
                }
            })
            .collect();
        wr.write_frame_bytes(&bytes).unwrap();
    }
    wr.finish().unwrap().into_inner()
}

/// Crop and Slice Keeper of stacks of 32-bit integers, signed and not, and of
/// doubles — fixtures and synthetic stacks holding what `f32` cannot, little-
/// and big-endian, uncompressed and compressed — run through the boundary as
/// the app runs them, reading no `f32` plane: what reopens is the source's
/// type and its stored samples, bit for bit. These stacks were `F32` to a
/// plugin, and came back as floats with 16 777 217 made 16 777 216.
#[test]
fn crop_and_keep_slices_of_a_wide_stack_keep_its_stored_samples() {
    use fasttiff_plugin_api::PixelType;
    let mut reg = Registry::new(builtin::register);
    let mut files: Vec<(String, Vec<u8>)> = [
        "tff_i32_spp1_p2_none-le.tif",
        "tff_u32_spp1_p2_none-le.tif",
        "tff_u32_spp1_p2_zip-pred2.tif",
        "tff_f64_spp1_p2_none-le.tif",
        "tff_f64_spp1_p2_zip-pred3-be.tif",
    ]
    .iter()
    .map(|name| {
        let bytes = std::fs::read(lib_dir("tests/fixtures").join(name)).unwrap();
        (name.to_string(), bytes)
    })
    .collect();
    for st in [SampleType::I32, SampleType::U32, SampleType::F64] {
        for lzw in [false, true] {
            files.push((format!("{st:?} lzw {lzw}"), wide_stack(st, lzw)));
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    for (name, bytes) in &files {
        let doc = Document::from_bytes(bytes.clone(), PathBuf::from(name), false).unwrap();
        let (ty, source) = native_planes(&doc);
        assert!(
            matches!(ty, PixelType::I32 | PixelType::U32 | PixelType::F64),
            "{name}: {ty:?}"
        );
        seen.insert(format!("{ty:?}"));
        assert_eq!(source.len(), 2, "{name}: two planes");
        let info = StackHost::new(&doc, describe_view(&doc, 0, false, VIEW)).image();
        let (w, h) = (info.width as usize, info.height as usize);
        let bytes_per = ty.bytes();
        let rect = Roi::rect(1, 1, info.width - 2, info.height - 1).expect("a rectangle");
        let mut run = |id: &str, params: &Params, rect: Option<Roi>| {
            let mut host = Probe::new(&doc, true, rect);
            let index = reg.find(id).unwrap();
            let out = reg.get_mut(index).unwrap().plugin.run(&mut host, params);
            assert!(
                matches!(out, Ok(Outcome::Streamed { .. })),
                "{name} {id}: {out:?}"
            );
            assert_eq!(host.f32_reads, 0, "{name} {id} read f32");
            let result = host.inner.take_result().unwrap().unwrap();
            let reopened = Document::from_bytes(
                result.bytes().unwrap().to_vec(),
                name.as_str().into(),
                false,
            )
            .unwrap();
            native_planes(&reopened)
        };

        let (cropped_ty, cropped) = run("dev.fasttiff.crop", &Params::new(), Some(rect));
        assert_eq!(cropped_ty, ty, "{name}: cropped into another type");
        assert_eq!(cropped.len(), 2, "{name}: every plane cropped");
        for (plane, whole) in cropped.iter().zip(&source) {
            let want: Vec<u8> = whole
                .chunks_exact(w * bytes_per)
                .skip(1)
                .flat_map(|row| row[bytes_per..(w - 1) * bytes_per].iter().copied())
                .collect();
            assert_eq!(want.len(), (w - 2) * (h - 1) * bytes_per);
            assert_eq!(plane, &want, "{name}: cropped");
        }

        let mut keep = Params::new();
        keep.set("axis", ParamValue::Choice(0));
        keep.set("first", ParamValue::Int(2));
        keep.set("last", ParamValue::Int(2));
        let (kept_ty, kept) = run("dev.fasttiff.stacktools.keeper", &keep, None);
        assert_eq!(kept_ty, ty, "{name}: kept in another type");
        assert_eq!(kept, source[1..], "{name}: kept");
    }
    assert_eq!(seen.len(), 3, "every wide type: {seen:?}");
}
