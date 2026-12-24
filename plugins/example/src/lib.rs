//! An example FastTIFF plugin library.
//!
//! Two plugins, chosen to cover the two halves of the contract:
//!
//! * [`Invert`] is a byte-for-byte copy of the app's built-in `Invert`. It
//!   is the **oracle** for the whole C boundary: the same arithmetic, reached
//!   through `dlopen`, a function pointer table and two rounds of copying,
//!   must produce exactly the bits the built-in produces. Anything wrong with
//!   plane addressing, sample marshalling or result assembly shows up as a
//!   difference, in a test that needs no fixture and no judgement call.
//!
//! * [`RawImport`] is an importer with a dialog, for headerless binary files —
//!   the format every instrument eventually emits and no library can guess.
//!   It exercises the part of the boundary `Invert` cannot: `probe`, a dialog
//!   declared from a *path* rather than an open stack, and a result produced
//!   with no host to read pixels from.
//!
//! * [`CsvExport`] is an exporter, which is the boundary run backwards: the
//!   host hands over a path and the dialog values, the plugin reads pixels back
//!   out of the host, and what crosses in return is a file on disk rather than
//!   an image.
//!
//! * [`PlotMean`] returns a **chart** rather than pixels, which is the one
//!   result that travels in both directions: the plugin asks for a selection
//!   tool, the host arms it and runs the plugin again whenever the regions
//!   change, and the regions come back the other way. It is the only plugin
//!   here that reads anything the host learned *from the user*.
//!
//! # Building one of these yourself
//!
//! ```toml
//! [lib]
//! crate-type = ["cdylib"]
//!
//! [dependencies]
//! fasttiff-plugin = "0.18"
//! ```
//!
//! Implement `Plugin` or `Importer`, call `export_plugin!`, and drop the
//! resulting `.dll`/`.so`/`.dylib` in the folder that **Plugins > Open plugin
//! folder...** opens.

use fasttiff_plugin::api::{
    Confidence, ExportRequest, Exporter, FileType, HostContext, HostContextExt, ImageInfo,
    ImageResult, ImageSpec, ImageStream, ImportHost, ImportRequest, ImportResult, Importer, Lane,
    Outcome, ParamDecl, ParamKind, Params, PixelType, Plane, PlaneData, Plot, Plugin, PluginError,
    PluginInfo, RegionStats, Roi, RowSpans, SelectionKind, Series, StreamTarget,
};
use std::path::Path;

// --------------------------------------------------------------------- filter

/// Invert whatever is loaded, about the sample type's range.
///
/// Deliberately identical to `fasttiff_builtin_plugins::Invert`, down to the
/// NaN handling, the result's type and its name. The test that compares them
/// is only meaningful while that stays true — if you change one, change both.
///
/// It is also, incidentally, the example of the thing a plugin author gets
/// wrong first: a filter that reads through `read_plane_f32` and stores
/// `PlaneData::F32` has quietly doubled the size of every 8- and 16-bit file it
/// touches, and rounded every 32-bit integer past 2^24 — 16 777 217 comes
/// back as 16 777 216. The fix is to compute in the stack's own type: match
/// on its `pixel_type` once, and in each arm run a loop generic over the
/// [`Lane`] that type travels in, each plane read into a `Vec` of it with
/// [`read_plane_native_vec`](HostContextExt::read_plane_native_vec).
///
/// Integers are reflected about their type's ends, `lo + hi - v`: `255 - v`
/// for 8-bit, `65535 - v` for 16-bit, `-1 - v` for the signed types and
/// `4294967295 - v` for unsigned 32-bit. Over a type's whole range that is
/// the complement of the sample's bits, so it is exact and never out of
/// range. Floats have no range of their own, so a float stack is measured —
/// one pass for its finite minimum and maximum — and reflected about them in
/// its own type, `f32` or `f64`.
#[derive(Default)]
pub struct Invert;

impl Plugin for Invert {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.fasttiff.example.invert", "Invert (from library)")
            .menu_path("Examples")
            .version(env!("CARGO_PKG_VERSION"))
            .author("FastTIFF")
            .description(
                "Invert about the sample type's full range, every plane, keeping the \
                 file's bit depth. Loaded from a shared library.",
            )
    }

    fn params(&self, _host: &dyn HostContext) -> Vec<ParamDecl> {
        vec![ParamDecl::new(
            "new_window",
            "Open in a new window",
            ParamKind::Bool { default: true },
        )
        .help(
            "On, the result opens in its own window and this one is left alone. Off, it \
             replaces the image in this window — which cannot be undone.",
        )]
    }

    fn run(&mut self, host: &mut dyn HostContext, params: &Params) -> Result<Outcome, PluginError> {
        let info = host.image();
        if info.plane_len() == 0 {
            return Err(PluginError::unsupported("the stack has no pixels"));
        }
        // One match, for the run: each arm is a loop over its own lane.
        match info.pixel_type {
            PixelType::U8 => complement::<u8>(host, params),
            PixelType::U16 | PixelType::I16 => complement::<u16>(host, params),
            PixelType::U32 | PixelType::I32 => complement::<u32>(host, params),
            PixelType::F32 => reflect::<f32>(host, params),
            PixelType::F64 => reflect::<f64>(host, params),
        }
    }
}

/// Every plane of a stack of `info`'s shape, `(c, z, t)` in the order a
/// result takes them: channel fastest, then Z, then T.
fn every_plane(info: ImageInfo) -> impl Iterator<Item = Plane> {
    let (channels, slices, frames) = (info.channels.max(1), info.slices.max(1), info.frames.max(1));
    (0..frames).flat_map(move |t| {
        (0..slices).flat_map(move |z| (0..channels).map(move |c| Plane::new(c, z, t)))
    })
}

/// The result: the stack's shape, type and metadata, handed over a plane at
/// a time, so a stack bigger than memory can be inverted too.
fn begin(host: &mut dyn HostContext) -> Result<ImageStream, PluginError> {
    let info = host.image();
    let spec = ImageSpec {
        width: info.width,
        height: info.height,
        channels: info.channels.max(1),
        slices: info.slices.max(1),
        frames: info.frames.max(1),
        pixel_type: info.pixel_type,
        channel_colors: Vec::new(),
        metadata: Some(host.stack_info().clone()),
        name: format!("{}-inverted", host.stack_info().stem()),
    };
    ImageStream::begin(host, spec)
}

/// Where the finished result goes. The checkbox, which is the other half of
/// why this is the example: a result either opens in a window of its own or
/// takes the place of the one it came from, and only the user knows which.
fn target(params: &Params) -> StreamTarget {
    if params.bool("new_window", true) {
        StreamTarget::NewDocument
    } else {
        StreamTarget::ReplaceDocument
    }
}

/// An integer stack's lane, whose samples a type's whole range reflects by
/// complementing their bits: `255 - v` is `!v` for `u8`, `65535 - v` for
/// `u16`, and `-1 - v`, the reflection about `i16::MIN + i16::MAX`, is `!v`
/// for an `i16` carried as its bits. Exact for every sample, and never out
/// of range.
trait Complement: Lane + std::ops::Not<Output = Self> {}
impl Complement for u8 {}
impl Complement for u16 {}
impl Complement for u32 {}

/// Invert an integer stack in its own type, a plane at a time.
fn complement<T: Complement>(
    host: &mut dyn HostContext,
    params: &Params,
) -> Result<Outcome, PluginError> {
    let n_planes = host.image().plane_count().max(1);
    let mut out = begin(host)?;
    let mut buf: Vec<T> = Vec::new();
    for (done, plane) in every_plane(host.image()).enumerate() {
        if !host.progress(done as f32 / n_planes as f32) {
            return Ok(Outcome::Cancelled);
        }
        host.read_plane_native_vec(plane, &mut buf)?;
        buf.iter_mut().for_each(|v| *v = !*v);
        out.push(host, T::plane_ref(&buf))?;
    }
    out.finish(target(params))
}

/// A float lane, `f32` or `f64`: what [`reflect`] measures and inverts in.
trait Float:
    Lane + PartialOrd + std::fmt::Display + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self>
{
    const INFINITY: Self;
    const NEG_INFINITY: Self;
    fn is_finite(self) -> bool;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
}

macro_rules! float {
    ($($t:ty),*) => {$(
        impl Float for $t {
            const INFINITY: $t = <$t>::INFINITY;
            const NEG_INFINITY: $t = <$t>::NEG_INFINITY;
            #[inline(always)]
            fn is_finite(self) -> bool {
                <$t>::is_finite(self)
            }
            #[inline(always)]
            fn min(self, other: $t) -> $t {
                <$t>::min(self, other)
            }
            #[inline(always)]
            fn max(self, other: $t) -> $t {
                <$t>::max(self, other)
            }
        }
    )*};
}

float!(f32, f64);

/// Invert a float stack about its own measured range, in its own type.
fn reflect<T: Float>(host: &mut dyn HostContext, params: &Params) -> Result<Outcome, PluginError> {
    let n_planes = host.image().plane_count().max(1);
    // Half the bar for measuring, half for inverting: the two passes cost
    // the same, and a bar that reached the end and started again reads as a
    // stall.
    let bar = |done: usize, pass: usize| 0.5 * (pass * n_planes + done) as f32 / n_planes as f32;

    let mut lo = T::INFINITY;
    let mut hi = T::NEG_INFINITY;
    let mut buf: Vec<T> = Vec::new();
    for (done, plane) in every_plane(host.image()).enumerate() {
        if !host.progress(bar(done, 0)) {
            return Ok(Outcome::Cancelled);
        }
        host.read_plane_native_vec(plane, &mut buf)?;
        for &v in buf.iter().filter(|v| v.is_finite()) {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if lo > hi {
        return Err(PluginError::unsupported(
            "this stack has no finite samples to invert",
        ));
    }
    host.log(&format!(
        "float data: inverted about its own measured range, {lo} to {hi}"
    ));
    let pivot = lo + hi;

    let mut out = begin(host)?;
    for (done, plane) in every_plane(host.image()).enumerate() {
        if !host.progress(bar(done, 1)) {
            return Ok(Outcome::Cancelled);
        }
        host.read_plane_native_vec(plane, &mut buf)?;
        // A non-finite sample has no reflection; it is left as it is rather
        // than becoming the bottom of the range, which would turn a gap into
        // a measurement.
        for v in buf.iter_mut() {
            if v.is_finite() {
                *v = pivot - *v;
            }
        }
        out.push(host, T::plane_ref(&buf))?;
    }
    out.finish(target(params))
}

// ------------------------------------------------------------------- importer

/// Read a headerless binary file, given its shape.
///
/// There is nothing in such a file to detect, so [`probe`](Importer::probe)
/// never answers `Certain` — the extension is the only evidence there is, which
/// is exactly the case the confidence ranking exists to handle: a real `.raw`
/// importer for a specific instrument would answer `Certain` on its own magic
/// and take precedence over this one.
#[derive(Default)]
pub struct RawImport;

/// The sample types the dialog offers, in the order it offers them.
const RAW_TYPES: [(&str, PixelType); 4] = [
    ("8-bit unsigned", PixelType::U8),
    ("16-bit unsigned", PixelType::U16),
    ("16-bit signed", PixelType::I16),
    ("32-bit float", PixelType::F32),
];

impl Importer for RawImport {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.fasttiff.example.raw", "Raw binary")
            .version(env!("CARGO_PKG_VERSION"))
            .author("FastTIFF")
            .description("Read a headerless binary image, given its dimensions.")
    }

    fn file_types(&self) -> Vec<FileType> {
        vec![FileType::new("Raw binary image", &["raw", "bin"])]
    }

    fn probe(&self, path: &Path, _head: &[u8]) -> Confidence {
        if self.file_types().iter().any(|t| t.matches(path)) {
            Confidence::Maybe
        } else {
            Confidence::No
        }
    }

    fn params(&self, path: &Path) -> Vec<ParamDecl> {
        // The file's size is the one fact available without reading it, and it
        // makes the dialog far less painful: a square guess that divides the
        // file exactly is usually right, and is always a better starting point
        // than 512x512.
        let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let guess = square_guess(bytes, 2);
        vec![
            ParamDecl::new(
                "width",
                "Width",
                ParamKind::Int {
                    default: guess as i64,
                    min: 1,
                    max: 1 << 20,
                },
            ),
            ParamDecl::new(
                "height",
                "Height",
                ParamKind::Int {
                    default: guess as i64,
                    min: 1,
                    max: 1 << 20,
                },
            ),
            ParamDecl::new(
                "type",
                "Sample type",
                ParamKind::Choice {
                    default: 1,
                    options: RAW_TYPES.iter().map(|(n, _)| (*n).to_string()).collect(),
                },
            ),
            ParamDecl::new(
                "images",
                "Number of images",
                ParamKind::Int {
                    default: 1,
                    min: 1,
                    max: 1 << 20,
                },
            ),
            ParamDecl::new(
                "offset",
                "Header bytes to skip",
                ParamKind::Int {
                    default: 0,
                    min: 0,
                    max: i64::MAX,
                },
            )
            .help("Bytes at the start of the file that are not pixels."),
            ParamDecl::new(
                "little_endian",
                "Little-endian",
                ParamKind::Bool { default: true },
            ),
            ParamDecl::new(
                "pixel_size",
                "Pixel size (micron)",
                ParamKind::Float {
                    default: 0.0,
                    min: 0.0,
                    max: 1e6,
                },
            )
            .help("0 to leave the result uncalibrated."),
        ]
    }

    fn import(
        &mut self,
        request: &ImportRequest,
        host: &mut dyn ImportHost,
    ) -> Result<ImportResult, PluginError> {
        let width = request.params.int("width", 0).max(0) as usize;
        let height = request.params.int("height", 0).max(0) as usize;
        let frames = request.params.int("images", 1).max(1) as usize;
        let offset = request.params.int("offset", 0).max(0) as usize;
        let le = request.params.bool("little_endian", true);
        // 0 means "not stated", which is different from 0 microns.
        let pixel_size = Some(request.params.float("pixel_size", 0.0)).filter(|v| *v > 0.0);
        let ty = RAW_TYPES
            .get(request.params.choice("type", 1))
            .map(|(_, t)| *t)
            .unwrap_or(PixelType::U16);

        if width == 0 || height == 0 {
            return Err(PluginError::failed("width and height are required"));
        }
        let n_px = width
            .checked_mul(height)
            .ok_or_else(|| PluginError::failed("those dimensions overflow"))?;
        let plane_bytes = n_px
            .checked_mul(ty.bytes())
            .ok_or_else(|| PluginError::failed("those dimensions overflow"))?;

        let data = std::fs::read(&request.path)
            .map_err(|e| PluginError::failed(format!("could not read the file: {e}")))?;
        let body = data
            .get(offset..)
            .ok_or_else(|| PluginError::failed("the header offset is past the end of the file"))?;

        // Say what is actually wrong rather than reading a short plane: a
        // mistyped width is the overwhelmingly likely cause, and the numbers
        // are what the user needs to see to fix it.
        let need = plane_bytes.saturating_mul(frames);
        if body.len() < need {
            return Err(PluginError::failed(format!(
                "{width}x{height} {} x{frames} needs {need} bytes but only {} follow the header",
                RAW_TYPES
                    .iter()
                    .find(|(_, t)| *t == ty)
                    .map(|(n, _)| *n)
                    .unwrap_or("?"),
                body.len()
            )));
        }

        let mut planes = Vec::with_capacity(frames);
        for f in 0..frames {
            // A raw file can be enormous, so this is not ceremony: it is the
            // only way a user gets out of a wrong width they typed by mistake.
            if !host.progress(f as f32 / frames as f32) {
                return Err(PluginError::unsupported("cancelled"));
            }
            let chunk = &body[f * plane_bytes..(f + 1) * plane_bytes];
            planes.push(decode_plane(chunk, ty, le));
        }
        host.log(&format!("read {frames} {width}x{height} plane(s)"));

        Ok(ImportResult {
            image: ImageResult {
                width: width as u32,
                height: height as u32,
                channels: 1,
                slices: 1,
                frames,
                // I16 has no `PlaneData` of its own; it is carried in the u16
                // lane, offset into unsigned, exactly as the viewer does.
                pixel_type: if ty == PixelType::I16 {
                    PixelType::U16
                } else {
                    ty
                },
                planes,
                channel_colors: Vec::new(),
                metadata: None,
                name: name_of(&request.path),
            },
            // A headerless file states nothing about itself, so the dialog is
            // the only source of scale — but reporting it matters anyway: it is
            // what makes the resulting document measure in the units the user
            // said rather than in pixels.
            info: Some(fasttiff_plugin::api::StackInfo {
                name: name_of(&request.path),
                spacing: fasttiff_plugin::api::Spacing {
                    x: pixel_size,
                    y: pixel_size,
                    z: None,
                },
                unit: pixel_size.map(|_| "micron".to_string()),
                description: Some(format!(
                    "raw import: {width}x{height} {}, {} images",
                    RAW_TYPES
                        .iter()
                        .find(|(_, t)| *t == ty)
                        .map(|(n, _)| *n)
                        .unwrap_or("?"),
                    frames
                )),
                ..Default::default()
            }),
        })
    }
}

/// A file's stem, or a fallback when it has none.
fn name_of(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "raw".into())
}

/// The largest square side whose plane would fill `bytes` exactly.
///
/// Returns 512 when nothing divides, which is the conventional default and no
/// worse than any other guess.
fn square_guess(bytes: u64, sample_bytes: u64) -> u32 {
    if bytes == 0 || sample_bytes == 0 {
        return 512;
    }
    let px = bytes / sample_bytes;
    let side = (px as f64).sqrt() as u64;
    if side > 0 && side * side * sample_bytes == bytes {
        side as u32
    } else {
        512
    }
}

fn decode_plane(chunk: &[u8], ty: PixelType, le: bool) -> PlaneData {
    match ty {
        PixelType::U8 => PlaneData::U8(chunk.to_vec()),
        PixelType::F32 => PlaneData::F32(
            chunk
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&a| {
                    if le {
                        f32::from_le_bytes(a)
                    } else {
                        f32::from_be_bytes(a)
                    }
                })
                .collect(),
        ),
        PixelType::I16 => PlaneData::U16(
            chunk
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| {
                    let v = if le {
                        i16::from_le_bytes(b)
                    } else {
                        i16::from_be_bytes(b)
                    };
                    // Offset into unsigned rather than casting: the viewer
                    // shows u16, and a bare `as u16` would put the negative
                    // half above the positive one.
                    (v as i32 + 32768) as u16
                })
                .collect(),
        ),
        PixelType::U16 => PlaneData::U16(
            chunk
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| {
                    if le {
                        u16::from_le_bytes(b)
                    } else {
                        u16::from_be_bytes(b)
                    }
                })
                .collect(),
        ),
        // The dialog offers none of these, but this is how they travel: a
        // signed 32-bit sample as its bits in the `u32` lane, declared `I32`.
        PixelType::U32 | PixelType::I32 => PlaneData::U32(
            chunk
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| {
                    if le {
                        u32::from_le_bytes(b)
                    } else {
                        u32::from_be_bytes(b)
                    }
                })
                .collect(),
        ),
        PixelType::F64 => PlaneData::F64(
            chunk
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| {
                    if le {
                        f64::from_le_bytes(b)
                    } else {
                        f64::from_be_bytes(b)
                    }
                })
                .collect(),
        ),
    }
}

// ------------------------------------------------------------------ metadata

/// Report what the host says about the open file — ImageJ's **Image ▸ Show
/// Info**, and the smallest plugin that is actually useful.
///
/// It is also the only way to see the metadata half of the boundary working. A
/// filter that reads pixels proves the pixels crossed; nothing proves the
/// *calibration* crossed except a plugin that reads it and says so, and a
/// plugin that quietly assumes microns when the file said nothing is exactly
/// the failure this exists to make visible.
#[derive(Default)]
pub struct ShowInfo;

impl Plugin for ShowInfo {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.fasttiff.example.showinfo", "Show Info")
            .menu_path("Examples")
            .version(env!("CARGO_PKG_VERSION"))
            .author("FastTIFF")
            .description("Report the file's dimensions, spacing and calibration.")
    }

    fn run(&mut self, host: &mut dyn HostContext, _p: &Params) -> Result<Outcome, PluginError> {
        let image = host.image();
        let info = host.stack_info();
        let unit = info.unit.clone().unwrap_or_else(|| "pixels".into());

        let mut out = String::new();
        out.push_str(&format!("name: {}\n", info.name));
        out.push_str(&format!(
            "size: {}x{}, {} channel(s), {} slice(s), {} frame(s)\n",
            image.width, image.height, image.channels, image.slices, image.frames
        ));
        out.push_str(&format!("type: {:?}\n", image.pixel_type));
        out.push_str(&format!("mode: {:?}\n", info.mode));
        // Every one of these is `None` until the metadata actually crosses, so
        // "unknown" here is a real answer and not a placeholder.
        out.push_str(&format!(
            "pixel: {} x {} {unit}\n",
            fmt(info.spacing.x),
            fmt(info.spacing.y)
        ));
        out.push_str(&format!("z step: {} {unit}\n", fmt(info.spacing.z)));
        out.push_str(&format!(
            "frame interval: {} s\n",
            fmt(info.frame_interval_s)
        ));
        out.push_str(&match info.calibration {
            Some((c0, c1)) => format!("calibration: {c0} + {c1} * raw\n"),
            None => "calibration: none\n".to_string(),
        });
        if !info.channel_names.is_empty() {
            out.push_str(&format!("channels: {}\n", info.channel_names.join(", ")));
        }
        if let Some(d) = &info.description {
            out.push_str(&format!("description: {} bytes\n", d.len()));
        }

        host.log("read the file's metadata");
        Ok(Outcome::Message(out))
    }
}

fn fmt(v: Option<f64>) -> String {
    match v {
        Some(v) => format!("{v}"),
        None => "unknown".into(),
    }
}

// ------------------------------------------------------------------- exporter

/// Write the frame on screen as a grid of numbers.
///
/// Deliberately the dullest possible format. What an exporter in this crate has
/// to demonstrate is the *boundary* — that a shared library can be handed a
/// path and a set of dialog values, call back into the host for pixels, and be
/// judged by the bytes it leaves on disk. A format with a real encoder would
/// demonstrate the encoder.
///
/// The numbers are the file's own, read through `read_plane_f32` rather than
/// the windowed ones on screen: a value written into a text file is a
/// measurement, and rescaling it to wherever the contrast slider happens to sit
/// would quietly change what it says.
#[derive(Default)]
pub struct CsvExport;

impl Exporter for CsvExport {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.fasttiff.example.csv", "CSV (from library)")
            .version(env!("CARGO_PKG_VERSION"))
            .author("FastTIFF")
            .description("Write the frame on screen as comma-separated values.")
    }

    fn file_types(&self) -> Vec<FileType> {
        vec![FileType::new("Comma-separated values", &["csv"])]
    }

    fn params(&self, _host: &dyn HostContext) -> Vec<ParamDecl> {
        vec![
            ParamDecl::new("header", "Size header", ParamKind::Bool { default: true })
                .help("Write a leading `# widthxheight` comment line."),
            ParamDecl::new(
                "decimals",
                "Decimals",
                ParamKind::Int {
                    default: 3,
                    min: 0,
                    max: 9,
                },
            ),
        ]
    }

    fn export(
        &mut self,
        request: &ExportRequest,
        host: &mut dyn HostContext,
    ) -> Result<(), PluginError> {
        let info = host.image();
        let (w, h) = (info.width as usize, info.height as usize);
        if w == 0 || h == 0 {
            return Err(PluginError::unsupported("there is no image to write"));
        }
        let decimals = request.params.int("decimals", 3).clamp(0, 9) as usize;
        let header = request.params.bool("header", true);

        let mut plane = Vec::new();
        host.read_current_plane_f32(&mut plane)?;

        let mut out = String::new();
        if header {
            out.push_str(&format!("# {w}x{h}\n"));
        }
        for (y, row) in plane.chunks(w).enumerate() {
            for (x, v) in row.iter().enumerate() {
                if x > 0 {
                    out.push(',');
                }
                out.push_str(&format!("{v:.decimals$}"));
            }
            out.push('\n');
            // Cheap enough to check every row: `h` is a picture's height, not a
            // frame count, so this is thousands of calls at worst.
            if !host.progress((y + 1) as f32 / h as f32) {
                return Err(PluginError::unsupported("cancelled"));
            }
        }

        // Written in one go. A half-written CSV that stops mid-row looks like a
        // real file to whatever reads it next, and the host cannot tell the
        // difference either — the status it got back was `Ok`.
        std::fs::write(&request.path, out).map_err(|e| {
            PluginError::failed(format!("could not write {}: {e}", request.path.display()))
        })?;
        host.log("wrote the displayed frame as CSV");
        Ok(())
    }
}

// ------------------------------------------------------------ panic fixture

/// A plugin that panics, on purpose.
///
/// Nothing else can test the one guarantee the whole boundary rests on. Since
/// Rust 1.81 every `extern "C"` function carries an abort shim, so a panic
/// escaping a plugin's entry point kills the process **inside the plugin**,
/// before any host frame runs — no `catch_unwind` on the host side can save it.
/// The only thing that can is the guard `export_plugin!` wraps around every
/// entry point, and a guard nobody has ever fired is a guard nobody knows
/// works.
///
/// It is in the shipped example rather than hidden behind a `cfg` because the
/// test must exercise the *same* generated entry points as everything else; a
/// separately configured build would be testing different code. This crate is
/// `publish = false` and its library is a test fixture, not something a user
/// installs.
#[derive(Default)]
pub struct Panics;

impl Plugin for Panics {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.fasttiff.example.panics", "Panic (test fixture)")
            .menu_path("Examples")
            .version(env!("CARGO_PKG_VERSION"))
            .author("FastTIFF")
            .description("Panics when run. Exists so the host's containment can be tested.")
    }

    fn params(&self, _host: &dyn HostContext) -> Vec<ParamDecl> {
        vec![ParamDecl::new(
            "where",
            "Panic in",
            ParamKind::Choice {
                default: 0,
                options: vec!["run".into(), "the middle of a result".into()],
            },
        )]
    }

    fn run(&mut self, host: &mut dyn HostContext, params: &Params) -> Result<Outcome, PluginError> {
        if params.choice("where", 0) == 1 {
            // Worse than panicking straight away: the host has already been
            // handed part of a result and must discard it rather than open a
            // half-written document.
            let info = host.image();
            let mut buf = Vec::new();
            host.read_plane_f32(Plane::new(0, 0, 0), &mut buf)?;
            let _ = ImageResult {
                width: info.width,
                height: info.height,
                channels: 1,
                slices: 1,
                frames: 1,
                pixel_type: PixelType::F32,
                planes: vec![PlaneData::F32(buf)],
                channel_colors: Vec::new(),
                metadata: None,
                name: "never".into(),
            };
        }
        panic!("this plugin panics on purpose");
    }
}

// ----------------------------------------------------------------------- plot

/// Mean sample value along T, for the whole frame or for each region drawn.
///
/// What a timelapse is usually for: how bright something is, as it changes.
/// The whole frame answers "did anything happen"; a region answers "did it
/// happen *there*", which is the question a cell is.
///
/// # The shape a plot plugin has
///
/// There is no session here and no second entry point. [`Plot::wants`] asks the
/// host for a canvas tool, the host arms it, and every time the regions change
/// the host calls [`Plugin::run`] **again** — same plugin, same
/// [`Params`], a new [`HostContext::selection`]. So a plot is a plain function
/// of what is selected, and this stays an ordinary call that returns.
///
/// # Reading a region
///
/// A region is measured from a read of just its box — the tight box of the
/// pixels it covers, [`RowSpans::bounds`] — with
/// [`HostContextExt::read_region_f32`], which decodes only the strips or
/// tiles under the box, and [`RegionStats::add_box`] takes the pixels the
/// region covers out of it. A cell traced through a long stack of large
/// planes costs about the cell a plane, not the plane.
///
/// # Units
///
/// The file's own sample values, which is what [`HostContextExt::read_plane_f32`]
/// and `read_region_f32` promise — deliberately not the display's units, because a trace rescaled by
/// the contrast slider would move when the slider did while the specimen sat
/// still. The x axis is seconds when the file states a frame interval and
/// frame numbers when it does not, rather than seconds computed from a made-up
/// interval.
#[derive(Default)]
pub struct PlotMean;

impl Plugin for PlotMean {
    fn info(&self) -> PluginInfo {
        PluginInfo::new(
            "dev.fasttiff.example.plotmean",
            "Plot mean over time (from library)",
        )
        .menu_path("Examples")
        .version(env!("CARGO_PKG_VERSION"))
        .author("FastTIFF")
        .description(
            "Mean value of channel 1 along T, for the whole frame or for each region \
                 drawn. Loaded from a shared library.",
        )
    }

    fn run(
        &mut self,
        host: &mut dyn HostContext,
        _params: &Params,
    ) -> Result<Outcome, PluginError> {
        let info = host.image();
        if info.frames < 2 {
            return Err(PluginError::unsupported(
                "this stack has no time axis to plot along",
            ));
        }
        if info.plane_len() == 0 {
            return Err(PluginError::unsupported("the stack has no pixels"));
        }

        // Copied out before the first read, which takes `host` mutably.
        // Empty is not "no answer" — it is the whole frame, which is the
        // question this was asked before anything was drawn.
        let rois: Vec<Roi> = host.selection().to_vec();
        let interval = host.stack_info().frame_interval_s;

        // Resolved once rather than per frame: which pixels a region covers
        // are the same however many planes they are asked about.
        let regions: Vec<RowSpans> = rois
            .iter()
            .map(|r| r.spans(info.width, info.height))
            .collect();

        let mut traces = vec![Vec::with_capacity(info.frames); regions.len().max(1)];
        let mut buf = Vec::new();
        for t in 0..info.frames {
            if !host.progress(t as f32 / info.frames as f32) {
                return Ok(Outcome::Cancelled);
            }
            let plane = Plane::new(0, 0, t);
            if regions.is_empty() {
                host.read_plane_f32(plane, &mut buf)?;
                traces[0].push(mean_of(buf.iter().copied()));
                continue;
            }
            for (trace, spans) in traces.iter_mut().zip(&regions) {
                // The box around its pixels; a region with none on the image
                // has none.
                let Some(b) = spans.bounds() else {
                    trace.push(f32::NAN);
                    continue;
                };
                host.read_region_f32(plane, b, &mut buf)?;
                let mut stats = RegionStats::<f32>::new();
                stats.add_box(&buf, b, spans);
                trace.push(stats.raw_mean() as f32);
            }
        }

        let mut plot = Plot::new("Mean over time")
            .labels(
                if interval.is_some() {
                    "Time (s)"
                } else {
                    "T (frames)"
                },
                "Mean value",
            )
            .scale(0.0, interval.unwrap_or(1.0))
            .wants(SelectionKind::Regions);
        for (i, values) in traces.into_iter().enumerate() {
            let label = if regions.is_empty() {
                "Whole frame".to_string()
            } else {
                format!("Region {}", i + 1)
            };
            plot = plot.push(Series::new(label, values));
        }
        Ok(Outcome::Plot(Box::new(plot)))
    }
}

/// The mean of what was measured, or `NaN` when nothing was.
///
/// `NaN` rather than zero, because the api reads a non-finite point as a **gap**
/// and breaks the line there. Zero would draw a trace dipping to the bottom of
/// the chart, which reads as a measurement of darkness rather than as the
/// absence of one.
fn mean_of(values: impl Iterator<Item = f32>) -> f32 {
    let mut sum = 0.0f64;
    let mut n = 0u64;
    for v in values {
        sum += v as f64;
        n += 1;
    }
    if n == 0 {
        return f32::NAN;
    }
    (sum / n as f64) as f32
}

fasttiff_plugin::export_plugin! {
    plugins: [Invert, ShowInfo, PlotMean, Panics],
    importers: [RawImport],
    exporters: [CsvExport],
}

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
