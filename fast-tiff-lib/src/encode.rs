//! Turns pixel data back into a multi-frame TIFF file — the write-side
//! counterpart of `decode`. The API shape follows TinyTIFF's proven stack-writer
//! model (open with a fixed frame layout, append frames one at a time, finish),
//! the format coverage follows libtiff (None/LZW/PackBits/Deflate compression,
//! horizontal predictor, unsigned/signed integers at 8/16/32/64 bits and IEEE
//! floats at 16/32/64, chunky
//! or planar RGB, multi-strip), and the Rust idioms follow the `tiff` crate (a writer
//! generic over `Write + Seek`, so files and in-memory `Cursor`s both work).
//!
//! Layout choices are made for *this* library's reader:
//! - Output is always **little-endian**, and an uncompressed frame defaults to
//!   a **single strip** — a plane [`Frame::read`](crate::Frame::read) hands
//!   back borrowed from the file (and ImageJ's own default layout), so files
//!   written here scrub back with no decode work at all.
//! - Pixel data is written append-only as frames arrive (nothing buffered but
//!   the current frame's strips); the IFD chain is assembled at `finish()`,
//!   which needs one seek to patch the header's first-IFD offset. This is also
//!   what makes the ImageJ `images=N` line trivially correct — the plane count
//!   is known by then.
//! - Compressed frames default to ~256 KiB strips, which is what lets the
//!   reader's parallel strip decompression engage; strips of one frame are
//!   themselves compressed in parallel here when the frame is large.
//!
//! Classic TIFF only: offsets are 32-bit, so the file must stay under 4 GiB
//! (checked, with a clear error). Tiles are out of scope — matching the reader.
//!
//! A frame's samples are stored as they are given, of every type and under
//! every metadata but one: OME-XML has no name for a half float or a 64-bit
//! integer, so under OME metadata those are stored as a type it has a name
//! for and that holds the same values ([`OmeHalfFloats`],
//! [`WriterOptions::metadata_format`]).
//!
//! Both sample interleavings are written: chunky by default (the layout the
//! reader's zero-copy and fused paths are tuned for), or planar via
//! `WriterOptions::planar`, which emits `PlanarConfiguration=2` and splits
//! strips per sample plane. An absent tag is chunky per TIFF6, so the default
//! output carries no PlanarConfiguration entry at all.

use crate::error::{bail, err, Context, ErrorKind, OptionContext, Result};
use crate::ifd::TiffFlavor;
use crate::index::{
    Compression, TAG_BITS_PER_SAMPLE, TAG_COMPRESSION, TAG_IMAGE_DESCRIPTION, TAG_IMAGE_LENGTH,
    TAG_IMAGE_WIDTH, TAG_INK_SET, TAG_PHOTOMETRIC, TAG_PLANAR_CONFIG, TAG_PREDICTOR,
    TAG_ROWS_PER_STRIP, TAG_SAMPLES_PER_PIXEL, TAG_SAMPLE_FORMAT, TAG_STRIP_BYTE_COUNTS,
    TAG_STRIP_OFFSETS, TAG_X_RESOLUTION, TAG_Y_RESOLUTION,
};
use crate::metadata::{self, MetadataFormat, StackMetaWrite, WriteGeometry};
use rayon::prelude::*;
use std::borrow::Cow;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

/// ExtraSamples (tag 338): declares samples beyond the photometric base, in
/// either interleaving (write-side only — the reader splits planes regardless).
const TAG_EXTRA_SAMPLES: u16 = 338;
/// ResolutionUnit (tag 296): 1 = none. We write pixel *size* through
/// XResolution/YResolution and carry the unit name in the metadata text
/// (matching ImageJ), so the standardized unit is left unspecified.
const TAG_RESOLUTION_UNIT: u16 = 296;
/// ImageJ's binary per-channel LUT/range block (tag 50839) and the array of its
/// sub-block byte lengths (tag 50838) — written on the first IFD when the
/// metadata carries per-channel LUTs or an overlay. See
/// `metadata::imagej::serialize_ij_metadata`.
const TAG_IJ_METADATA_BYTE_COUNTS: u16 = 50838;
const TAG_IJ_METADATA: u16 = 50839;

/// Classic TIFF stores every offset as a u32, so nothing may live at or past
/// 4 GiB. Files that would exceed this are automatically written as BigTIFF
/// instead (see `finish`).
const MAX_CLASSIC_TIFF: u64 = u32::MAX as u64;

/// The type of one sample, mapping onto TIFF's (BitsPerSample, SampleFormat)
/// tag pair: what a [`TiffWriter`] writes every frame as, and what
/// [`FrameInfo::sample_type`](crate::FrameInfo::sample_type) says a frame of a
/// file stores.
///
/// [`F16`](Self::F16) is an IEEE 754 half float. Rust has no type for one, so
/// it is written from its bits ([`TiffWriter::write_frame_bytes`]) and read
/// as `f32` ([`File`](crate::units::File)) or `f64`
/// ([`FileF64`](crate::units::FileF64)), both of which hold every half
/// exactly, or as its stored bits ([`Stored`](crate::units::Stored)). OME-XML
/// has no half float: [`OmeHalfFloats`] says what the writer does about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleType {
    U8,
    I8,
    U16,
    I16,
    F16,
    U32,
    I32,
    F32,
    U64,
    I64,
    F64,
}

impl SampleType {
    /// TIFF `BitsPerSample` for this type.
    pub fn bits(self) -> u16 {
        match self {
            SampleType::U8 | SampleType::I8 => 8,
            SampleType::U16 | SampleType::I16 | SampleType::F16 => 16,
            SampleType::U32 | SampleType::I32 | SampleType::F32 => 32,
            SampleType::U64 | SampleType::I64 | SampleType::F64 => 64,
        }
    }

    /// Bytes per sample (`bits / 8`).
    pub fn bytes(self) -> usize {
        self.bits() as usize / 8
    }

    /// TIFF `SampleFormat` code: 1 = unsigned, 2 = signed, 3 = IEEE float.
    fn format_code(self) -> u16 {
        match self {
            SampleType::U8 | SampleType::U16 | SampleType::U32 | SampleType::U64 => 1,
            SampleType::I8 | SampleType::I16 | SampleType::I32 | SampleType::I64 => 2,
            SampleType::F16 | SampleType::F32 | SampleType::F64 => 3,
        }
    }

    /// Whether this is an IEEE float, which takes the floating-point
    /// predictor (3) rather than horizontal differencing (2).
    fn is_float(self) -> bool {
        self.format_code() == 3
    }

    /// The type a file with OME metadata stores these samples as: this one
    /// when OME-XML has a name for it, or else one it has a name for and that
    /// holds the values. Never a smaller one.
    fn stored_under_ome(self, half_floats: OmeHalfFloats) -> SampleType {
        match (self, half_floats) {
            (SampleType::F16, OmeHalfFloats::WidenToF32) => SampleType::F32,
            // Exact to 2^53, and past it for the values `exact_in_f64` takes.
            (SampleType::U64 | SampleType::I64, _) => SampleType::F64,
            (t, _) => t,
        }
    }

    /// The OME `Pixels/@Type` name of samples stored as this type (`uint16`,
    /// `float`, …), for the OME-XML writer. Two kinds have no name of their
    /// own. A half float, when it is stored as one
    /// ([`OmeHalfFloats::KeepF16Marked`]), is a `float`, beside an annotation
    /// saying it is 16 bits wide. A 64-bit integer is never stored under OME
    /// metadata ([`stored_under_ome`](Self::stored_under_ome)); `double` is
    /// what it becomes.
    fn ome_pixel_type(self) -> &'static str {
        match self {
            SampleType::U8 => "uint8",
            SampleType::I8 => "int8",
            SampleType::U16 => "uint16",
            SampleType::I16 => "int16",
            SampleType::U32 => "uint32",
            SampleType::I32 => "int32",
            SampleType::F16 | SampleType::F32 => "float",
            SampleType::U64 | SampleType::I64 | SampleType::F64 => "double",
        }
    }
}

/// How [`SampleType::F16`] frames are stored in a file with OME metadata,
/// which has no pixel type for them: OME-XML's `float` is 32 bits.
/// [`WriterOptions::ome_half_floats`] chooses. The frames given to the writer
/// are half floats either way, and nothing else is affected: without OME
/// metadata half floats are always stored as they are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OmeHalfFloats {
    /// Widen each sample to the `f32` it exactly is: an ordinary OME-TIFF of
    /// 32-bit floats, as readers expect one, at twice the bytes before
    /// compression. Infinities, both zeros and NaN payloads come through.
    #[default]
    WidenToF32,
    /// Keep the 16-bit samples. OME-XML can only call them `float`, so the
    /// document also carries an annotation that they are halves: a
    /// `MapAnnotation` of the image, in the namespace
    /// `https://github.com/konung-yaropolk/FastTIFF`, with `SampleType` =
    /// `float16`.
    ///
    /// **For this crate to read back, not for exchange.** Its reader takes a
    /// sample's type and size from the TIFF tags, which are right, and gives
    /// the halves back exactly. A reader that goes by the XML finds 32-bit
    /// floats where there are 16-bit ones: Bio-Formats (8.0, as Fiji has it)
    /// shows wrong values and reports no error. No reader is known to look for
    /// the annotation; tifffile (2026.4) reads the halves because it, too,
    /// goes by the tags.
    KeepF16Marked,
}

/// Everything fixed about the stack before the first frame is written. Every
/// frame must share this geometry — the same invariant the reader enforces on
/// open. Built with [`WriterOptions::new`] plus chained setters:
///
/// ```
/// use fast_tiff_lib::{Compression, SampleType, WriterOptions};
/// let opts = WriterOptions::new(512, 512, SampleType::U16)
///     .compression(Compression::Deflate)
///     .predictor(true);
/// ```
#[derive(Clone, Debug)]
pub struct WriterOptions {
    width: u32,
    height: u32,
    sample_type: SampleType,
    samples_per_pixel: u16,
    planar: bool,
    cmyk: bool,
    compression: Compression,
    compression_level: Option<i32>,
    predictor: bool,
    rows_per_strip: Option<u32>,
    force_bigtiff: bool,
    metadata: Option<StackMetaWrite>,
    metadata_format: MetadataFormat,
    ome_half_floats: OmeHalfFloats,
    description: Option<String>,
}

impl WriterOptions {
    pub fn new(width: u32, height: u32, sample_type: SampleType) -> Self {
        Self {
            width,
            height,
            sample_type,
            samples_per_pixel: 1,
            planar: false,
            cmyk: false,
            compression: Compression::None,
            compression_level: None,
            predictor: false,
            rows_per_strip: None,
            force_bigtiff: false,
            metadata: None,
            metadata_format: MetadataFormat::ImageJ,
            ome_half_floats: OmeHalfFloats::default(),
            description: None,
        }
    }

    /// Samples per pixel: 1 (default) writes single-plane grayscale frames;
    /// 3 writes RGB. Data passed to `write_frame_*` is
    /// `width * height * samples_per_pixel` samples, in the interleaving
    /// [`planar`](Self::planar) selects (interleaved per pixel by default).
    pub fn samples_per_pixel(mut self, spp: u16) -> Self {
        self.samples_per_pixel = spp;
        self
    }

    /// Write multi-sample frames as **planar** (`PlanarConfiguration=2`): each
    /// sample stored as its own whole plane, one after another, instead of the
    /// default chunky interleaving (`PlanarConfiguration=1`).
    ///
    /// **This changes the layout `write_frame_*` expects.** The buffer is
    /// always laid out the way the file is, so no reordering pass sits between
    /// caller and disk. For a 3-sample frame:
    ///
    /// - chunky (default): `R0 G0 B0  R1 G1 B1  R2 G2 B2 …`
    /// - planar: `R0 R1 R2 …  G0 G1 G2 …  B0 B1 B2 …`
    ///
    /// The total length is identical either way, so passing chunky data with
    /// this set (or vice versa) is **not** caught by the length check — it
    /// silently scrambles the image. This is the layout a `(C, H, W)` numpy
    /// array already has, and what `tifffile` writes for one.
    ///
    /// Ignored when `samples_per_pixel` is 1: the two layouts are then
    /// byte-identical, and TIFF6 calls PlanarConfiguration irrelevant in that
    /// case, so the tag is simply not written.
    ///
    /// Chunky remains the default and is what the reader's zero-copy path is
    /// tuned for; reach for this when a consuming tool specifically needs
    /// separate planes.
    pub fn planar(mut self, on: bool) -> Self {
        self.planar = on;
        self
    }

    /// Tag the frames as **CMYK** (`PhotometricInterpretation=5`, "Separated",
    /// with `InkSet=1`) instead of letting the sample count pick between
    /// grayscale and RGB.
    ///
    /// This changes only the *labelling*: the samples you pass are written
    /// through untouched, in C, M, Y, K order, and are interpreted as ink
    /// coverage rather than light. No conversion happens on the way out — if
    /// you have RGB values, convert them yourself first.
    ///
    /// Requires 4 or more samples per pixel and an unsigned 8- or 16-bit sample
    /// type, which is exactly what the reader's `FrameInfo::is_cmyk` accepts;
    /// anything else is rejected when the writer is constructed rather than
    /// producing a file this crate would refuse to convert. Samples past the
    /// fourth are declared in `ExtraSamples`, as they are for RGB.
    ///
    /// Without this, 3-or-more samples are tagged RGB, so a 4-sample write
    /// would claim to be RGB-plus-alpha.
    pub fn cmyk(mut self, on: bool) -> Self {
        self.cmyk = on;
        self
    }

    /// Strip compression: `None` (default), `Lzw`, `PackBits`, `Deflate`, or
    /// `Zstd` (tag 50000, the libtiff/GDAL extension).
    pub fn compression(mut self, compression: Compression) -> Self {
        self.compression = compression;
        self
    }

    /// Compression effort level, for the codecs that have one: Deflate takes
    /// 0..=9 (clamped) and Zstd 1..=22 (negative = faster-than-1 modes). Ignored
    /// for `Lzw`/`PackBits`, which have no level. Unset applies the lib defaults:
    /// `DEFAULT_DEFLATE_LEVEL` (6) and `DEFAULT_ZSTD_LEVEL` (3).
    pub fn compression_level(mut self, level: i32) -> Self {
        self.compression_level = Some(level);
        self
    }

    /// Predictor pass before compression — usually shrinks LZW/Deflate output
    /// on continuous-tone data. Integer samples get TIFF Predictor 2
    /// (horizontal differencing, every width); floats (`F16`, `F32`, `F64`)
    /// get Predictor 3 (the TechNote 3 floating-point predictor, as libtiff
    /// and tifffile write for float data — tifffile refuses Predictor 2 on
    /// floats). What counts is the type the file stores, which under OME
    /// metadata can be a float where the samples given are not
    /// ([`metadata_format`](Self::metadata_format)).
    ///
    /// Bio-Formats (8.0, as Fiji has it) does not read Predictor 3, so leave
    /// this off for float files meant for it.
    pub fn predictor(mut self, on: bool) -> Self {
        self.predictor = on;
        self
    }

    /// Rows per strip. Default: the whole frame as one strip when uncompressed
    /// (the reader's zero-copy layout), or ~256 KiB strips when compressed
    /// (parallel-decompression-friendly).
    pub fn rows_per_strip(mut self, rows: u32) -> Self {
        self.rows_per_strip = Some(rows);
        self
    }

    /// Force BigTIFF output (magic 43, 64-bit offsets). Rarely needed: the
    /// writer upgrades to BigTIFF **automatically** when the file grows past
    /// classic TIFF's 4 GiB offset limit; this knob forces it for smaller
    /// files (e.g. interop testing).
    pub fn bigtiff(mut self, force: bool) -> Self {
        self.force_bigtiff = force;
        self
    }

    /// Embed stack metadata, rendered in the [`metadata_format`] dialect
    /// (ImageJ by default) into the `ImageDescription` tag at `finish()`.
    /// Mutually exclusive with [`description`](Self::description).
    ///
    /// [`metadata_format`]: Self::metadata_format
    pub fn metadata(mut self, meta: StackMetaWrite) -> Self {
        self.metadata = Some(meta);
        self
    }

    /// The dialect [`metadata`](Self::metadata) is serialized in — `ImageJ`
    /// (default) or `Ome`. Has no effect without `metadata(..)`.
    ///
    /// `Ome` metadata also decides how two kinds of sample are stored, OME-XML
    /// having no pixel type for them. Frames are given to the writer as
    /// [`SampleType`] says all the same:
    ///
    /// - [`F16`](SampleType::F16) as 32-bit floats, or as they are and marked:
    ///   [`ome_half_floats`](Self::ome_half_floats).
    /// - [`I64`](SampleType::I64) and [`U64`](SampleType::U64) as 64-bit
    ///   floats, OME's `double`. A double holds every integer up to 2^53, and
    ///   past it only some. A frame with a value it does not hold is refused
    ///   ([`ErrorKind::InvalidInput`], naming the frame and the value) and
    ///   nothing of that call is written, but the frames before it are in the
    ///   file, which is no TIFF until [`finish`](TiffWriter::finish): delete
    ///   it, or finish it without the rest. `ImageJ` metadata, or none, keeps
    ///   the integers.
    pub fn metadata_format(mut self, format: MetadataFormat) -> Self {
        self.metadata_format = format;
        self
    }

    /// How [`SampleType::F16`] frames are stored under `Ome` metadata: widened
    /// to `f32` (the default), for any OME-TIFF reader, or kept as half floats
    /// and marked, for this crate to read. Has no effect on any other type or
    /// under any other metadata.
    pub fn ome_half_floats(mut self, how: OmeHalfFloats) -> Self {
        self.ome_half_floats = how;
        self
    }

    /// Embed a verbatim `ImageDescription` text instead of structured metadata
    /// (mutually exclusive with [`metadata`](Self::metadata)).
    pub fn description(mut self, text: impl Into<String>) -> Self {
        self.description = Some(text.into());
        self
    }
}

/// Streaming multi-frame TIFF writer: construct with a fixed frame layout,
/// append frames with `write_frame_*`, then call [`finish`](Self::finish)
/// (which writes the IFD chain and patches the header — without it the file
/// has no directory and is unreadable).
///
/// ```no_run
/// use fast_tiff_lib::{SampleType, TiffWriter, WriterOptions};
/// # fn main() -> fast_tiff_lib::Result<()> {
/// let opts = WriterOptions::new(256, 256, SampleType::U16);
/// let mut writer = TiffWriter::create("stack.tif", opts)?;
/// let frame = vec![0u16; 256 * 256];
/// writer.write_frame_u16(&frame)?;
/// writer.finish()?;
/// # Ok(())
/// # }
/// ```
pub struct TiffWriter<W: Write + Seek> {
    w: W,
    /// Current absolute file position (tracked, so the data path never seeks).
    pos: u64,
    /// Strip locations of every frame written so far, for `finish()`'s IFDs.
    frames: Vec<FrameStrips>,
    // Validated, resolved copies of the options:
    /// The type of the samples the caller gives.
    sample_type: SampleType,
    shape: Shape,
    /// How `shape` lies in the file, as the type the file stores. Settled by
    /// the first frame: see [`TiffWriter::relayout`].
    layout: Layout,
    /// True when frames are tagged Separated (CMYK) rather than letting the
    /// sample count choose grayscale or RGB. Validated at construction.
    cmyk: bool,
    compression_level: Option<i32>,
    force_bigtiff: bool,
    metadata: Option<StackMetaWrite>,
    metadata_format: MetadataFormat,
    ome_half_floats: OmeHalfFloats,
    description: Option<String>,
    /// Physical pixel size (width, height, in the metadata's unit), from
    /// [`StackMetaWrite::pixel_size`]. Written as XResolution/YResolution tags
    /// (`resolution = 1 / size`) on every IFD.
    pixel_size: Option<(f64, f64)>,
}

/// A frame's geometry and storage options: everything but its sample type
/// that a [`Layout`] is worked out from.
#[derive(Clone, Copy)]
struct Shape {
    width: u32,
    height: u32,
    spp: usize,
    /// True when samples are written as separate whole planes
    /// (`PlanarConfiguration=2`). Already normalized: never true for `spp == 1`,
    /// where the two layouts are byte-identical.
    planar: bool,
    compression: Compression,
    predictor: bool,
    /// [`WriterOptions::rows_per_strip`], as it was asked for.
    rows_per_strip: Option<u32>,
}

/// How a frame lies in the file.
#[derive(Clone, Copy)]
struct Layout {
    /// The type the file stores the samples as: the one they are given as,
    /// but under OME metadata (see [`SampleType::stored_under_ome`]).
    stored: SampleType,
    /// TIFF Predictor tag value: 1 = off, 2 = integer horizontal differencing,
    /// 3 = floating-point (TechNote 3), by the stored type.
    predictor_tag: u16,
    rows_per_strip: u32,
    /// Bytes in one strip-splittable row: `width * spp * sample_bytes` chunky,
    /// `width * sample_bytes` planar (a planar row holds one sample plane's
    /// pixels only).
    row_bytes: usize,
    /// Bytes in one strip-splittable *image*: the whole frame when chunky, one
    /// sample plane when planar. Strips never span a plane boundary, so this is
    /// what the strip split resets on.
    plane_bytes: usize,
    /// Samples in a frame, whatever their type.
    frame_samples: usize,
}

impl Shape {
    /// This frame stored as `stored`. An error when it would not fit in the
    /// address space.
    fn layout(&self, stored: SampleType) -> Result<Layout> {
        // Predictor 2 for integers (any width), Predictor 3 for floats —
        // matching what libtiff chooses for the same data.
        let predictor_tag: u16 = match (self.predictor, stored.is_float()) {
            (false, _) => 1,
            (true, true) => 3,
            (true, false) => 2,
        };
        let Shape {
            width, height, spp, ..
        } = *self;
        // Planar splits the frame into `spp` images of `width`-sample rows;
        // chunky is one image of `width * spp`-sample rows. Either way the
        // frame is the same total size — only the strip split differs.
        let n_planes = if self.planar { spp } else { 1 };
        // Checked: a geometry whose frame does not fit in memory would wrap in
        // a release build to some small size, every frame of that size would
        // be accepted, and the file left behind is one the reader refuses.
        let overflow = || {
            format!(
                "frame geometry overflows address space: {width}x{height} x {spp} sample(s)/px x {} byte(s)/sample",
                stored.bytes()
            )
        };
        let row_bytes = (width as usize)
            .checked_mul(spp / n_planes)
            .and_then(|v| v.checked_mul(stored.bytes()))
            .with_context(ErrorKind::TooLarge, overflow)?;
        let plane_bytes = row_bytes
            .checked_mul(height as usize)
            .with_context(ErrorKind::TooLarge, overflow)?;
        let frame_bytes = plane_bytes
            .checked_mul(n_planes)
            .with_context(ErrorKind::TooLarge, overflow)?;
        let rows_per_strip = match self.rows_per_strip {
            Some(r) => r.clamp(1, height),
            // Uncompressed: one strip per frame — the reader's zero-copy fast
            // path. Compressed: ~256 KiB strips, so large frames decompress in
            // parallel on the way back in.
            None if self.compression == Compression::None => height,
            None => (((256 * 1024) / row_bytes.max(1)).max(1) as u32).min(height),
        };
        Ok(Layout {
            stored,
            predictor_tag,
            rows_per_strip,
            row_bytes,
            plane_bytes,
            frame_samples: frame_bytes / stored.bytes(),
        })
    }
}

/// A predictor pass, detached from the writer so frames can take it in
/// parallel.
#[derive(Clone, Copy)]
struct Predict {
    tag: u16,
    row_bytes: usize,
    stride: usize,
    sample_bytes: usize,
}

impl Predict {
    /// The frame with the predictor applied, or the frame itself when there is
    /// none.
    fn apply<'a>(self, data: &'a [u8]) -> Cow<'a, [u8]> {
        match self.tag {
            2 => {
                let mut owned = data.to_vec();
                apply_predictor(&mut owned, self.row_bytes, self.stride, self.sample_bytes);
                Cow::Owned(owned)
            }
            3 => {
                let mut owned = data.to_vec();
                apply_float_predictor(&mut owned, self.row_bytes, self.stride, self.sample_bytes);
                Cow::Owned(owned)
            }
            _ => Cow::Borrowed(data),
        }
    }
}

/// A frame's samples, given as `given`, in the type the file stores them as
/// where that is another: one of the few conversions
/// [`SampleType::stored_under_ome`] calls for. `frame` is its number, to say
/// in an error.
fn converted(data: &[u8], given: SampleType, stored: SampleType, frame: usize) -> Result<Vec<u8>> {
    match (given, stored) {
        (SampleType::F16, SampleType::F32) => Ok(halves_as_f32(data)),
        (SampleType::I64, SampleType::F64) => as_doubles(data, given, frame, |b| {
            let v = i64::from_le_bytes(b);
            (v as f64, v.unsigned_abs(), v)
        }),
        (SampleType::U64, SampleType::F64) => as_doubles(data, given, frame, |b| {
            let v = u64::from_le_bytes(b);
            (v as f64, v, v)
        }),
        _ => bail!(Internal, "no conversion from {given:?} to {stored:?}"),
    }
}

/// A frame of half floats as little-endian `f32`s, each exactly the half it
/// was: as bits, so a NaN keeps its payload.
fn halves_as_f32(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0; data.len() * 2];
    let singles = out.as_chunks_mut::<4>().0;
    for (single, half) in singles.iter_mut().zip(data.as_chunks::<2>().0) {
        *single = crate::decode::f16_to_f32_bits(u16::from_le_bytes(*half)).to_le_bytes();
    }
    out
}

/// A frame of 64-bit integers as little-endian doubles, refused at the first
/// one no double is. `parts` gives a sample as a double, its magnitude, and
/// itself.
fn as_doubles<V: std::fmt::Display>(
    data: &[u8],
    given: SampleType,
    frame: usize,
    parts: impl Fn([u8; 8]) -> (f64, u64, V),
) -> Result<Vec<u8>> {
    let mut out = vec![0; data.len()];
    let doubles = out.as_chunks_mut::<8>().0;
    for (i, (o, bytes)) in doubles.iter_mut().zip(data.as_chunks::<8>().0).enumerate() {
        let (double, magnitude, v) = parts(*bytes);
        if !exact_in_f64(magnitude) {
            bail!(
                InvalidInput,
                "sample {i} of frame {frame} is {v}, which no 64-bit float is exactly: OME-XML \
                 has no 64-bit integer, so with OME metadata {given:?} samples are stored as \
                 doubles; ImageJ metadata, or none, keeps them as they are"
            );
        }
        *o = double.to_le_bytes();
    }
    Ok(out)
}

/// Whether an integer of this magnitude is exactly some `f64`: whether its
/// bits, from the highest set to the lowest, fit in the 53 a double has. Asked
/// of the bits and not by casting to `f64` and back, since the cast back
/// saturates: `u64::MAX` rounds up to 2^64, which comes back as `u64::MAX`.
fn exact_in_f64(magnitude: u64) -> bool {
    const EVERY_INTEGER_TO: u64 = 1 << f64::MANTISSA_DIGITS;
    magnitude <= EVERY_INTEGER_TO
        || u64::BITS - magnitude.leading_zeros() - magnitude.trailing_zeros()
            <= f64::MANTISSA_DIGITS
}

struct FrameStrips {
    offsets: Vec<u64>,
    byte_counts: Vec<u64>,
}

/// The pixel size the resolution tags are written from: the metadata
/// builder's, when it is a real size.
fn pixel_size_of(meta: Option<&StackMetaWrite>) -> Option<(f64, f64)> {
    meta.and_then(|m| m.pixel_width.zip(m.pixel_height))
        .filter(|(w, h)| w.is_finite() && *w > 0.0 && h.is_finite() && *h > 0.0)
}

impl TiffWriter<BufWriter<File>> {
    /// Create `path` (truncating any existing file) and write a stack to it
    /// through a buffered writer.
    pub fn create(path: impl AsRef<Path>, options: WriterOptions) -> Result<Self> {
        let file = File::create(path.as_ref())
            .with_context(|| format!("could not create {}", path.as_ref().display()))?;
        Self::new(BufWriter::new(file), options)
    }
}

impl<W: Write + Seek> TiffWriter<W> {
    /// Wrap any `Write + Seek` sink (a file, an in-memory
    /// `std::io::Cursor<Vec<u8>>`, ...). Validates the options and writes the
    /// 8-byte TIFF header immediately.
    pub fn new(mut w: W, options: WriterOptions) -> Result<Self> {
        let WriterOptions {
            width,
            height,
            sample_type,
            samples_per_pixel,
            planar,
            cmyk,
            compression,
            compression_level,
            predictor,
            rows_per_strip,
            force_bigtiff,
            metadata,
            metadata_format,
            ome_half_floats,
            description,
        } = options;

        if width == 0 || height == 0 {
            bail!(
                InvalidInput,
                "frame dimensions must be non-zero (got {width}x{height})"
            );
        }
        if samples_per_pixel == 0 {
            bail!(InvalidInput, "samples_per_pixel must be at least 1");
        }
        if let Compression::Other(code) = compression {
            bail!(
                Unsupported,
                "cannot write unsupported compression scheme {code} (use None/Lzw/PackBits/Deflate/Zstd)"
            );
        }
        // Refused here rather than at the first frame, so that a build without
        // the codec says so before anything has been written.
        if compression == Compression::Zstd && cfg!(not(feature = "codec-zstd")) {
            bail!(
                Unavailable,
                "ZSTD output needs the `codec-zstd` feature (a C dependency, so it is \
                 unavailable on wasm)"
            );
        }
        // Reject a CMYK request the reader would not accept back, rather than
        // writing a file that opens but refuses to convert. These are the same
        // conditions `FrameInfo::is_cmyk` checks.
        if cmyk {
            if samples_per_pixel < 4 {
                bail!(
                    InvalidInput,
                    "cmyk() needs at least 4 samples per pixel (C, M, Y, K); got {samples_per_pixel}"
                );
            }
            if !matches!(sample_type, SampleType::U8 | SampleType::U16) {
                bail!(
                    InvalidInput,
                    "cmyk() is defined for unsigned 8- or 16-bit samples; got {sample_type:?}"
                );
            }
        }
        if metadata.is_some() && description.is_some() {
            bail!(
                InvalidInput,
                "metadata(..) and description(..) are mutually exclusive (both write tag 270)"
            );
        }
        // ASCII fields are NUL-terminated, so an interior NUL would silently
        // truncate the text on read-back. Reject up front instead of writing a
        // broken file; the ImageJ dialect additionally forbids newlines / '='.
        if description.as_deref().is_some_and(|d| d.contains('\0')) {
            bail!(
                InvalidInput,
                "description must not contain NUL bytes (TIFF ASCII fields are NUL-terminated)"
            );
        }
        if let Some(meta) = &metadata {
            meta.validate_text(metadata_format == MetadataFormat::ImageJ)?;
        }
        let pixel_size = pixel_size_of(metadata.as_ref());

        let spp = samples_per_pixel as usize;
        let shape = Shape {
            width,
            height,
            spp,
            // PlanarConfiguration is irrelevant for single-sample data (TIFF6),
            // and the two layouts are byte-identical there — normalize it away
            // so every check downstream (and the tag emission) has one meaning.
            planar: planar && spp > 1,
            compression,
            predictor,
            rows_per_strip,
        };
        let ome = metadata.is_some() && metadata_format == MetadataFormat::Ome;
        let layout = shape.layout(if ome {
            sample_type.stored_under_ome(ome_half_floats)
        } else {
            sample_type
        })?;

        // Reserve 16 zero bytes and start pixel data at offset 16: enough
        // room for either header. finish() writes the real one — classic
        // (8 bytes + 8 legal pad bytes) or BigTIFF (16 bytes) — once it knows
        // whether the file outgrew classic TIFF's 4 GiB offsets. This is what
        // makes the BigTIFF upgrade automatic with zero re-writing of pixel
        // data: offsets are identical under both headers.
        w.write_all(&[0u8; 16])?;

        Ok(Self {
            w,
            pos: 16,
            frames: Vec::new(),
            sample_type,
            shape,
            layout,
            cmyk,
            compression_level,
            force_bigtiff,
            metadata,
            metadata_format,
            ome_half_floats,
            description,
            pixel_size,
        })
    }

    /// Borrow the output stream without changing its position or flushing it.
    pub fn get_ref(&self) -> &W {
        &self.w
    }

    /// Number of frames (planes) written so far.
    pub fn frames_written(&self) -> usize {
        self.frames.len()
    }

    /// Replace the structured metadata — calibration, channel names and
    /// LUTs, display mode, the trailing description — that
    /// [`finish`](Self::finish) writes, at any point before it.
    ///
    /// Nothing of it is in the file until `finish`, so metadata need not be
    /// settled before the first frame: a stream whose colours or calibration
    /// are only known once some of the data has been seen can say so then.
    /// Checked as [`WriterOptions::metadata`] is at construction. Replaces a
    /// verbatim [`WriterOptions::description`] too, the two writing the same
    /// tag.
    ///
    /// One thing is settled by the first frame: whether the samples are stored
    /// the way OME metadata has them ([`WriterOptions::metadata_format`] says
    /// for which types that is another way). A writer of such a type whose
    /// frames went in without OME metadata refuses it here, so one that is to
    /// learn it late starts with some, if only [`StackMetaWrite::new`], and
    /// replaces it.
    pub fn set_metadata(&mut self, meta: StackMetaWrite) -> Result<()> {
        meta.validate_text(self.metadata_format == MetadataFormat::ImageJ)?;
        self.relayout(self.metadata_format == MetadataFormat::Ome)?;
        self.pixel_size = pixel_size_of(Some(&meta));
        self.metadata = Some(meta);
        self.description = None;
        Ok(())
    }

    /// Replace what `finish` writes as the `ImageDescription` with this text,
    /// verbatim — the late form of [`WriterOptions::description`], with the
    /// same check. Replaces structured metadata set before, the two writing
    /// the same tag.
    pub fn set_description(&mut self, text: impl Into<String>) -> Result<()> {
        let text = text.into();
        if text.contains('\0') {
            bail!(
                InvalidInput,
                "description must not contain NUL bytes (TIFF ASCII fields are NUL-terminated)"
            );
        }
        self.relayout(false)?;
        self.metadata = None;
        self.pixel_size = None;
        self.description = Some(text);
        Ok(())
    }

    /// Store samples the way a file with OME metadata does (`ome`), or as they
    /// are given. Until the first frame that can change with the metadata.
    /// After it the samples are in the file: stored as given they cannot be
    /// made OME's, and stored as OME's they stay so, any description being
    /// true of them.
    fn relayout(&mut self, ome: bool) -> Result<()> {
        let stored = if ome {
            self.sample_type.stored_under_ome(self.ome_half_floats)
        } else {
            self.sample_type
        };
        if stored == self.layout.stored {
            return Ok(());
        }
        if self.frames.is_empty() {
            self.layout = self.shape.layout(stored)?;
        } else if ome {
            bail!(
                InvalidInput,
                "{} frame(s) are in the file as {:?} samples, which OME-XML has no pixel type \
                 for: give the writer OME metadata before its first frame, to replace later",
                self.frames.len(),
                self.sample_type
            );
        }
        Ok(())
    }

    /// Append one frame from raw **little-endian** sample bytes — the
    /// escape hatch that covers every `SampleType`, including the signed and
    /// 32-bit-integer ones without a typed method (on a little-endian host,
    /// `bytemuck::cast_slice` turns any `&[i16]`/`&[u32]`/... into these bytes
    /// for free). Length must be exactly
    /// `width * height * samples_per_pixel * bytes_per_sample`; multi-sample
    /// data is chunky (interleaved per pixel) unless [`WriterOptions::planar`]
    /// was set, in which case it is plane-major (all of sample 0, then all of
    /// sample 1, …). Both layouts are the same length, so the check below
    /// cannot tell them apart — see that method.
    ///
    /// The bytes are always of the writer's [`SampleType`]. Where the file
    /// stores another (half floats and 64-bit integers under OME metadata:
    /// [`WriterOptions::metadata_format`]) the writer converts them.
    pub fn write_frame_bytes(&mut self, data: &[u8]) -> Result<()> {
        self.write_frames_bytes(&[data])
    }

    /// Append several frames at once, compressing all of their strips in
    /// parallel. Each frame is laid out as for
    /// [`write_frame_bytes`](Self::write_frame_bytes), and the file is
    /// byte-for-byte what writing them one at a time would produce.
    ///
    /// For compressed output this is the fast path. A frame's strips are the
    /// only units a compressor can work on independently, and a frame under a
    /// megapixel is one or two of them — so frames written singly compress on
    /// one thread, and a Deflate save of a typical 512x512 recording ran at a
    /// few tens of megabytes a second while every other core idled. Handing
    /// over a batch gives every core a strip. Uncompressed output has nothing
    /// to parallelise and is written exactly as before.
    ///
    /// Memory is the caller's to bound: the whole batch is held, and so are its
    /// converted samples, where the file stores another type, and its
    /// compressed strips until they are written.
    ///
    /// A frame refused, for its length or for a value the file's type does not
    /// hold, refuses the batch: none of it is written.
    pub fn write_frames_bytes(&mut self, frames: &[&[u8]]) -> Result<()> {
        for data in frames {
            self.check_frame_len(data)?;
        }
        if self.sample_type == self.layout.stored {
            return self.write_stored_frames(frames);
        }
        let converted = self.converted_frames(frames)?;
        let frames: Vec<&[u8]> = converted.iter().map(Vec::as_slice).collect();
        self.write_stored_frames(&frames)
    }

    /// Append frames that are already in the type the file stores.
    fn write_stored_frames(&mut self, frames: &[&[u8]]) -> Result<()> {
        if self.shape.compression == Compression::None {
            for data in frames {
                // Predictor first (a per-row operation, so strip boundaries —
                // always whole rows — don't affect it).
                let processed = self.predict().apply(data);
                let strip_len = self.layout.rows_per_strip as usize * self.layout.row_bytes;
                let mut strips = FrameStrips {
                    offsets: Vec::new(),
                    byte_counts: Vec::new(),
                };
                // Raw strips stream straight from the (possibly borrowed) frame
                // buffer — for the default single-strip layout this is one
                // contiguous write with no intermediate allocation.
                for plane in processed.chunks(self.layout.plane_bytes) {
                    for chunk in plane.chunks(strip_len) {
                        self.push_strip_bytes(chunk, &mut strips)?;
                    }
                }
                self.frames.push(strips);
            }
            return Ok(());
        }

        // Predictor, then split into strips and compress each strip
        // independently, as the TIFF spec requires. Strips never span a plane
        // boundary: chunky yields one plane (the whole frame), planar yields
        // `spp`, each split independently — StripsPerImage x SamplesPerPixel
        // strips, as TIFF6 requires and as the reader's `strip_dest_lens`
        // expects on the way back in.
        // A batch is the caller asking for this work to use the cores — a save
        // on a worker thread, where nothing competes for them — so it does,
        // whatever the process-wide hint says. That hint exists for playback,
        // and is off unless playback is falling behind, which says nothing
        // about a save. A single frame still follows it, as it always has.
        let parallel = if frames.len() > 1 {
            !cfg!(target_arch = "wasm32")
        } else {
            crate::decode::should_parallelize(
                self.shape.width as usize * self.shape.height as usize,
            )
        };
        let predict = self.predict();
        let processed: Vec<Cow<[u8]>> = if parallel && frames.len() > 1 {
            frames.par_iter().map(|d| predict.apply(d)).collect()
        } else {
            frames.iter().map(|d| predict.apply(d)).collect()
        };
        let strip_len = self.layout.rows_per_strip as usize * self.layout.row_bytes;
        let plane_bytes = self.layout.plane_bytes;
        fn strips_of(frame: &[u8], plane_bytes: usize, strip_len: usize) -> Vec<&[u8]> {
            frame
                .chunks(plane_bytes)
                .flat_map(|plane| plane.chunks(strip_len))
                .collect()
        }
        let per_frame = processed
            .first()
            .map(|f| strips_of(f, plane_bytes, strip_len).len())
            .unwrap_or(0);
        let chunks: Vec<&[u8]> = processed
            .iter()
            .flat_map(|f| strips_of(f, plane_bytes, strip_len))
            .collect();

        let compression = self.shape.compression;
        let level = self.compression_level;
        let row_bytes = self.layout.row_bytes;
        // Strips are independent compressed units, so they compress in
        // parallel; the ordered collect preserves row and frame order.
        let compressed: Vec<Vec<u8>> = if chunks.len() > 1 && parallel {
            chunks
                .par_iter()
                .map(|c| compress_strip(c, compression, row_bytes, level))
                .collect::<Result<_>>()?
        } else {
            chunks
                .iter()
                .map(|c| compress_strip(c, compression, row_bytes, level))
                .collect::<Result<_>>()?
        };

        for frame in compressed.chunks(per_frame.max(1)) {
            let mut strips = FrameStrips {
                offsets: Vec::new(),
                byte_counts: Vec::new(),
            };
            for strip in frame {
                self.push_strip_bytes(strip, &mut strips)?;
            }
            self.frames.push(strips);
        }
        Ok(())
    }

    /// `frames` in the type the file stores, for a writer given another. The
    /// whole batch before any of it is written, so that a value the type does
    /// not hold refuses the call and not a part of it.
    fn converted_frames(&self, frames: &[&[u8]]) -> Result<Vec<Vec<u8>>> {
        let (given, stored) = (self.sample_type, self.layout.stored);
        let first = self.frames.len();
        let convert = |(i, data): (usize, &&[u8])| converted(data, given, stored, first + i);
        if frames.len() < 2 || cfg!(target_arch = "wasm32") {
            return frames.iter().enumerate().map(convert).collect();
        }
        // Every frame's result before any is looked at: the error is then the
        // first bad frame's, and not that of whichever thread met one first.
        let each: Vec<Result<_>> = frames.par_iter().enumerate().map(convert).collect();
        each.into_iter().collect()
    }

    /// Refuse a frame that is not exactly the configured layout's size.
    fn check_frame_len(&self, data: &[u8]) -> Result<()> {
        // No overflow: the stored type is at least as wide, and a frame of it
        // was checked to fit.
        let expected = self.layout.frame_samples * self.sample_type.bytes();
        if data.len() != expected {
            bail!(
                InvalidInput,
                "frame data is {} bytes but the configured frame layout ({}x{}, {} sample(s)/px, \
                 {}-bit) needs exactly {}",
                data.len(),
                self.shape.width,
                self.shape.height,
                self.shape.spp,
                self.sample_type.bits(),
                expected
            );
        }
        Ok(())
    }

    /// The predictor this writer applies, as plain values: it runs on worker
    /// threads, which the writer itself — holding the output — cannot go to.
    fn predict(&self) -> Predict {
        Predict {
            tag: self.layout.predictor_tag,
            row_bytes: self.layout.row_bytes,
            // The differencing stride is one pixel to the left: `spp` samples
            // away when interleaved, 1 when each plane is stored whole.
            stride: if self.shape.planar { 1 } else { self.shape.spp },
            sample_bytes: self.layout.stored.bytes(),
        }
    }

    /// Append one frame of `u8` samples. Requires `SampleType::U8`.
    pub fn write_frame_u8(&mut self, samples: &[u8]) -> Result<()> {
        self.expect_type(SampleType::U8, "write_frame_u8")?;
        self.write_frame_bytes(samples)
    }

    /// Append one frame of `u16` samples. Requires `SampleType::U16`.
    pub fn write_frame_u16(&mut self, samples: &[u16]) -> Result<()> {
        self.expect_type(SampleType::U16, "write_frame_u16")?;
        self.write_samples(samples)
    }

    /// Append one frame of `f32` samples. Requires `SampleType::F32`.
    pub fn write_frame_f32(&mut self, samples: &[f32]) -> Result<()> {
        self.expect_type(SampleType::F32, "write_frame_f32")?;
        self.write_samples(samples)
    }

    /// Append one frame of `f64` samples. Requires `SampleType::F64`.
    pub fn write_frame_f64(&mut self, samples: &[f64]) -> Result<()> {
        self.expect_type(SampleType::F64, "write_frame_f64")?;
        self.write_samples(samples)
    }

    /// Write the IFD chain, patch the header's first-IFD offset, flush, and
    /// return the underlying writer (so `Cursor` users can take the buffer
    /// back). The file is not a valid TIFF until this has run.
    pub fn finish(mut self) -> Result<W> {
        if self.frames.is_empty() {
            bail!(
                InvalidInput,
                "no frames were written — a TIFF needs at least one image"
            );
        }

        // The ImageDescription for the first IFD: structured metadata rendered
        // in the chosen dialect (with the now-known plane count), or the
        // verbatim text, or nothing.
        let description: Option<String> = match (&self.metadata, &self.description) {
            (Some(meta), _) => {
                let geom = WriteGeometry {
                    width: self.shape.width,
                    height: self.shape.height,
                    samples_per_pixel: self.shape.spp,
                    ome_pixel_type: self.layout.stored.ome_pixel_type(),
                    half_floats: self.layout.stored == SampleType::F16,
                };
                Some(metadata::serialize_description(
                    self.metadata_format,
                    meta,
                    self.frames.len(),
                    &geom,
                )?)
            }
            (None, Some(text)) => Some(text.clone()),
            (None, None) => None,
        };

        // ImageJ per-channel color LUTs and overlay ROIs go in the binary
        // IJMetadata tag pair (50839/50838) on the first IFD — only for the
        // ImageJ dialect.
        let ij_metadata: Option<(Vec<u8>, Vec<u32>)> = match &self.metadata {
            Some(meta) if self.metadata_format == MetadataFormat::ImageJ => {
                metadata::imagej::serialize_ij_metadata(
                    &meta.channel_luts(),
                    &meta.overlay,
                    meta.selection_roi.as_deref(),
                )
            }
            _ => None,
        };

        // IFD tables must start on a word boundary.
        if self.pos % 2 == 1 {
            self.w.write_all(&[0])?;
            self.pos += 1;
        }

        // Decide classic vs BigTIFF: classic when everything — pixel data AND
        // the IFD region — fits below the 4 GiB offset limit. The sizing pass
        // uses classic-shaped entries; entry sizes don't depend on the offset
        // *values*, so this is exact even when those values wouldn't fit.
        let build_all = |big: bool| -> Vec<Vec<Entry>> {
            (0..self.frames.len())
                .map(|i| {
                    // First-IFD-only metadata: the description and the binary block.
                    let (desc, ij) = if i == 0 {
                        (description.as_deref(), ij_metadata.as_ref())
                    } else {
                        (None, None)
                    };
                    self.build_entries(i, desc, ij, big)
                })
                .collect()
        };
        let size_region = |entry_lists: &[Vec<Entry>], flavor: TiffFlavor| -> (Vec<u64>, u64) {
            let mut table_offsets = Vec::with_capacity(entry_lists.len());
            let mut cursor = self.pos;
            for entries in entry_lists {
                let (end, table) = layout_ifd(entries, cursor, 0, flavor, None);
                table_offsets.push(table);
                cursor = end;
            }
            (table_offsets, cursor)
        };

        let classic_lists = build_all(false);
        let (_, classic_end) = size_region(&classic_lists, TiffFlavor::Classic);
        let big = self.force_bigtiff || classic_end > MAX_CLASSIC_TIFF;

        let (flavor, entry_lists) = if big {
            (TiffFlavor::Big, build_all(true))
        } else {
            (TiffFlavor::Classic, classic_lists)
        };
        let (table_offsets, end) = size_region(&entry_lists, flavor);

        let mut region = Vec::with_capacity((end - self.pos) as usize);
        let mut start = self.pos;
        for (i, entries) in entry_lists.iter().enumerate() {
            let next = if i + 1 < table_offsets.len() {
                table_offsets[i + 1]
            } else {
                0
            };
            let (new_start, _) = layout_ifd(entries, start, next, flavor, Some(&mut region));
            start = new_start;
        }
        self.w.write_all(&region)?;

        // The one seek: write the real header over the 16 reserved bytes.
        // Both layouts leave pixel data untouched (it starts at offset 16);
        // classic files just carry 8 legal pad bytes after their header.
        self.w.flush()?;
        self.w.seek(SeekFrom::Start(0))?;
        let mut header = Vec::with_capacity(16);
        header.extend_from_slice(b"II");
        match flavor {
            TiffFlavor::Classic => {
                header.extend_from_slice(&42u16.to_le_bytes());
                header.extend_from_slice(&(table_offsets[0] as u32).to_le_bytes());
            }
            TiffFlavor::Big => {
                header.extend_from_slice(&43u16.to_le_bytes());
                header.extend_from_slice(&8u16.to_le_bytes()); // offset byte size
                header.extend_from_slice(&0u16.to_le_bytes()); // reserved
                header.extend_from_slice(&table_offsets[0].to_le_bytes());
            }
        }
        self.w.write_all(&header)?;
        self.w.flush()?;
        Ok(self.w)
    }

    // ---- internals ----

    fn expect_type(&self, wanted: SampleType, method: &str) -> Result<()> {
        if self.sample_type != wanted {
            bail!(
                InvalidInput,
                "{method} requires SampleType::{wanted:?} but the writer was configured with \
                 SampleType::{:?} (use write_frame_bytes for other layouts)",
                self.sample_type
            );
        }
        Ok(())
    }

    /// Typed samples → little-endian bytes. On little-endian hosts (i.e.
    /// everywhere this realistically runs) this is a free `bytemuck` cast; a
    /// big-endian host pays one conversion pass.
    fn write_samples<T: bytemuck::Pod>(&mut self, samples: &[T]) -> Result<()> {
        if cfg!(target_endian = "little") {
            self.write_frame_bytes(bytemuck::cast_slice(samples))
        } else {
            let _size = std::mem::size_of::<T>();
            let mut le = Vec::with_capacity(std::mem::size_of_val(samples));
            for s in samples {
                let bytes = bytemuck::bytes_of(s);
                le.extend(bytes.iter().rev()); // native BE -> LE
            }
            self.write_frame_bytes(&le)
        }
    }

    /// Record and write one strip. No size limit here: offsets are tracked as
    /// u64, and finish() picks BigTIFF automatically when they outgrow u32.
    fn push_strip_bytes(&mut self, bytes: &[u8], strips: &mut FrameStrips) -> Result<()> {
        strips.offsets.push(self.pos);
        strips.byte_counts.push(bytes.len() as u64);
        self.w.write_all(bytes)?;
        self.pos += bytes.len() as u64;
        Ok(())
    }

    /// The IFD entries for frame `i`, in ascending tag order (required by the
    /// TIFF spec). `description` and `ij_metadata` (the binary LUT/overlay block) are
    /// only passed for the first frame. `big` selects LONG8 (BigTIFF) vs LONG
    /// storage for the strip locations.
    fn build_entries(
        &self,
        i: usize,
        description: Option<&str>,
        ij_metadata: Option<&(Vec<u8>, Vec<u32>)>,
        big: bool,
    ) -> Vec<Entry> {
        let strips = &self.frames[i];
        let spp = self.shape.spp as u16;
        let bits = self.layout.stored.bits();
        let compression_code: u16 = match self.shape.compression {
            Compression::None => 1,
            Compression::Lzw => 5,
            Compression::Deflate => 8,
            Compression::PackBits => 32773,
            Compression::Zstd => 50000, // libtiff/GDAL registered extension
            Compression::Other(code) => code, // rejected at construction
        };
        // Separated when asked for; otherwise 3+ samples is RGB (photometric 2)
        // in either interleaving, and everything else is BlackIsZero grayscale
        // — mirroring what the reader's `is_rgb` keys on.
        let photometric: u16 = if self.cmyk {
            5
        } else if spp >= 3 {
            2
        } else {
            1
        };

        let mut entries = Vec::with_capacity(12);
        entries.push(Entry::long(TAG_IMAGE_WIDTH, self.shape.width));
        entries.push(Entry::long(TAG_IMAGE_LENGTH, self.shape.height));
        entries.push(Entry::shorts(
            TAG_BITS_PER_SAMPLE,
            &vec![bits; spp as usize],
        ));
        entries.push(Entry::short(TAG_COMPRESSION, compression_code));
        entries.push(Entry::short(TAG_PHOTOMETRIC, photometric));
        if let Some(text) = description {
            entries.push(Entry::ascii(TAG_IMAGE_DESCRIPTION, text));
        }
        // Strip locations: LONG8 in BigTIFF (offsets can exceed u32), LONG in
        // classic (the flavor decision guarantees they fit — truncation below
        // can only happen in the discarded classic sizing pass of a file that
        // will be BigTIFF).
        if big {
            entries.push(Entry::long8s(TAG_STRIP_OFFSETS, &strips.offsets));
        } else {
            let offs: Vec<u32> = strips.offsets.iter().map(|&v| v as u32).collect();
            entries.push(Entry::longs(TAG_STRIP_OFFSETS, &offs));
        }
        entries.push(Entry::short(TAG_SAMPLES_PER_PIXEL, spp));
        entries.push(Entry::long(TAG_ROWS_PER_STRIP, self.layout.rows_per_strip));
        // Physical pixel size → XResolution/YResolution (pixels per unit =
        // 1 / size). ResolutionUnit is left "none" (1); the unit name travels
        // in the metadata text (ImageJ) / OME-XML (`PhysicalSize`).
        if let Some((pw, ph)) = self.pixel_size {
            entries.push(Entry::rational(TAG_X_RESOLUTION, resolution_rational(pw)));
            entries.push(Entry::rational(TAG_Y_RESOLUTION, resolution_rational(ph)));
            entries.push(Entry::short(TAG_RESOLUTION_UNIT, 1));
        }
        if big {
            entries.push(Entry::long8s(TAG_STRIP_BYTE_COUNTS, &strips.byte_counts));
        } else {
            let counts: Vec<u32> = strips.byte_counts.iter().map(|&v| v as u32).collect();
            entries.push(Entry::longs(TAG_STRIP_BYTE_COUNTS, &counts));
        }
        // PlanarConfiguration is only written when it isn't the default: TIFF6
        // defines an absent tag as 1 (chunky), and calls it irrelevant for
        // single-sample data (which `Shape::planar` has already normalized away).
        if self.shape.planar {
            entries.push(Entry::short(TAG_PLANAR_CONFIG, 2));
        }
        if self.layout.predictor_tag != 1 {
            entries.push(Entry::short(TAG_PREDICTOR, self.layout.predictor_tag));
        }
        // InkSet (tag 332) names which inks a Separated image holds. Written
        // explicitly even though 1 is the spec default, so the file says what
        // it means rather than relying on a reader applying the default.
        if photometric == 5 {
            entries.push(Entry::short(TAG_INK_SET, 1));
        }
        // Samples beyond what the photometric interpretation accounts for
        // (4 for CMYK, 3 for RGB, 1 for grayscale) must be declared in
        // ExtraSamples per TIFF6; value 0 = unspecified data (not
        // premultiplied alpha).
        let base_samples: usize = match photometric {
            5 => 4,
            2 => 3,
            _ => 1,
        };
        if spp as usize > base_samples {
            entries.push(Entry::shorts(
                TAG_EXTRA_SAMPLES,
                &vec![0u16; spp as usize - base_samples],
            ));
        }
        entries.push(Entry::shorts(
            TAG_SAMPLE_FORMAT,
            &vec![self.layout.stored.format_code(); spp as usize],
        ));
        // ImageJ's binary block — LUTs, overlay — (first IFD only): the
        // byte-count array (50838) and the blob (50839).
        if let Some((blob, byte_counts)) = ij_metadata {
            entries.push(Entry::longs(TAG_IJ_METADATA_BYTE_COUNTS, byte_counts));
            entries.push(Entry::bytes(TAG_IJ_METADATA, blob));
        }
        // TIFF requires IFD entries in ascending tag order. The pushes above are
        // already mostly in order, but the optional tags (resolution, planar,
        // predictor, extrasamples) interleave by tag number — sort so the push
        // order never has to be kept perfectly by hand.
        entries.sort_by_key(|e| e.tag);
        entries
    }
}

/// One IFD entry, value bytes already little-endian.
struct Entry {
    tag: u16,
    ftype: u16,
    count: u32,
    data: Vec<u8>,
}

impl Entry {
    fn short(tag: u16, v: u16) -> Self {
        Entry {
            tag,
            ftype: 3,
            count: 1,
            data: v.to_le_bytes().to_vec(),
        }
    }
    fn shorts(tag: u16, vals: &[u16]) -> Self {
        let mut data = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Entry {
            tag,
            ftype: 3,
            count: vals.len() as u32,
            data,
        }
    }
    fn long(tag: u16, v: u32) -> Self {
        Entry {
            tag,
            ftype: 4,
            count: 1,
            data: v.to_le_bytes().to_vec(),
        }
    }
    fn longs(tag: u16, vals: &[u32]) -> Self {
        let mut data = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Entry {
            tag,
            ftype: 4,
            count: vals.len() as u32,
            data,
        }
    }
    /// LONG8 (type 16) — BigTIFF's 64-bit unsigned, for strip locations.
    fn long8s(tag: u16, vals: &[u64]) -> Self {
        let mut data = Vec::with_capacity(vals.len() * 8);
        for v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Entry {
            tag,
            ftype: 16,
            count: vals.len() as u32,
            data,
        }
    }
    /// RATIONAL (type 5) — two u32 (numerator, denominator), for the resolution
    /// tags. Eight bytes, so it always lives in the out-of-line value region.
    fn rational(tag: u16, (num, den): (u32, u32)) -> Self {
        let mut data = Vec::with_capacity(8);
        data.extend_from_slice(&num.to_le_bytes());
        data.extend_from_slice(&den.to_le_bytes());
        Entry {
            tag,
            ftype: 5,
            count: 1,
            data,
        }
    }
    /// BYTE (type 1) — a raw byte blob, for the binary IJMetadata tag (50839).
    fn bytes(tag: u16, blob: &[u8]) -> Self {
        Entry {
            tag,
            ftype: 1,
            count: blob.len() as u32,
            data: blob.to_vec(),
        }
    }
    fn ascii(tag: u16, text: &str) -> Self {
        // ASCII fields are NUL-terminated; the count includes the terminator.
        let mut data = text.as_bytes().to_vec();
        data.push(0);
        let count = data.len() as u32;
        Entry {
            tag,
            ftype: 2,
            count,
            data,
        }
    }
}

/// Lay out (and optionally serialize) one IFD at absolute offset `start`:
/// external value blobs first (even-aligned, for entries whose data exceeds
/// the flavor's inline field — 4 bytes classic, 8 BigTIFF), then the entry
/// table (12-byte entries / u16 count / u32 next for classic; 20-byte entries
/// / u64 count / u64 next for BigTIFF). Returns `(end_offset, table_offset)`
/// — the table offset is what next-IFD pointers and the header must point at.
/// Sizing and serialization share this one function so they can't drift apart.
fn layout_ifd(
    entries: &[Entry],
    start: u64,
    next_ifd: u64,
    flavor: TiffFlavor,
    mut out: Option<&mut Vec<u8>>,
) -> (u64, u64) {
    let (inline_cap, count_len, entry_len, next_len) = match flavor {
        TiffFlavor::Classic => (4usize, 2u64, 12u64, 4u64),
        TiffFlavor::Big => (8, 8, 20, 8),
    };
    let mut ext_len = 0u64;
    let mut value_fields: Vec<[u8; 8]> = Vec::with_capacity(entries.len());
    for e in entries {
        if e.data.len() <= inline_cap {
            let mut field = [0u8; 8];
            field[..e.data.len()].copy_from_slice(&e.data);
            value_fields.push(field);
        } else {
            if ext_len % 2 == 1 {
                ext_len += 1;
                if let Some(out) = out.as_deref_mut() {
                    out.push(0);
                }
            }
            let mut field = [0u8; 8];
            field.copy_from_slice(&(start + ext_len).to_le_bytes());
            value_fields.push(field);
            ext_len += e.data.len() as u64;
            if let Some(out) = out.as_deref_mut() {
                out.extend_from_slice(&e.data);
            }
        }
    }
    if ext_len % 2 == 1 {
        ext_len += 1;
        if let Some(out) = out.as_deref_mut() {
            out.push(0);
        }
    }
    let table_offset = start + ext_len;
    let end = table_offset + count_len + entries.len() as u64 * entry_len + next_len;
    if let Some(out) = out {
        match flavor {
            TiffFlavor::Classic => out.extend_from_slice(&(entries.len() as u16).to_le_bytes()),
            TiffFlavor::Big => out.extend_from_slice(&(entries.len() as u64).to_le_bytes()),
        }
        for (e, field) in entries.iter().zip(&value_fields) {
            out.extend_from_slice(&e.tag.to_le_bytes());
            out.extend_from_slice(&e.ftype.to_le_bytes());
            match flavor {
                TiffFlavor::Classic => {
                    out.extend_from_slice(&e.count.to_le_bytes());
                    out.extend_from_slice(&field[..4]);
                }
                TiffFlavor::Big => {
                    out.extend_from_slice(&(e.count as u64).to_le_bytes());
                    out.extend_from_slice(field);
                }
            }
        }
        match flavor {
            TiffFlavor::Classic => out.extend_from_slice(&(next_ifd as u32).to_le_bytes()),
            TiffFlavor::Big => out.extend_from_slice(&next_ifd.to_le_bytes()),
        }
    }
    (end, table_offset)
}

/// Encode a physical pixel size as a TIFF RATIONAL resolution (pixels per
/// unit). The reader inverts this (`pixel = 1 / resolution`), so we put the
/// size in the denominator against a fixed `1e6` numerator — recovering the
/// size to ~6 decimals. Clamped so the denominator stays a valid positive u32.
fn resolution_rational(pixel_size: f64) -> (u32, u32) {
    const SCALE: f64 = 1_000_000.0;
    let den = (pixel_size * SCALE).round().clamp(1.0, u32::MAX as f64) as u32;
    (SCALE as u32, den)
}

/// Apply TIFF Predictor 2 (horizontal differencing) in place — the exact
/// inverse of the decoder's predictor undo (`decode/codecs.rs`), in
/// little-endian (the only order this writer emits). Per row, per sample
/// plane; iterates right-to-left so each difference reads the original (not
/// already-differenced) left neighbor.
fn apply_predictor(data: &mut [u8], row_bytes: usize, stride: usize, sample_bytes: usize) {
    let row_samples = row_bytes / sample_bytes;
    match sample_bytes {
        1 => {
            for row in data.chunks_exact_mut(row_bytes) {
                for i in (stride..row_samples).rev() {
                    row[i] = row[i].wrapping_sub(row[i - stride]);
                }
            }
        }
        2 => {
            for row in data.chunks_exact_mut(row_bytes) {
                for i in (stride..row_samples).rev() {
                    let cur = u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]);
                    let prev =
                        u16::from_le_bytes([row[(i - stride) * 2], row[(i - stride) * 2 + 1]]);
                    let diff = cur.wrapping_sub(prev).to_le_bytes();
                    row[i * 2] = diff[0];
                    row[i * 2 + 1] = diff[1];
                }
            }
        }
        4 => {
            // 32-bit integers (U32/I32) — floats route to predictor 3 instead.
            for row in data.chunks_exact_mut(row_bytes) {
                for i in (stride..row_samples).rev() {
                    let cur = u32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap());
                    let prev = u32::from_le_bytes(
                        row[(i - stride) * 4..(i - stride) * 4 + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let diff = cur.wrapping_sub(prev).to_le_bytes();
                    row[i * 4..i * 4 + 4].copy_from_slice(&diff);
                }
            }
        }
        8 => {
            // 64-bit integers (U64/I64) — floats route to predictor 3 instead.
            for row in data.chunks_exact_mut(row_bytes) {
                for i in (stride..row_samples).rev() {
                    let cur = u64::from_le_bytes(row[i * 8..i * 8 + 8].try_into().unwrap());
                    let prev = u64::from_le_bytes(
                        row[(i - stride) * 8..(i - stride) * 8 + 8]
                            .try_into()
                            .unwrap(),
                    );
                    let diff = cur.wrapping_sub(prev).to_le_bytes();
                    row[i * 8..i * 8 + 8].copy_from_slice(&diff);
                }
            }
        }
        _ => unreachable!("sample widths are 1/2/4/8 bytes"),
    }
}

/// Apply TIFF Predictor 3 (TechNote 3 floating-point differencing) in place —
/// the exact inverse of the decoder's `undo_float_predictor`
/// (`decode/codecs.rs`). Per row: split each float into the row's
/// `sample_bytes` byte-significance planes (MSB plane
/// first, as the spec requires regardless of file byte order), then difference
/// the plane bytes horizontally with stride = samples per pixel, mirroring
/// libtiff's `fpDiff`. Handles f16 (`sample_bytes == 2`), f32 (`== 4`) and
/// f64 (`== 8`).
fn apply_float_predictor(data: &mut [u8], row_bytes: usize, stride: usize, sample_bytes: usize) {
    let wc = row_bytes / sample_bytes; // float values per row
    let mut scratch = vec![0u8; row_bytes];
    for row in data.chunks_exact_mut(row_bytes) {
        for v in 0..wc {
            // Values arrive little-endian (this writer's only order); plane p
            // (0 = MSB) takes the LE byte at significance `sample_bytes-1-p`.
            for p in 0..sample_bytes {
                scratch[p * wc + v] = row[v * sample_bytes + (sample_bytes - 1 - p)];
            }
        }
        for i in (stride..row_bytes).rev() {
            scratch[i] = scratch[i].wrapping_sub(scratch[i - stride]);
        }
        row.copy_from_slice(&scratch);
    }
}

/// Default effort levels used when the caller doesn't set `compression_level`:
/// a balanced Deflate 6 and a fast Zstd 3 (both the usual library defaults),
/// chosen here explicitly so the write path's behavior is fixed and documented
/// rather than inherited from whatever the codec crate happens to default to.
pub const DEFAULT_DEFLATE_LEVEL: i32 = 6;
pub const DEFAULT_ZSTD_LEVEL: i32 = 3;

/// Compress one strip. Mirrors the decoder's `decompress_into`
/// (`decode/codecs.rs`) codec-for-codec so everything written here reads back
/// with the sibling decoder (and libtiff,
/// ImageJ, etc.). `level` is the optional effort knob for the codecs that have
/// one (Deflate 0..=9 clamped, Zstd 1..=22); `None` = the lib default
/// (`DEFAULT_DEFLATE_LEVEL` / `DEFAULT_ZSTD_LEVEL`).
fn compress_strip(
    strip: &[u8],
    compression: Compression,
    row_bytes: usize,
    level: Option<i32>,
) -> Result<Vec<u8>> {
    match compression {
        Compression::None => Ok(strip.to_vec()),
        Compression::Lzw => {
            // TIFF-flavored LZW: MSb-first with the early size switch —
            // the mirror of the decoder's `with_tiff_size_switch`.
            let mut out = Vec::with_capacity(strip.len() / 2);
            let mut encoder =
                weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8);
            encoder
                .into_stream(&mut out)
                .encode_all(strip)
                .status
                .map_err(|e| err!(Internal, "LZW encode failed: {e:?}"))?;
            Ok(out)
        }
        Compression::Deflate => {
            let l = level.unwrap_or(DEFAULT_DEFLATE_LEVEL).clamp(0, 9);
            let flate_level = flate2::Compression::new(l as u32);
            let mut encoder =
                flate2::write::ZlibEncoder::new(Vec::with_capacity(strip.len() / 2), flate_level);
            encoder
                .write_all(strip)
                .map_err(|e| err!(Internal, "Deflate encode failed: {e}"))?;
            encoder
                .finish()
                .map_err(|e| err!(Internal, "Deflate encode failed: {e}"))
        }
        Compression::PackBits => Ok(packbits_encode(strip, row_bytes)),
        Compression::Zstd => {
            #[cfg(not(feature = "codec-zstd"))]
            bail!(
                Unavailable,
                "ZSTD output needs the `codec-zstd` feature (a C dependency, so it is \
                 unavailable on wasm)"
            );
            #[cfg(feature = "codec-zstd")]
            zstd::stream::encode_all(strip, level.unwrap_or(DEFAULT_ZSTD_LEVEL))
                .map_err(|e| err!(Internal, "ZSTD encode failed: {e}"))
        }
        Compression::Other(code) => {
            bail!(Unsupported, "unsupported TIFF compression scheme: {code}")
        }
    }
}

/// PackBits-compress a strip. Per the TIFF spec, each row is packed
/// independently (runs never cross row boundaries), which is also what libtiff
/// emits.
fn packbits_encode(strip: &[u8], row_bytes: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(strip.len() / 2 + 8);
    for row in strip.chunks(row_bytes) {
        packbits_encode_row(row, &mut out);
    }
    out
}

fn packbits_encode_row(row: &[u8], out: &mut Vec<u8>) {
    let mut i = 0;
    while i < row.len() {
        // Length of the run of identical bytes starting at i (capped at 128,
        // the most one PackBits record can express).
        let mut run = 1;
        while run < 128 && i + run < row.len() && row[i + run] == row[i] {
            run += 1;
        }
        if run >= 2 {
            // Replicate record: count byte -(run-1), then the byte.
            out.push((1i32 - run as i32) as i8 as u8);
            out.push(row[i]);
            i += run;
        } else {
            // Literal record: gather bytes until a run of 3+ starts (2 is
            // break-even, not worth interrupting a literal for) or 128 bytes.
            let start = i;
            i += 1;
            while i < row.len() && i - start < 128 {
                if i + 2 < row.len() && row[i] == row[i + 1] && row[i] == row[i + 2] {
                    break;
                }
                i += 1;
            }
            out.push((i - start - 1) as u8);
            out.extend_from_slice(&row[start..i]);
        }
    }
}

#[cfg(test)]
#[path = "encode_tests.rs"]
mod tests;
