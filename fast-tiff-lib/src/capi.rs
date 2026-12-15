// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A C interface, for programs in C, C++, or anything else that can call C.
//!
//! Behind the `capi` feature, and built as a library of its own by
//! `cargo rustc`, which picks the crate type at build time:
//!
//! ```text
//! cargo rustc -p fast-tiff-lib --release --features capi --crate-type cdylib,staticlib
//! ```
//!
//! The declarations are in `include/fast_tiff_lib.h`. That header and this
//! module describe the same structures and the same functions, and only the
//! tests hold them together: a field added here goes there too, in the same
//! place.
//!
//! The shape follows the Rust API. Reading: open a stack with [`ftl_open`]
//! (memory-mapped) or [`ftl_open_bytes`] (copied from memory), look at it with
//! [`ftl_frame_info`] and [`ftl_metadata`], and decode a frame into the
//! caller's buffer with [`ftl_read_u8`], [`ftl_read_u16`] or [`ftl_read_f32`],
//! sized by [`ftl_sample_count`]. For measuring, the exact reads:
//! [`ftl_read_stored`] gives the samples themselves, as the type
//! [`ftl_sample_type`] names ([`Native`]), and [`ftl_read_f64`] the file's
//! values as doubles ([`FileF64`]). Writing: fill an [`FtlWriterOptions`] from
//! [`ftl_writer_options_default`], [`ftl_writer_create`], append frames, and
//! [`ftl_writer_finish`]. With the habits a C caller expects: every call that
//! can fail returns a status, `FTL_OK` or why not; [`ftl_last_error`] says why
//! in words; handles are opaque and freed by the library. Nothing unwinds into
//! C: a panic comes back as [`FTL_FAILED`], as long as the library was built
//! with `panic = "unwind"` (the default, and this workspace's release
//! profile).
//!
//! A frame is decoded straight into the caller's buffer, cut into one
//! destination per plane for [`Frame::read_into`](crate::Frame::read_into),
//! on several cores for a big frame: strips decompress into it when their
//! samples are already the values asked for, and otherwise into a
//! strip-sized piece that is converted into it (8-bit widened to `u16`, CMYK
//! made RGB, interleaved samples gathered into planes). An uncompressed frame
//! is copied, or converted, out of the mapping once, since a zero-copy borrow
//! of the mapping cannot cross into C. What a decode needs on the way (those
//! pieces, and for a few reads a whole frame assembled first) is a
//! [`DecodeScratch`] the stack keeps from call to call, one for each call in
//! flight on it, so reading frame after frame allocates nothing frame-sized
//! once warm. The price of writing into the caller's buffer directly is that
//! a decode failing part of the way through leaves it part written: after any
//! status but `FTL_OK` its contents are unspecified. A call refused before
//! decoding (a buffer too small, a frame the reader does not take) writes
//! nothing.
//!
//! The buffer has to be aligned for its values and hold initialized memory
//! (from `calloc`, or written once before, as a buffer reused from read to
//! read is): the decode takes it as a Rust slice of values, which Rust's rules
//! allow only over initialized ones. What was there before is never read. The
//! plugin ABI asks the same of a plugin's buffer.

use fast_tiff_c_api_support::{status, Errors};
use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs::File;
use std::io::BufWriter;
use std::sync::{Mutex, PoisonError};

use crate::error::{bail, Context, OptionContext};
use crate::units::{
    CmykRgb16, CmykRgb8, Display, File as FileUnits, FileF64, Native, Stored, Units,
};
use crate::{
    resolve_dimensions, ByteOrder, Compression, DecodeScratch, DisplayMode, Error, ErrorKind,
    FrameInfo, MetadataFormat, OmeHalfFloats, ResolvedDimensions, Result, SampleFormat, SampleType,
    StackMeta, StackMetaWrite, TiffFlavor, TiffStack, TiffWriter, WriterOptions,
};

// Statuses 0 to 4 mean the same in all four of this repository's C APIs
// (`FTL_`, `OIR_`, `S2P_`, `TR_`), so a host that opens a file with one and
// registers it with another handles the common cases once. Each library's own
// statuses follow from 5. A failure in the Rust API becomes the status of its
// [`ErrorKind`] (see `status_of`), the same for every function.

/// The call did what it was asked.
pub const FTL_OK: c_int = status::OK;
/// Reserved: never returned by this library, which has no call to stop. The
/// number is kept so that statuses 0 to 4 match the other C APIs.
pub const FTL_CANCELLED: c_int = status::CANCELLED;
/// A pointer, size, index, buffer or option the call cannot take — a frame
/// among them, when the reader called does not read its depth or layout (a
/// 16-bit frame through [`ftl_read_u8`], an RGB one through
/// [`ftl_read_rgb_u8`], an `int32_t` one through [`ftl_read_stored`] asked
/// for anything but `FTL_TYPE_I32`) — or a writer used out of turn
/// ([`ErrorKind::InvalidInput`]).
pub const FTL_INVALID_ARGUMENT: c_int = status::INVALID_ARGUMENT;
/// Not in this build or on this target: `ftl_open` without the `mmap`
/// feature, a file written on a target with no filesystem, ZSTD without
/// `codec-zstd` ([`ErrorKind::Unavailable`]).
pub const FTL_UNAVAILABLE: c_int = status::UNAVAILABLE;
/// Something inside the library went wrong: a panic, a codec failing where
/// no input should make it, or a decoder that produced a size it should not
/// have ([`ErrorKind::Internal`]).
pub const FTL_FAILED: c_int = status::FAILED;
/// A file could not be opened, created, mapped, read or written
/// ([`ErrorKind::Io`]).
pub const FTL_IO: c_int = 5;
/// The bytes are not a TIFF at all (no `II`/`MM` byte-order mark, or a magic
/// number other than 42 and 43; [`ErrorKind::NotTiff`]).
pub const FTL_NOT_TIFF: c_int = 6;
/// A TIFF this library cannot read: damaged or truncated
/// ([`ErrorKind::Malformed`]), or using a codec, bit depth, sample format or
/// predictor it has no code for ([`ErrorKind::Unsupported`]).
pub const FTL_FORMAT: c_int = 7;
/// Larger than this library or this target can hold: a frame whose size
/// overflows the address space, an allocation the system refused, more
/// frames than the index takes ([`ErrorKind::TooLarge`]). Reading or writing
/// it on a 64-bit target, or with more memory, may work.
pub const FTL_TOO_LARGE: c_int = 8;

/// TIFF `SampleFormat` 1, [`SampleFormat::UnsignedInt`].
pub const FTL_SAMPLE_UNSIGNED: u16 = 1;
/// TIFF `SampleFormat` 2, [`SampleFormat::SignedInt`].
pub const FTL_SAMPLE_SIGNED: u16 = 2;
/// TIFF `SampleFormat` 3, [`SampleFormat::Float`].
pub const FTL_SAMPLE_FLOAT: u16 = 3;

/// TIFF `Compression` 1, [`Compression::None`].
pub const FTL_COMPRESSION_NONE: u16 = 1;
/// TIFF `Compression` 5, [`Compression::Lzw`].
pub const FTL_COMPRESSION_LZW: u16 = 5;
/// TIFF `Compression` 8, [`Compression::Deflate`] (32946, the old code for
/// the same thing, reads back as 8).
pub const FTL_COMPRESSION_DEFLATE: u16 = 8;
/// TIFF `Compression` 32773, [`Compression::PackBits`].
pub const FTL_COMPRESSION_PACKBITS: u16 = 32773;
/// TIFF `Compression` 50000, [`Compression::Zstd`] (34926, the withdrawn
/// experimental code, reads back as 50000).
pub const FTL_COMPRESSION_ZSTD: u16 = 50000;

/// [`SampleType::U8`].
pub const FTL_TYPE_U8: c_int = 0;
/// [`SampleType::I8`].
pub const FTL_TYPE_I8: c_int = 1;
/// [`SampleType::U16`].
pub const FTL_TYPE_U16: c_int = 2;
/// [`SampleType::I16`].
pub const FTL_TYPE_I16: c_int = 3;
/// [`SampleType::U32`].
pub const FTL_TYPE_U32: c_int = 4;
/// [`SampleType::I32`].
pub const FTL_TYPE_I32: c_int = 5;
/// [`SampleType::F32`].
pub const FTL_TYPE_F32: c_int = 6;
/// [`SampleType::U64`].
pub const FTL_TYPE_U64: c_int = 7;
/// [`SampleType::I64`].
pub const FTL_TYPE_I64: c_int = 8;
/// [`SampleType::F64`].
pub const FTL_TYPE_F64: c_int = 9;
/// [`SampleType::F16`], an IEEE half float: written from its bits
/// ([`ftl_writer_write_bytes`]), read as its bits ([`ftl_read_stored`], into
/// `uint16_t`, and [`ftl_read_u16`], which gives them unmapped too) or as its
/// value ([`ftl_read_f32`], [`ftl_read_f64`]).
pub const FTL_TYPE_F16: c_int = 10;

/// [`MetadataFormat::None`]: no recognised metadata (read), none written
/// (write).
pub const FTL_METADATA_NONE: c_int = 0;
/// [`MetadataFormat::ImageJ`].
pub const FTL_METADATA_IMAGEJ: c_int = 1;
/// [`MetadataFormat::Ome`].
pub const FTL_METADATA_OME: c_int = 2;

/// [`OmeHalfFloats::WidenToF32`]: `FTL_TYPE_F16` frames with OME metadata are
/// stored as 32-bit floats, for any OME-TIFF reader. The default.
pub const FTL_OME_HALF_WIDEN_TO_F32: c_int = 0;
/// [`OmeHalfFloats::KeepF16Marked`]: they are stored as half floats and marked
/// as such in the OME-XML, for this library to read back.
pub const FTL_OME_HALF_KEEP_F16_MARKED: c_int = 1;

/// [`DisplayMode::Grayscale`].
pub const FTL_MODE_GRAYSCALE: c_int = 0;
/// [`DisplayMode::Composite`].
pub const FTL_MODE_COMPOSITE: c_int = 1;
/// [`DisplayMode::Color`].
pub const FTL_MODE_COLOR: c_int = 2;

/// [`FtlWriterOptions::compression_level`] for the library's default level
/// ([`DEFAULT_DEFLATE_LEVEL`](crate::DEFAULT_DEFLATE_LEVEL),
/// [`DEFAULT_ZSTD_LEVEL`](crate::DEFAULT_ZSTD_LEVEL)).
pub const FTL_LEVEL_DEFAULT: i32 = i32::MIN;

/// One plane's layout: [`FrameInfo`], in C's terms, with its `is_*` helpers
/// answered. Codes are TIFF's own: `compression` is an `FTL_COMPRESSION_*`
/// or any other TIFF code the file used, `sample_format` an `FTL_SAMPLE_*`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FtlFrameInfo {
    /// [`FrameInfo::width`].
    pub width: u32,
    /// [`FrameInfo::height`].
    pub height: u32,
    /// [`FrameInfo::bits_per_sample`].
    pub bits_per_sample: u16,
    /// [`FrameInfo::samples_per_pixel`].
    pub samples_per_pixel: u16,
    /// [`FrameInfo::sample_format`], an `FTL_SAMPLE_*`.
    pub sample_format: u16,
    /// [`FrameInfo::compression`], as its TIFF code.
    pub compression: u16,
    /// [`FrameInfo::predictor`]: 1 none, 2 horizontal, 3 floating point.
    pub predictor: u16,
    /// [`FrameInfo::photometric`]: 1 grayscale, 2 RGB, 3 palette, 5 separated.
    pub photometric: u16,
    /// [`FrameInfo::planar_config`]: 1 chunky, 2 planar.
    pub planar_config: u16,
    /// [`FrameInfo::ink_set`].
    pub ink_set: u16,
    /// [`FrameInfo::rows_per_strip`].
    pub rows_per_strip: u32,
    /// The tile width for a tiled frame, 0 for a stripped one.
    pub tile_width: u32,
    /// The tile height for a tiled frame, 0 for a stripped one.
    pub tile_height: u32,
    /// [`FrameInfo::is_tiled`].
    pub tiled: bool,
    /// [`FrameInfo::is_rgb`].
    pub rgb: bool,
    /// [`FrameInfo::is_planar`].
    pub planar: bool,
    /// [`FrameInfo::is_palette`].
    pub palette: bool,
    /// [`FrameInfo::is_cmyk`]: what [`ftl_read_rgb_u8`] and
    /// [`ftl_read_rgb_u16`] take.
    pub cmyk: bool,
}

fn compression_code(c: Compression) -> u16 {
    match c {
        Compression::None => FTL_COMPRESSION_NONE,
        Compression::Lzw => FTL_COMPRESSION_LZW,
        Compression::PackBits => FTL_COMPRESSION_PACKBITS,
        Compression::Deflate => FTL_COMPRESSION_DEFLATE,
        Compression::Zstd => FTL_COMPRESSION_ZSTD,
        Compression::Other(code) => code,
    }
}

impl From<&FrameInfo> for FtlFrameInfo {
    fn from(f: &FrameInfo) -> Self {
        let (tile_width, tile_height) = f.tile_size.unwrap_or((0, 0));
        FtlFrameInfo {
            width: f.width,
            height: f.height,
            bits_per_sample: f.bits_per_sample,
            samples_per_pixel: f.samples_per_pixel,
            sample_format: match f.sample_format {
                SampleFormat::UnsignedInt => FTL_SAMPLE_UNSIGNED,
                SampleFormat::SignedInt => FTL_SAMPLE_SIGNED,
                SampleFormat::Float => FTL_SAMPLE_FLOAT,
            },
            compression: compression_code(f.compression),
            predictor: f.predictor,
            photometric: f.photometric,
            planar_config: f.planar_config,
            ink_set: f.ink_set,
            rows_per_strip: f.rows_per_strip,
            tile_width,
            tile_height,
            tiled: f.is_tiled(),
            rgb: f.is_rgb(),
            planar: f.is_planar(),
            palette: f.is_palette(),
            cmyk: f.is_cmyk(),
        }
    }
}

/// What the file's metadata says: [`StackMeta`], in C's terms, without the
/// display side (LUTs and contrast windows). A value the file does not give
/// is NaN (test with `isnan`), and `loop_playback` is -1.
///
/// `channels`, `slices` and `frames` are the file's own labels — the plane
/// order is `xyczt`, channel fastest — or 1, 1 and the IFD count when there
/// is no recognised metadata. [`ftl_resolve_dimensions`] re-reads them the
/// way the viewer does.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FtlMetadata {
    /// [`StackMeta::channels`].
    pub channels: usize,
    /// [`StackMeta::slices`].
    pub slices: usize,
    /// [`StackMeta::frames`].
    pub frames: usize,
    /// [`StackMeta::source_format`], an `FTL_METADATA_*`.
    pub format: c_int,
    /// [`StackMeta::mode`], an `FTL_MODE_*`.
    pub mode: c_int,
    /// [`StackMeta::pixel_width`], in the unit [`ftl_metadata_unit`] gives.
    pub pixel_width: f64,
    /// [`StackMeta::pixel_height`], in the same unit.
    pub pixel_height: f64,
    /// [`StackMeta::spacing`], the Z step, in the same unit.
    pub spacing: f64,
    /// [`StackMeta::calibration`]: a raw sample `r` stands for
    /// `calibration[0] + calibration[1] * r`.
    pub calibration: [f64; 2],
    /// [`StackMeta::fps`].
    pub fps: f64,
    /// [`StackMeta::frame_interval_s`], seconds.
    pub frame_interval_s: f64,
    /// [`StackMeta::loop_playback`]: 1 yes, 0 no, -1 not said.
    pub loop_playback: c_int,
}

fn metadata_code(f: MetadataFormat) -> c_int {
    match f {
        MetadataFormat::None => FTL_METADATA_NONE,
        MetadataFormat::ImageJ => FTL_METADATA_IMAGEJ,
        MetadataFormat::Ome => FTL_METADATA_OME,
    }
}

fn mode_code(m: DisplayMode) -> c_int {
    match m {
        DisplayMode::Grayscale => FTL_MODE_GRAYSCALE,
        DisplayMode::Composite => FTL_MODE_COMPOSITE,
        DisplayMode::Color => FTL_MODE_COLOR,
    }
}

impl From<&StackMeta> for FtlMetadata {
    fn from(m: &StackMeta) -> Self {
        let nan = |v: Option<f64>| v.unwrap_or(f64::NAN);
        let (c0, c1) = m.calibration.unwrap_or((f64::NAN, f64::NAN));
        FtlMetadata {
            channels: m.channels,
            slices: m.slices,
            frames: m.frames,
            format: metadata_code(m.source_format),
            mode: mode_code(m.mode),
            pixel_width: nan(m.pixel_width),
            pixel_height: nan(m.pixel_height),
            spacing: nan(m.spacing),
            calibration: [c0, c1],
            fps: nan(m.fps),
            frame_interval_s: nan(m.frame_interval_s),
            loop_playback: m.loop_playback.map_or(-1, c_int::from),
        }
    }
}

/// [`ResolvedDimensions`], in C's terms.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FtlDims {
    /// [`ResolvedDimensions::channels`].
    pub channels: usize,
    /// [`ResolvedDimensions::slices`].
    pub slices: usize,
    /// [`ResolvedDimensions::frames`].
    pub frames: usize,
    /// [`ResolvedDimensions::triple_axis_warning`]: several channels with Z
    /// and time both real, which three slots cannot show at once.
    pub triple_axis_warning: bool,
}

impl From<ResolvedDimensions> for FtlDims {
    fn from(d: ResolvedDimensions) -> Self {
        FtlDims {
            channels: d.channels,
            slices: d.slices,
            frames: d.frames,
            triple_axis_warning: d.triple_axis_warning,
        }
    }
}

/// [`WriterOptions`] and the [`StackMetaWrite`] inside it, in C's terms.
///
/// Fill it with [`ftl_writer_options_default`] and change what differs — a
/// structure built field by field would break the first time one is added.
/// A double left NaN, a pointer left NULL and `loop_playback` left -1 are not
/// written. The metadata fields (`mode` to the end) are used only when
/// `metadata_format` is not `FTL_METADATA_NONE`; `pixel_width` and
/// `pixel_height` also go to the resolution tags, as the Rust writer does.
///
/// Not here: [`StackMetaWrite::channel_lut`], [`StackMetaWrite::extra`] and
/// [`StackMetaWrite::trailing`].
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FtlWriterOptions {
    /// Frame width, pixels.
    pub width: u32,
    /// Frame height, pixels.
    pub height: u32,
    /// An `FTL_TYPE_*`; the default is `FTL_TYPE_U16`.
    pub sample_type: c_int,
    /// [`WriterOptions::samples_per_pixel`]: 1 grayscale, 3 RGB, 4 or more
    /// with `cmyk` for CMYK.
    pub samples_per_pixel: u16,
    /// An `FTL_COMPRESSION_*`.
    pub compression: u16,
    /// [`WriterOptions::compression_level`], or `FTL_LEVEL_DEFAULT`.
    pub compression_level: i32,
    /// [`WriterOptions::rows_per_strip`], or 0 for the library's choice.
    pub rows_per_strip: u32,
    /// [`WriterOptions::planar`]: frames go in plane after plane rather than
    /// interleaved.
    pub planar: bool,
    /// [`WriterOptions::cmyk`].
    pub cmyk: bool,
    /// [`WriterOptions::predictor`].
    pub predictor: bool,
    /// [`WriterOptions::bigtiff`]: force BigTIFF (it is automatic past 4 GiB).
    pub bigtiff: bool,
    /// [`WriterOptions::description`]: a verbatim `ImageDescription`, UTF-8,
    /// instead of structured metadata.
    pub description: *const c_char,
    /// [`WriterOptions::metadata_format`], an `FTL_METADATA_*`;
    /// `FTL_METADATA_NONE` writes no structured metadata. `FTL_METADATA_OME`
    /// stores `FTL_TYPE_I64` and `FTL_TYPE_U64` samples as doubles, and
    /// `FTL_TYPE_F16` ones as `ome_half_floats` says.
    pub metadata_format: c_int,
    /// [`StackMetaWrite::mode`], an `FTL_MODE_*`.
    pub mode: c_int,
    /// [`WriterOptions::ome_half_floats`], an `FTL_OME_HALF_*`.
    pub ome_half_floats: c_int,
    /// Channels per time point; the planes go in `xyczt` order.
    pub channels: usize,
    /// Z slices per time point. Time points are counted at the finish.
    pub slices: usize,
    /// [`StackMetaWrite::unit`], UTF-8.
    pub unit: *const c_char,
    /// [`StackMetaWrite::pixel_size`]'s width, in `unit`s.
    pub pixel_width: f64,
    /// [`StackMetaWrite::pixel_size`]'s height, in `unit`s.
    pub pixel_height: f64,
    /// [`StackMetaWrite::spacing`].
    pub spacing: f64,
    /// [`StackMetaWrite::calibration`], `c0` and `c1`.
    pub calibration: [f64; 2],
    /// [`StackMetaWrite::range`], the display window.
    pub range: [f64; 2],
    /// [`StackMetaWrite::fps`].
    pub fps: f64,
    /// [`StackMetaWrite::frame_interval_s`].
    pub frame_interval_s: f64,
    /// [`StackMetaWrite::loop_playback`]: 1, 0, or -1 for unsaid.
    pub loop_playback: c_int,
    /// [`StackMetaWrite::channel`]: `named_channels` names, UTF-8 (OME only).
    pub channel_names: *const *const c_char,
    /// `named_channels` RGB colours, three bytes each, for `channel_names`.
    pub channel_colors: *const u8,
    /// How many `channel_names` and `channel_colors` there are.
    pub named_channels: usize,
}

fn sample_type_of(v: c_int) -> Result<SampleType, String> {
    Ok(match v {
        FTL_TYPE_U8 => SampleType::U8,
        FTL_TYPE_I8 => SampleType::I8,
        FTL_TYPE_U16 => SampleType::U16,
        FTL_TYPE_I16 => SampleType::I16,
        FTL_TYPE_U32 => SampleType::U32,
        FTL_TYPE_I32 => SampleType::I32,
        FTL_TYPE_F32 => SampleType::F32,
        FTL_TYPE_U64 => SampleType::U64,
        FTL_TYPE_I64 => SampleType::I64,
        FTL_TYPE_F64 => SampleType::F64,
        FTL_TYPE_F16 => SampleType::F16,
        _ => {
            return Err(format!(
                "sample_type {v} is not one of the FTL_TYPE_* values"
            ))
        }
    })
}

/// The `FTL_TYPE_*` of `t`. Exhaustive, so a type added to the crate has to
/// be given a code here before it builds.
fn type_code(t: SampleType) -> c_int {
    match t {
        SampleType::U8 => FTL_TYPE_U8,
        SampleType::I8 => FTL_TYPE_I8,
        SampleType::U16 => FTL_TYPE_U16,
        SampleType::I16 => FTL_TYPE_I16,
        SampleType::F16 => FTL_TYPE_F16,
        SampleType::U32 => FTL_TYPE_U32,
        SampleType::I32 => FTL_TYPE_I32,
        SampleType::F32 => FTL_TYPE_F32,
        SampleType::U64 => FTL_TYPE_U64,
        SampleType::I64 => FTL_TYPE_I64,
        SampleType::F64 => FTL_TYPE_F64,
    }
}

/// `t` in C's words: its `FTL_TYPE_*` name and the C type of one sample.
fn type_name(t: SampleType) -> &'static str {
    match t {
        SampleType::U8 => "FTL_TYPE_U8 (uint8_t)",
        SampleType::I8 => "FTL_TYPE_I8 (int8_t)",
        SampleType::U16 => "FTL_TYPE_U16 (uint16_t)",
        SampleType::I16 => "FTL_TYPE_I16 (int16_t)",
        SampleType::F16 => "FTL_TYPE_F16 (half floats, as uint16_t bits)",
        SampleType::U32 => "FTL_TYPE_U32 (uint32_t)",
        SampleType::I32 => "FTL_TYPE_I32 (int32_t)",
        SampleType::F32 => "FTL_TYPE_F32 (float)",
        SampleType::U64 => "FTL_TYPE_U64 (uint64_t)",
        SampleType::I64 => "FTL_TYPE_I64 (int64_t)",
        SampleType::F64 => "FTL_TYPE_F64 (double)",
    }
}

fn compression_of(v: u16) -> Result<Compression, String> {
    Ok(match v {
        FTL_COMPRESSION_NONE => Compression::None,
        FTL_COMPRESSION_LZW => Compression::Lzw,
        FTL_COMPRESSION_DEFLATE => Compression::Deflate,
        FTL_COMPRESSION_PACKBITS => Compression::PackBits,
        FTL_COMPRESSION_ZSTD => Compression::Zstd,
        _ => {
            return Err(format!(
                "compression {v} is not one the writer takes (FTL_COMPRESSION_*)"
            ))
        }
    })
}

fn metadata_format_of(v: c_int) -> Result<MetadataFormat, String> {
    match v {
        FTL_METADATA_NONE => Ok(MetadataFormat::None),
        FTL_METADATA_IMAGEJ => Ok(MetadataFormat::ImageJ),
        FTL_METADATA_OME => Ok(MetadataFormat::Ome),
        _ => Err(format!(
            "metadata_format {v} is not one of the FTL_METADATA_* values"
        )),
    }
}

fn ome_half_floats_of(v: c_int) -> Result<OmeHalfFloats, String> {
    match v {
        FTL_OME_HALF_WIDEN_TO_F32 => Ok(OmeHalfFloats::WidenToF32),
        FTL_OME_HALF_KEEP_F16_MARKED => Ok(OmeHalfFloats::KeepF16Marked),
        _ => Err(format!(
            "ome_half_floats {v} is not one of the FTL_OME_HALF_* values"
        )),
    }
}

fn mode_of(v: c_int) -> Result<DisplayMode, String> {
    match v {
        FTL_MODE_GRAYSCALE => Ok(DisplayMode::Grayscale),
        FTL_MODE_COMPOSITE => Ok(DisplayMode::Composite),
        FTL_MODE_COLOR => Ok(DisplayMode::Color),
        _ => Err(format!("mode {v} is not one of the FTL_MODE_* values")),
    }
}

/// `v`, or nothing for NaN; infinity is refused.
fn optional(name: &str, v: f64) -> Result<Option<f64>, String> {
    if v.is_nan() {
        Ok(None)
    } else if v.is_finite() {
        Ok(Some(v))
    } else {
        Err(format!("{name} is {v}, not a number it can write"))
    }
}

/// Both of a pair, or neither.
fn optional_pair(name: &str, v: [f64; 2]) -> Result<Option<(f64, f64)>, String> {
    match (optional(name, v[0])?, optional(name, v[1])?) {
        (Some(a), Some(b)) => Ok(Some((a, b))),
        (None, None) => Ok(None),
        _ => Err(format!(
            "{name} has one value NaN and the other not; give both or neither"
        )),
    }
}

/// A NUL-terminated UTF-8 string from C, or nothing for NULL.
///
/// # Safety
///
/// `p` is null or points to a NUL-terminated string.
unsafe fn c_str<'a>(name: &str, p: *const c_char) -> Result<Option<&'a str>, String> {
    if p.is_null() {
        return Ok(None);
    }
    CStr::from_ptr(p)
        .to_str()
        .map(Some)
        .map_err(|_| format!("{name} is not UTF-8"))
}

impl FtlWriterOptions {
    /// Back to [`WriterOptions`], refusing what C can say and Rust cannot: an
    /// enumeration value out of range, half a pair, text that is not UTF-8.
    /// What both can say and the writer refuses (a zero width, CMYK on three
    /// samples) is left to [`TiffWriter::new`], which says it the same way to
    /// both.
    ///
    /// # Safety
    ///
    /// The pointers are null or valid as the header describes them.
    unsafe fn to_options(self) -> Result<WriterOptions, String> {
        let sample_type = sample_type_of(self.sample_type)?;
        let compression = compression_of(self.compression)?;
        let format = metadata_format_of(self.metadata_format)?;
        let mut o = WriterOptions::new(self.width, self.height, sample_type)
            .samples_per_pixel(self.samples_per_pixel)
            .compression(compression)
            .planar(self.planar)
            .cmyk(self.cmyk)
            .predictor(self.predictor)
            .bigtiff(self.bigtiff);
        if self.compression_level != FTL_LEVEL_DEFAULT {
            o = o.compression_level(self.compression_level);
        }
        if self.rows_per_strip != 0 {
            o = o.rows_per_strip(self.rows_per_strip);
        }
        if let Some(d) = c_str("description", self.description)? {
            o = o.description(d);
        }
        if format == MetadataFormat::None {
            return Ok(o);
        }

        if self.channels == 0 || self.slices == 0 {
            return Err(format!(
                "channels and slices have to be at least 1 (got {} and {})",
                self.channels, self.slices
            ));
        }
        o = o.ome_half_floats(ome_half_floats_of(self.ome_half_floats)?);
        let mut m = StackMetaWrite::new(self.channels, self.slices).mode(mode_of(self.mode)?);
        if let Some(u) = c_str("unit", self.unit)? {
            m = m.unit(u);
        }
        if let Some((w, h)) = optional_pair("pixel size", [self.pixel_width, self.pixel_height])? {
            m = m.pixel_size(w, h);
        }
        if let Some(s) = optional("spacing", self.spacing)? {
            m = m.spacing(s);
        }
        if let Some((c0, c1)) = optional_pair("calibration", self.calibration)? {
            m = m.calibration(c0, c1);
        }
        if let Some((lo, hi)) = optional_pair("range", self.range)? {
            m = m.range(lo, hi);
        }
        if let Some(fps) = optional("fps", self.fps)? {
            m = m.fps(fps);
        }
        if let Some(dt) = optional("frame_interval_s", self.frame_interval_s)? {
            m = m.frame_interval_s(dt);
        }
        m = match self.loop_playback {
            -1 => m,
            0 => m.loop_playback(false),
            1 => m.loop_playback(true),
            v => return Err(format!("loop_playback {v} is not -1, 0 or 1")),
        };
        if self.named_channels > 0 {
            if self.channel_names.is_null() || self.channel_colors.is_null() {
                return Err(format!(
                    "named_channels is {} but channel_names or channel_colors is NULL",
                    self.named_channels
                ));
            }
            if self.named_channels > isize::MAX as usize / 3 {
                return Err("named_channels is larger than memory can address".to_string());
            }
            let names = std::slice::from_raw_parts(self.channel_names, self.named_channels);
            let colors = std::slice::from_raw_parts(self.channel_colors, 3 * self.named_channels);
            for (i, (&name, rgb)) in names.iter().zip(colors.as_chunks::<3>().0).enumerate() {
                let name = c_str("a channel name", name)?
                    .ok_or_else(|| format!("channel_names[{i}] is NULL"))?;
                m = m.channel(name, [rgb[0], rgb[1], rgb[2]]);
            }
        }
        Ok(o.metadata(m).metadata_format(format))
    }
}

/// An open stack behind a handle: [`TiffStack`], and the scratch its readers
/// decode through.
pub struct FtlStack {
    inner: TiffStack,
    /// What a decode needs between the file and the caller's buffer (a strip's
    /// worth of decompressed bytes, for a few reads a whole frame), kept from
    /// call to call so that reading frame after frame allocates nothing
    /// frame-sized once warm. A pool, because a stack is readable from several
    /// threads at once: a call takes one, or makes one when every one is in
    /// use, and gives it back when it is done. So the pool holds as many as
    /// calls were ever in flight on the stack at once, until it is freed — the
    /// most the decodes needed at any one time, which before the pool they
    /// allocated afresh on every call.
    scratch: Mutex<Vec<DecodeScratch>>,
}

impl FtlStack {
    fn new(inner: TiffStack) -> Self {
        FtlStack {
            inner,
            scratch: Mutex::new(Vec::new()),
        }
    }

    /// `f` with a scratch of its own, from the pool. The lock is held only to
    /// take one and to give it back, never across a decode; a poisoned lock is
    /// taken anyway, since a `Vec` of scratch has no invariant a panic could
    /// break. A scratch is lost, not returned, when `f` panics, which the
    /// caller's panic guard turns into `FTL_FAILED`.
    fn with_scratch<R>(&self, f: impl FnOnce(&mut DecodeScratch) -> R) -> R {
        let pool = || self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        let mut scratch = pool().pop().unwrap_or_default();
        let result = f(&mut scratch);
        pool().push(scratch);
        result
    }
}

/// A writer behind a handle: [`TiffWriter`] on a buffered file.
pub struct FtlWriter {
    inner: TiffWriter<BufWriter<File>>,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

/// This library's failure reporting: its own last-error slot above, the
/// shared scaffolding in [`fast_tiff_c_api_support::Errors`].
static ERRORS: Errors = Errors::new(
    &LAST_ERROR,
    FTL_INVALID_ARGUMENT,
    FTL_FAILED,
    "fast-tiff-lib",
);

/// The status for an error from the Rust API: its kind's, whichever function
/// it came from. Exhaustive, so a kind added to the crate has to be given one
/// here before it builds.
fn status_of(e: &Error) -> c_int {
    match e.kind() {
        ErrorKind::Io => FTL_IO,
        ErrorKind::NotTiff => FTL_NOT_TIFF,
        ErrorKind::Malformed | ErrorKind::Unsupported => FTL_FORMAT,
        ErrorKind::Unavailable => FTL_UNAVAILABLE,
        ErrorKind::TooLarge => FTL_TOO_LARGE,
        ErrorKind::InvalidInput => FTL_INVALID_ARGUMENT,
        ErrorKind::Internal => FTL_FAILED,
    }
}

/// `ERRORS.fail` with an error from the Rust API, its whole chain in the message.
fn fail_with(e: &Error) -> c_int {
    ERRORS.fail(status_of(e), format!("{e:#}"))
}

/// The handle `s`, or the status to return for a null one.
///
/// # Safety
///
/// `s` is null or came from [`ftl_open`] or [`ftl_open_bytes`] and has not
/// been freed.
unsafe fn handle<'a>(s: *const FtlStack) -> Result<&'a FtlStack, c_int> {
    s.as_ref()
        .ok_or_else(|| ERRORS.fail(FTL_INVALID_ARGUMENT, "the stack handle is NULL"))
}

/// The stack behind `s`, or the status to return for a null one.
///
/// # Safety
///
/// As for [`handle`].
unsafe fn stack<'a>(s: *const FtlStack) -> Result<&'a TiffStack, c_int> {
    handle(s).map(|s| &s.inner)
}

/// The handle `s` and its stack's frame `index`, or the status to return.
///
/// # Safety
///
/// As for [`handle`].
unsafe fn frame_at<'a>(
    s: *const FtlStack,
    index: usize,
) -> Result<(&'a FtlStack, &'a FrameInfo), c_int> {
    let h = handle(s)?;
    match h.inner.frames.get(index) {
        Some(f) => Ok((h, f)),
        None => Err(ERRORS.fail(
            FTL_INVALID_ARGUMENT,
            format!(
                "frame {index} is past the end of {} frame(s)",
                h.inner.frames.len()
            ),
        )),
    }
}

/// Why the last call on this thread that did not return `FTL_OK` failed, as a
/// NUL-terminated UTF-8 string. Empty before any has.
///
/// The pointer stays valid until the next failure on the same thread; copy
/// the text to keep it. Empty, too, on a thread being torn down.
#[no_mangle]
pub extern "C" fn ftl_last_error() -> *const c_char {
    ERRORS.last_error()
}

/// The library's version, `"major.minor.patch"`, NUL-terminated and static.
/// The header is only good for the version it shipped with.
#[no_mangle]
pub extern "C" fn ftl_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// [`set_parallel_decode`](crate::set_parallel_decode): let large decodes
/// (and the writer's compression) split across cores. Process-wide; off by
/// default; the pixels are the same either way.
#[no_mangle]
pub extern "C" fn ftl_set_parallel_decode(enabled: bool) {
    crate::set_parallel_decode(enabled);
}

/// Open and index the TIFF at `path`, memory-mapped ([`TiffStack::open`]).
/// On `FTL_OK`, `*out` is the stack, to be freed with [`ftl_stack_free`]; on
/// anything else it is NULL. `FTL_UNAVAILABLE` in a build without the `mmap`
/// feature: read the file yourself and use [`ftl_open_bytes`].
///
/// The file must not change while it is open.
///
/// # Safety
///
/// `path` is null or a NUL-terminated string; `out` points to writable
/// memory for one pointer.
#[no_mangle]
pub unsafe extern "C" fn ftl_open(path: *const c_char, out: *mut *mut FtlStack) -> c_int {
    ERRORS.guarded(|| {
        if out.is_null() {
            return ERRORS.fail(FTL_INVALID_ARGUMENT, "out is NULL");
        }
        out.write(std::ptr::null_mut());
        let path = match c_str("path", path) {
            Ok(Some(p)) => p,
            Ok(None) => return ERRORS.fail(FTL_INVALID_ARGUMENT, "path is NULL"),
            Err(why) => return ERRORS.fail(FTL_INVALID_ARGUMENT, why),
        };
        #[cfg(not(feature = "mmap"))]
        {
            let _ = path;
            ERRORS.fail(
                FTL_UNAVAILABLE,
                "this build has no `mmap` feature, so no ftl_open; read the file and use ftl_open_bytes",
            )
        }
        #[cfg(feature = "mmap")]
        {
            match TiffStack::open(path) {
                Ok(inner) => {
                    out.write(Box::into_raw(Box::new(FtlStack::new(inner))));
                    FTL_OK
                }
                Err(e) => fail_with(&e),
            }
        }
    })
}

/// Index a TIFF held in memory ([`TiffStack::from_bytes`]). The `len` bytes
/// at `data` are copied, so the caller's buffer is free again as soon as this
/// returns. On `FTL_OK`, `*out` is the stack, to be freed with
/// [`ftl_stack_free`]; on anything else it is NULL.
///
/// # Safety
///
/// `data` points to `len` readable bytes; `out` points to writable memory for
/// one pointer.
#[no_mangle]
pub unsafe extern "C" fn ftl_open_bytes(
    data: *const c_void,
    len: usize,
    out: *mut *mut FtlStack,
) -> c_int {
    ERRORS.guarded(|| {
        if out.is_null() {
            return ERRORS.fail(FTL_INVALID_ARGUMENT, "out is NULL");
        }
        out.write(std::ptr::null_mut());
        if data.is_null() {
            return ERRORS.fail(FTL_INVALID_ARGUMENT, "data is NULL");
        }
        if len > isize::MAX as usize {
            return ERRORS.fail(
                FTL_INVALID_ARGUMENT,
                "len is larger than memory can address",
            );
        }
        let bytes = std::slice::from_raw_parts(data.cast::<u8>(), len).to_vec();
        match TiffStack::from_bytes(bytes) {
            Ok(inner) => {
                out.write(Box::into_raw(Box::new(FtlStack::new(inner))));
                FTL_OK
            }
            Err(e) => fail_with(&e),
        }
    })
}

/// Free a stack, and with it its mapping. NULL is ignored.
///
/// # Safety
///
/// `s` is null or came from [`ftl_open`] or [`ftl_open_bytes`] and has not
/// been freed.
#[no_mangle]
pub unsafe extern "C" fn ftl_stack_free(s: *mut FtlStack) {
    if !s.is_null() {
        drop(Box::from_raw(s));
    }
}

/// How many frames (IFDs, planes) the stack has; 0 for NULL.
///
/// # Safety
///
/// `s` is null or a live stack.
#[no_mangle]
pub unsafe extern "C" fn ftl_frame_count(s: *const FtlStack) -> usize {
    s.as_ref().map_or(0, |s| s.inner.frames.len())
}

/// Whether the file is a BigTIFF ([`TiffFlavor::Big`]); false for NULL.
///
/// # Safety
///
/// `s` is null or a live stack.
#[no_mangle]
pub unsafe extern "C" fn ftl_stack_is_bigtiff(s: *const FtlStack) -> bool {
    s.as_ref()
        .is_some_and(|s| s.inner.flavor == TiffFlavor::Big)
}

/// Whether the file is big-endian (`MM`, [`ByteOrder::Big`]); false for NULL.
/// Informational: the readers hand back host-order values either way.
///
/// # Safety
///
/// `s` is null or a live stack.
#[no_mangle]
pub unsafe extern "C" fn ftl_stack_is_big_endian(s: *const FtlStack) -> bool {
    s.as_ref()
        .is_some_and(|s| s.inner.byte_order == ByteOrder::Big)
}

/// Frame `index`'s layout.
///
/// # Safety
///
/// `s` is null or a live stack; `out` points to writable memory for one
/// [`FtlFrameInfo`].
#[no_mangle]
pub unsafe extern "C" fn ftl_frame_info(
    s: *const FtlStack,
    index: usize,
    out: *mut FtlFrameInfo,
) -> c_int {
    let (_, f) = match frame_at(s, index) {
        Ok(v) => v,
        Err(status) => return status,
    };
    if out.is_null() {
        return ERRORS.fail(FTL_INVALID_ARGUMENT, "out is NULL");
    }
    out.write(FtlFrameInfo::from(f));
    FTL_OK
}

/// What the file's metadata says (see [`FtlMetadata`]).
///
/// # Safety
///
/// `s` is null or a live stack; `out` points to writable memory for one
/// [`FtlMetadata`].
#[no_mangle]
pub unsafe extern "C" fn ftl_metadata(s: *const FtlStack, out: *mut FtlMetadata) -> c_int {
    let st = match stack(s) {
        Ok(st) => st,
        Err(status) => return status,
    };
    if out.is_null() {
        return ERRORS.fail(FTL_INVALID_ARGUMENT, "out is NULL");
    }
    out.write(FtlMetadata::from(&st.meta));
    FTL_OK
}

/// The calibration unit ([`StackMeta::unit`], such as `"µm"`), UTF-8, by the
/// snprintf convention: as much as fits in `cap` bytes, NUL-terminated and cut
/// between characters, and the whole length back, not counting the NUL. 0
/// when the file names none. A NULL stack, or a NULL `buf` with a nonzero
/// `cap`, is `-FTL_INVALID_ARGUMENT`.
///
/// # Safety
///
/// `s` is null or a live stack; `buf` is null or points to `cap` writable
/// bytes.
#[no_mangle]
pub unsafe extern "C" fn ftl_metadata_unit(
    s: *const FtlStack,
    buf: *mut c_char,
    cap: usize,
) -> isize {
    fast_tiff_c_api_support::len_of(
        stack(s).map(|st| ERRORS.put_text(st.meta.unit.as_deref().unwrap_or(""), buf, cap)),
    )
}

/// The first IFD's `ImageDescription` ([`TiffStack::description`]), verbatim,
/// by the snprintf convention (see [`ftl_metadata_unit`]). 0 when the file
/// has none.
///
/// # Safety
///
/// `s` is null or a live stack; `buf` is null or points to `cap` writable
/// bytes.
#[no_mangle]
pub unsafe extern "C" fn ftl_description(
    s: *const FtlStack,
    buf: *mut c_char,
    cap: usize,
) -> isize {
    fast_tiff_c_api_support::len_of(
        stack(s).map(|st| ERRORS.put_text(st.description.as_deref().unwrap_or(""), buf, cap)),
    )
}

/// [`resolve_dimensions`]: how a viewer reads `channels` x `slices` x
/// `frames` — classified by size, not by the file's labels, and with Z folded
/// into time unless both are real. The product never changes.
///
/// # Safety
///
/// `out` points to writable memory for one [`FtlDims`].
#[no_mangle]
pub unsafe extern "C" fn ftl_resolve_dimensions(
    channels: usize,
    slices: usize,
    frames: usize,
    out: *mut FtlDims,
) -> c_int {
    ERRORS.guarded(|| {
        if out.is_null() {
            return ERRORS.fail(FTL_INVALID_ARGUMENT, "out is NULL");
        }
        // The promise is that the product never changes, which needs one:
        // a count of zero, or a product past `size_t`, has nothing to keep.
        if channels == 0 || slices == 0 || frames == 0 {
            return ERRORS.fail(
                FTL_INVALID_ARGUMENT,
                format!("{channels} x {slices} x {frames}: every count has to be at least 1"),
            );
        }
        if channels
            .checked_mul(slices)
            .and_then(|v| v.checked_mul(frames))
            .is_none()
        {
            return ERRORS.fail(
                FTL_INVALID_ARGUMENT,
                format!("{channels} x {slices} x {frames} is more frames than size_t counts"),
            );
        }
        out.write(resolve_dimensions(channels, slices, frames).into());
        FTL_OK
    })
}

/// The frame (IFD) that holds channel `c`, slice `z` and time point `t`:
/// `(t * slices + z) * channels + c`, ImageJ's `xyczt` order. `dims` may be
/// NULL for the file's own labels ([`FtlMetadata`]), or a resolution of them
/// from [`ftl_resolve_dimensions`]. A position outside `dims`, or a frame the
/// file does not have, is refused.
///
/// # Safety
///
/// `s` is null or a live stack; `dims` is null or points to one [`FtlDims`];
/// `index` points to one writable `size_t`.
#[no_mangle]
pub unsafe extern "C" fn ftl_plane_index(
    s: *const FtlStack,
    dims: *const FtlDims,
    c: usize,
    z: usize,
    t: usize,
    index: *mut usize,
) -> c_int {
    let st = match stack(s) {
        Ok(st) => st,
        Err(status) => return status,
    };
    if index.is_null() {
        return ERRORS.fail(FTL_INVALID_ARGUMENT, "index is NULL");
    }
    let (channels, slices, frames) = match dims.as_ref() {
        Some(d) => (d.channels, d.slices, d.frames),
        None => (st.meta.channels, st.meta.slices, st.meta.frames),
    };
    if c >= channels || z >= slices || t >= frames {
        return ERRORS.fail(
            FTL_INVALID_ARGUMENT,
            format!("(c {c}, z {z}, t {t}) is outside {channels} x {slices} x {frames}"),
        );
    }
    let i = t
        .checked_mul(slices)
        .and_then(|v| v.checked_add(z))
        .and_then(|v| v.checked_mul(channels))
        .and_then(|v| v.checked_add(c));
    match i {
        Some(i) if i < st.frames.len() => {
            index.write(i);
            FTL_OK
        }
        _ => ERRORS.fail(
            FTL_INVALID_ARGUMENT,
            format!(
                "(c {c}, z {z}, t {t}) is past the end of the file's {} frame(s)",
                st.frames.len()
            ),
        ),
    }
}

/// How many values [`ftl_read_u8`], [`ftl_read_u16`], [`ftl_read_f32`],
/// [`ftl_read_f64`] and [`ftl_read_stored`] write for frame `index`: `width *
/// height * samples_per_pixel` ([`FrameInfo::sample_count`]).
/// [`ftl_read_rgb_u8`] and [`ftl_read_rgb_u16`] write `3 * width * height`
/// instead.
///
/// # Safety
///
/// `s` is null or a live stack; `count` points to one writable `size_t`.
#[no_mangle]
pub unsafe extern "C" fn ftl_sample_count(
    s: *const FtlStack,
    index: usize,
    count: *mut usize,
) -> c_int {
    let (_, f) = match frame_at(s, index) {
        Ok(v) => v,
        Err(status) => return status,
    };
    if count.is_null() {
        return ERRORS.fail(FTL_INVALID_ARGUMENT, "count is NULL");
    }
    match f.sample_count() {
        Ok(n) => {
            count.write(n);
            FTL_OK
        }
        Err(e) => fail_with(&e),
    }
}

/// The type of frame `index`'s samples, an `FTL_TYPE_*`, from its
/// `BitsPerSample` and `SampleFormat` ([`FrameInfo::sample_type`]): the type
/// [`ftl_read_stored`] reads it as, and the one a writer writing it back
/// takes. 4-bit palette indices are `FTL_TYPE_U8`, one to a byte, as the
/// readers give them; a 16-bit float is `FTL_TYPE_F16`. A depth and format no
/// type names (an 8-bit float, a 12-bit integer) is `FTL_FORMAT`, and
/// `*sample_type` is left as it was.
///
/// # Safety
///
/// `s` is null or a live stack; `sample_type` points to one writable `int`.
#[no_mangle]
pub unsafe extern "C" fn ftl_sample_type(
    s: *const FtlStack,
    index: usize,
    sample_type: *mut c_int,
) -> c_int {
    let (_, f) = match frame_at(s, index) {
        Ok(v) => v,
        Err(status) => return status,
    };
    if sample_type.is_null() {
        return ERRORS.fail(FTL_INVALID_ARGUMENT, "sample_type is NULL");
    }
    match f.sample_type().with_context(|| format!("frame {index}")) {
        Ok(t) => {
            sample_type.write(type_code(t));
            FTL_OK
        }
        Err(e) => fail_with(&e),
    }
}

/// Values a reader writes: one plane per sample, or three for the RGB ones.
type Count = fn(&FrameInfo) -> Result<usize>;

fn all_samples(f: &FrameInfo) -> Result<usize> {
    f.sample_count()
}

fn three_planes(f: &FrameInfo) -> Result<usize> {
    f.pixel_count()?.checked_mul(3).context(
        ErrorKind::TooLarge,
        "frame geometry overflows address space",
    )
}

fn takes_u8(f: &FrameInfo) -> Result<()> {
    if !matches!(f.bits_per_sample, 4 | 8) {
        bail!(
            InvalidInput,
            "the frame is {}-bit; ftl_read_u8 takes 8-bit frames (and 4-bit palette indices), \
             ftl_read_u16 or ftl_read_f32 the rest",
            f.bits_per_sample
        );
    }
    Ok(())
}

fn takes_u16(f: &FrameInfo) -> Result<()> {
    if f.bits_per_sample == 4 && f.samples_per_pixel <= 1 {
        bail!(
            InvalidInput,
            "the frame is 4-bit; ftl_read_u8 and ftl_read_f32 read its values as they are, \
             ftl_read_u16 has no widening for them"
        );
    }
    Ok(())
}

fn takes_any(_: &FrameInfo) -> Result<()> {
    Ok(())
}

/// That the frame's samples are `want`s, which [`ftl_read_stored`] was asked
/// for: any other type would make its buffer the wrong array.
fn takes_type(f: &FrameInfo, want: SampleType) -> Result<()> {
    let have = f.sample_type()?;
    if have != want {
        bail!(
            InvalidInput,
            "the frame's samples are {}, and ftl_read_stored was asked for {}: it reads a frame \
             only as its own type, which ftl_sample_type gives",
            type_name(have),
            type_name(want)
        );
    }
    Ok(())
}

fn takes_cmyk(f: &FrameInfo) -> Result<()> {
    if !f.is_cmyk() {
        bail!(
            InvalidInput,
            "the frame is not CMYK (FtlFrameInfo.cmyk: photometric {}, ink set {}, {} {}-bit \
             sample(s) a pixel); only CMYK converts to RGB, and an RGB frame's planes are \
             already red, green and blue",
            f.photometric,
            f.ink_set,
            f.samples_per_pixel,
            f.bits_per_sample
        );
    }
    Ok(())
}

fn takes_cmyk_u8(f: &FrameInfo) -> Result<()> {
    takes_cmyk(f)?;
    if f.bits_per_sample != 8 {
        bail!(
            InvalidInput,
            "the frame's inks are {}-bit; ftl_read_rgb_u8 takes 8-bit CMYK, ftl_read_rgb_u16 \
             8- and 16-bit",
            f.bits_per_sample
        );
    }
    Ok(())
}

/// `f` over `out` cut into `planes` destinations of `n` values each, held on
/// the stack for the few planes nearly every frame has, so that cutting
/// allocates nothing.
fn with_planes<T, R>(
    out: &mut [T],
    n: usize,
    planes: usize,
    f: impl FnOnce(&mut [&mut [T]]) -> R,
) -> R {
    const ON_STACK: usize = 4;
    // `n` is never 0 for a frame the index let through (it refuses an empty
    // image), but a cut of 0 would panic: then `out` is empty and every
    // destination is too.
    let mut cut = out.chunks_exact_mut(n.max(1));
    let mut next = || cut.next().unwrap_or_default();
    if planes <= ON_STACK {
        let mut parts: [&mut [T]; ON_STACK] = std::array::from_fn(|_| next());
        f(&mut parts[..planes])
    } else {
        let mut parts: Vec<&mut [T]> = (0..planes).map(|_| next()).collect();
        f(&mut parts)
    }
}

/// Decode frame `index` in `units`, every plane one after another, straight
/// into the `len` values at `out`: after checking `out`, `len` against
/// `count`, and the frame against `takes` (a reader's own refusal of a frame
/// it does not take, in the C interface's words), in that order, so a call
/// refused writes nothing. A decode that fails part of the way leaves `out`
/// holding whatever it had reached.
///
/// `out` is an array of `T`, which is `units`' sample or, for a half float's
/// bits read as bytes, a whole number of them: `count`, `len` and the
/// alignment are in `T`s.
///
/// # Safety
///
/// `s` is null or a live stack; `out` is null or points to `len` writable,
/// initialized values.
unsafe fn read_into<U: Units, T: bytemuck::Pod>(
    s: *const FtlStack,
    index: usize,
    units: U,
    out: *mut T,
    len: usize,
    count: Count,
    takes: impl FnOnce(&FrameInfo) -> Result<()>,
) -> c_int {
    ERRORS.guarded(|| {
        let (h, f) = match frame_at(s, index) {
            Ok(v) => v,
            Err(status) => return status,
        };
        if out.is_null() {
            return ERRORS.fail(FTL_INVALID_ARGUMENT, "out is NULL");
        }
        if !out.is_aligned() {
            return ERRORS.fail(
                FTL_INVALID_ARGUMENT,
                format!(
                    "out is not aligned for its {}-byte values",
                    std::mem::align_of::<T>()
                ),
            );
        }
        let needed = match count(f) {
            Ok(n) => n,
            Err(e) => return fail_with(&e),
        };
        if len < needed {
            return ERRORS.fail(
                FTL_INVALID_ARGUMENT,
                format!("out holds {len} values; frame {index} decodes to {needed}"),
            );
        }
        if let Err(e) = takes(f) {
            return fail_with(&e);
        }
        let frame = match h.inner.frame(index) {
            Ok(frame) => frame,
            Err(e) => return fail_with(&e),
        };
        // Vetted, so a frame claiming more than its strips hold is refused
        // here, before a byte of `out` is written.
        let per_plane = match frame
            .plane_len(units)
            .with_context(|| format!("frame {index}"))
        {
            Ok(n) => n,
            Err(e) => return fail_with(&e),
        };
        // The decode's bytes and the buffer's, compared only when both are
        // known: two sizes past the address space are no match.
        let planes = frame.planes(units);
        let unit = std::mem::size_of::<U::Sample>();
        let value = std::mem::size_of::<T>();
        let decoded = per_plane
            .checked_mul(planes)
            .and_then(|n| n.checked_mul(unit));
        match (decoded, needed.checked_mul(value)) {
            (Some(a), Some(b)) if a == b => {}
            _ => {
                return ERRORS.fail(
                    FTL_FAILED,
                    format!(
                        "frame {index} decodes to {planes} plane(s) of {per_plane} {unit}-byte \
                         samples, not the {needed} {value}-byte values expected"
                    ),
                )
            }
        }
        // SAFETY: `out` is not NULL and is aligned (both checked above), and
        // the caller promises `len >= needed` writable values. A slice asks
        // too that they be initialized, which a fresh `malloc` is not: the
        // header asks C for initialized memory, as the plugin ABI asks a
        // plugin, rather than the core decoding into `MaybeUninit`. Nothing
        // here reads a value of `out` the decode did not write first, so what
        // the buffer held cannot change what it gets (the oracle's dirty
        // buffers check that).
        let out = std::slice::from_raw_parts_mut(out, needed);
        // The same memory as `units`' samples: `T` itself, or the bytes of
        // a `T` that is a whole number of them, so this cast cannot fail.
        let out: &mut [U::Sample] = bytemuck::cast_slice_mut(out);
        // Reading ZSTD without the codec comes back as the build's limit, not
        // the file's fault: the decoder says `Unavailable`, the status writing
        // it gets.
        let read = h.with_scratch(|scratch| {
            with_planes(out, per_plane, planes, |parts| {
                frame.read_into(units, 0, parts, scratch).map(drop)
            })
        });
        match read.with_context(|| format!("frame {index}")) {
            Ok(()) => FTL_OK,
            Err(e) => fail_with(&e),
        }
    })
}

/// Frame `index` as raw 8-bit samples, every sample plane one after another
/// ([`Stored`]): 8-bit frames, and 4-bit palette indices as one byte each;
/// anything wider is `FTL_INVALID_ARGUMENT`, the frame being one this reader
/// does not take. `out` holds `len` bytes, at least [`ftl_sample_count`].
///
/// Like every reader here, it decodes straight into `out`, so after a status
/// other than `FTL_OK` what `out` holds is unspecified (see the
/// [module docs](crate::capi)).
///
/// # Safety
///
/// `s` is null or a live stack; `out` is null or points to `len` writable,
/// initialized bytes.
#[no_mangle]
pub unsafe extern "C" fn ftl_read_u8(
    s: *const FtlStack,
    index: usize,
    out: *mut u8,
    len: usize,
) -> c_int {
    // One byte a sample, so no byte order to choose.
    read_into(
        s,
        index,
        Stored(ByteOrder::host()),
        out,
        len,
        all_samples,
        takes_u8,
    )
}

/// Frame `index` as 16-bit display samples, every sample plane one after
/// another ([`Display`]): 16-bit as it is, 8-bit widened onto 0..=65535,
/// signed offset into unsigned, 32- and 64-bit rescaled from
/// `range[0]..range[1]` — or from each plane's own minimum and maximum when
/// `range` is NULL. A half float comes back as its 16 bits, unmapped, so every
/// negative half sorts above every positive one: [`ftl_read_f32`] and
/// [`ftl_read_f64`] give its values. A 4-bit frame is `FTL_INVALID_ARGUMENT`:
/// [`ftl_read_u8`] and [`ftl_read_f32`] read it. `out` holds `len` values, at
/// least [`ftl_sample_count`], and is aligned for them (`FTL_INVALID_ARGUMENT`
/// if not).
///
/// # Safety
///
/// `s` is null or a live stack; `range` is null or points to two floats;
/// `out` is null or points to `len` writable, initialized values.
#[no_mangle]
pub unsafe extern "C" fn ftl_read_u16(
    s: *const FtlStack,
    index: usize,
    range: *const f32,
    out: *mut u16,
    len: usize,
) -> c_int {
    let range = if range.is_null() {
        None
    } else {
        let (lo, hi) = (range.read(), range.add(1).read());
        if !lo.is_finite() || !hi.is_finite() {
            return ERRORS.fail(
                FTL_INVALID_ARGUMENT,
                format!("range {lo}..{hi} is not finite"),
            );
        }
        Some((lo, hi))
    };
    read_into(
        s,
        index,
        Display { range },
        out,
        len,
        all_samples,
        takes_u16,
    )
}

/// Frame `index` as floats in the file's own units, every sample plane one
/// after another ([`File`](crate::units::File)): any depth, integer or
/// float, with no widening, offset or rescale (an 8-bit 200 is 200.0, a
/// signed 16-bit -1 is -1.0, a half float its exact value); integers past
/// 2^24 and 64-bit floats round to the nearest float. `out` holds `len`
/// values, at least [`ftl_sample_count`], and is aligned for them
/// (`FTL_INVALID_ARGUMENT` if not).
///
/// # Safety
///
/// `s` is null or a live stack; `out` is null or points to `len` writable,
/// initialized floats.
#[no_mangle]
pub unsafe extern "C" fn ftl_read_f32(
    s: *const FtlStack,
    index: usize,
    out: *mut f32,
    len: usize,
) -> c_int {
    read_into(s, index, FileUnits, out, len, all_samples, takes_any)
}

/// Frame `index` as doubles in the file's own units, every sample plane one
/// after another ([`FileF64`]): [`ftl_read_f32`]'s values, exact for every
/// type of 32 bits or fewer (an `int32_t` past 2^24 is itself, a half float
/// its value) and for doubles, which come back bit for bit, NaN payloads and
/// all. A 64-bit integer past 2^53 rounds to the nearest double:
/// [`ftl_read_stored`] gives it exactly. An 8-bit float is `FTL_FORMAT`. `out`
/// holds `len` values, at least [`ftl_sample_count`], and is aligned for them
/// (`FTL_INVALID_ARGUMENT` if not).
///
/// # Safety
///
/// `s` is null or a live stack; `out` is null or points to `len` writable,
/// initialized doubles.
#[no_mangle]
pub unsafe extern "C" fn ftl_read_f64(
    s: *const FtlStack,
    index: usize,
    out: *mut f64,
    len: usize,
) -> c_int {
    read_into(s, index, FileF64, out, len, all_samples, takes_any)
}

/// Frame `index`'s samples exactly as stored, values of their own type in
/// the host's byte order, every sample plane one after another ([`Native`]):
/// nothing widened, offset, rescaled or rounded. An `int32_t` label past 2^24
/// is itself, a `uint64_t` past 2^53 too, a `double` its own bits.
///
/// `sample_type` is the frame's own `FTL_TYPE_*`, which [`ftl_sample_type`]
/// gives, and says what `out` is an array of: `uint8_t` for `FTL_TYPE_U8`
/// (4-bit palette indices too, one per byte), `int32_t` for `FTL_TYPE_I32`,
/// and so on, and for `FTL_TYPE_F16` each half float's 16 bits as a
/// `uint16_t`. Any other type is `FTL_INVALID_ARGUMENT`, refused before
/// decoding, even one of the same size, whose values the caller would
/// misread; so is a number that is no `FTL_TYPE_*`. A frame whose depth and
/// format no type names is `FTL_FORMAT`, as [`ftl_sample_type`] says of it.
/// `out` holds `len` values of the type, at least [`ftl_sample_count`], and is
/// aligned for them (`FTL_INVALID_ARGUMENT` if not).
///
/// # Safety
///
/// `s` is null or a live stack; `out` is null or points to `len` writable,
/// initialized values of the type `sample_type` names.
#[no_mangle]
pub unsafe extern "C" fn ftl_read_stored(
    s: *const FtlStack,
    index: usize,
    sample_type: c_int,
    out: *mut c_void,
    len: usize,
) -> c_int {
    /// [`read_into`] of [`Native`]`<T>`, refusing a frame of another type.
    ///
    /// # Safety
    ///
    /// As for [`ftl_read_stored`], with `out` an array of `T`.
    unsafe fn native<T: crate::units::NativeSample>(
        s: *const FtlStack,
        index: usize,
        out: *mut c_void,
        len: usize,
    ) -> c_int {
        let takes = |f: &FrameInfo| takes_type(f, T::TYPE);
        read_into(
            s,
            index,
            Native::<T>::new(),
            out.cast::<T>(),
            len,
            all_samples,
            takes,
        )
    }
    let want = match sample_type_of(sample_type) {
        Ok(t) => t,
        Err(why) => return ERRORS.fail(FTL_INVALID_ARGUMENT, why),
    };
    match want {
        SampleType::U8 => native::<u8>(s, index, out, len),
        SampleType::I8 => native::<i8>(s, index, out, len),
        SampleType::U16 => native::<u16>(s, index, out, len),
        SampleType::I16 => native::<i16>(s, index, out, len),
        SampleType::U32 => native::<u32>(s, index, out, len),
        SampleType::I32 => native::<i32>(s, index, out, len),
        SampleType::F32 => native::<f32>(s, index, out, len),
        SampleType::U64 => native::<u64>(s, index, out, len),
        SampleType::I64 => native::<i64>(s, index, out, len),
        SampleType::F64 => native::<f64>(s, index, out, len),
        // A half float has no type of its own, in C or in `Native`: its bits,
        // which are what `Stored` in the host's order writes for a 16-bit
        // sample, into an array of `uint16_t`.
        SampleType::F16 => read_into(
            s,
            index,
            Stored(ByteOrder::host()),
            out.cast::<u16>(),
            len,
            all_samples,
            |f: &FrameInfo| takes_type(f, SampleType::F16),
        ),
    }
}

/// An 8-bit CMYK frame (`FtlFrameInfo.cmyk`) converted to red, green and
/// blue planes, one after another ([`CmykRgb8`]); anything else is
/// `FTL_INVALID_ARGUMENT`. An RGB frame needs no conversion: [`ftl_read_u8`]
/// gives its planes. `out` holds `len` bytes, at least `3 * width * height`.
///
/// # Safety
///
/// `s` is null or a live stack; `out` is null or points to `len` writable,
/// initialized bytes.
#[no_mangle]
pub unsafe extern "C" fn ftl_read_rgb_u8(
    s: *const FtlStack,
    index: usize,
    out: *mut u8,
    len: usize,
) -> c_int {
    read_into(s, index, CmykRgb8, out, len, three_planes, takes_cmyk_u8)
}

/// [`ftl_read_rgb_u8`] as 16-bit samples ([`CmykRgb16`]), for 8- and 16-bit
/// CMYK frames alike, into an `out` aligned for them.
///
/// # Safety
///
/// `s` is null or a live stack; `out` is null or points to `len` writable,
/// initialized values.
#[no_mangle]
pub unsafe extern "C" fn ftl_read_rgb_u16(
    s: *const FtlStack,
    index: usize,
    out: *mut u16,
    len: usize,
) -> c_int {
    read_into(s, index, CmykRgb16, out, len, three_planes, takes_cmyk)
}

/// The smallest and largest finite value across a whole 32- or 64-bit frame,
/// every plane of it ([`Frame::value_range`](crate::Frame::value_range)); `0`
/// and `1` when the frame is constant or has no finite value. Not what
/// [`ftl_read_u16`] uses when given no range — that scales each plane by its
/// own — but what to give it to put every plane, or several frames, on one
/// scale. NaN and NaN for an 8- or 16-bit frame, whose own integer range is
/// the one to use. Either output may be NULL.
///
/// # Safety
///
/// `s` is null or a live stack; `min` and `max` are each null or writable.
#[no_mangle]
pub unsafe extern "C" fn ftl_float_minmax(
    s: *const FtlStack,
    index: usize,
    min: *mut f32,
    max: *mut f32,
) -> c_int {
    ERRORS.guarded(|| {
        let (h, _) = match frame_at(s, index) {
            Ok(v) => v,
            Err(status) => return status,
        };
        let range = h
            .inner
            .frame(index)
            .and_then(|frame| {
                let wide = matches!(frame.info().bits_per_sample, 32 | 64);
                Ok((wide, h.with_scratch(|scratch| frame.value_range(scratch))?))
            })
            .with_context(|| format!("frame {index}"));
        match range {
            Ok((wide, r)) => {
                // A range to scale by: what a constant frame, or one with no
                // finite value, has none of is `0..=1`.
                let (lo, hi) = match (wide, r) {
                    (false, _) => (f32::NAN, f32::NAN),
                    (true, Some((lo, hi))) if hi > lo => (lo, hi),
                    (true, _) => (0.0, 1.0),
                };
                if !min.is_null() {
                    min.write(lo);
                }
                if !max.is_null() {
                    max.write(hi);
                }
                FTL_OK
            }
            Err(e) => fail_with(&e),
        }
    })
}

/// Fill `out` with the writer's defaults: 16-bit grayscale, uncompressed, no
/// metadata, and every optional field unset. Width and height are 0 and have
/// to be set.
///
/// # Safety
///
/// `out` is null or points to writable memory for one [`FtlWriterOptions`].
#[no_mangle]
pub unsafe extern "C" fn ftl_writer_options_default(out: *mut FtlWriterOptions) -> c_int {
    if out.is_null() {
        return ERRORS.fail(FTL_INVALID_ARGUMENT, "out is NULL");
    }
    out.write(FtlWriterOptions {
        width: 0,
        height: 0,
        sample_type: FTL_TYPE_U16,
        samples_per_pixel: 1,
        compression: FTL_COMPRESSION_NONE,
        compression_level: FTL_LEVEL_DEFAULT,
        rows_per_strip: 0,
        planar: false,
        cmyk: false,
        predictor: false,
        bigtiff: false,
        description: std::ptr::null(),
        metadata_format: FTL_METADATA_NONE,
        mode: FTL_MODE_GRAYSCALE,
        ome_half_floats: FTL_OME_HALF_WIDEN_TO_F32,
        channels: 1,
        slices: 1,
        unit: std::ptr::null(),
        pixel_width: f64::NAN,
        pixel_height: f64::NAN,
        spacing: f64::NAN,
        calibration: [f64::NAN; 2],
        range: [f64::NAN; 2],
        fps: f64::NAN,
        frame_interval_s: f64::NAN,
        loop_playback: -1,
        channel_names: std::ptr::null(),
        channel_colors: std::ptr::null(),
        named_channels: 0,
    });
    FTL_OK
}

/// Create (or truncate) the file at `path` and a writer for it
/// ([`TiffWriter::create`]). The options are checked before the file is
/// touched, so options it refuses leave no file behind. On `FTL_OK`, `*out`
/// is the writer, to be finished with [`ftl_writer_finish`] or abandoned
/// with [`ftl_writer_free`]; on anything else it is NULL. The options'
/// strings are copied.
///
/// # Safety
///
/// `path` is null or a NUL-terminated string; `options` is null or points to
/// one [`FtlWriterOptions`] whose pointers are null or valid as documented;
/// `out` points to writable memory for one pointer.
#[no_mangle]
pub unsafe extern "C" fn ftl_writer_create(
    path: *const c_char,
    options: *const FtlWriterOptions,
    out: *mut *mut FtlWriter,
) -> c_int {
    ERRORS.guarded(|| {
        if out.is_null() {
            return ERRORS.fail(FTL_INVALID_ARGUMENT, "out is NULL");
        }
        out.write(std::ptr::null_mut());
        let path = match c_str("path", path) {
            Ok(Some(p)) => p,
            Ok(None) => return ERRORS.fail(FTL_INVALID_ARGUMENT, "path is NULL"),
            Err(why) => return ERRORS.fail(FTL_INVALID_ARGUMENT, why),
        };
        let Some(options) = options.as_ref() else {
            return ERRORS.fail(FTL_INVALID_ARGUMENT, "options is NULL");
        };
        let opts = match options.to_options() {
            Ok(o) => o,
            Err(why) => return ERRORS.fail(FTL_INVALID_ARGUMENT, why),
        };
        if cfg!(all(target_arch = "wasm32", target_os = "unknown")) {
            return ERRORS.fail(FTL_UNAVAILABLE, "this target has no filesystem to write to");
        }
        // Validated against memory first, so a refusal — ZSTD without
        // `codec-zstd` among them — leaves no file behind.
        if let Err(e) = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts.clone()) {
            return fail_with(&e);
        }
        let file = match File::create(path) {
            Ok(f) => f,
            Err(e) => return ERRORS.fail(FTL_IO, format!("could not create {path}: {e}")),
        };
        match TiffWriter::new(BufWriter::new(file), opts) {
            Ok(inner) => {
                out.write(Box::into_raw(Box::new(FtlWriter { inner })));
                FTL_OK
            }
            Err(e) => fail_with(&e),
        }
    })
}

/// Hand one frame of `count` values at `samples` to `write`, after the
/// checks every typed writer shares.
///
/// # Safety
///
/// `w` is null or a live writer; `samples` is null or points to `count`
/// readable values.
unsafe fn write_with<T>(
    w: *mut FtlWriter,
    samples: *const T,
    count: usize,
    write: impl FnOnce(&mut TiffWriter<BufWriter<File>>, &[T]) -> Result<()>,
) -> c_int {
    ERRORS.guarded(|| {
        let Some(w) = w.as_mut() else {
            return ERRORS.fail(FTL_INVALID_ARGUMENT, "the writer handle is NULL");
        };
        if samples.is_null() {
            return ERRORS.fail(FTL_INVALID_ARGUMENT, "samples is NULL");
        }
        if count > isize::MAX as usize / std::mem::size_of::<T>().max(1) {
            return ERRORS.fail(
                FTL_INVALID_ARGUMENT,
                "count is larger than memory can address",
            );
        }
        match write(&mut w.inner, std::slice::from_raw_parts(samples, count)) {
            Ok(()) => FTL_OK,
            Err(e) => fail_with(&e),
        }
    })
}

/// Append one frame of `count` 8-bit samples ([`TiffWriter::write_frame_u8`];
/// `FTL_TYPE_U8` only). `count` is `width * height * samples_per_pixel`,
/// interleaved, or plane after plane with `planar`.
///
/// # Safety
///
/// `w` is null or a live writer; `samples` points to `count` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn ftl_writer_write_u8(
    w: *mut FtlWriter,
    samples: *const u8,
    count: usize,
) -> c_int {
    write_with(w, samples, count, |w, s| w.write_frame_u8(s))
}

/// [`ftl_writer_write_u8`] for `FTL_TYPE_U16` ([`TiffWriter::write_frame_u16`]).
///
/// # Safety
///
/// `w` is null or a live writer; `samples` points to `count` readable values.
#[no_mangle]
pub unsafe extern "C" fn ftl_writer_write_u16(
    w: *mut FtlWriter,
    samples: *const u16,
    count: usize,
) -> c_int {
    write_with(w, samples, count, |w, s| w.write_frame_u16(s))
}

/// [`ftl_writer_write_u8`] for `FTL_TYPE_F32` ([`TiffWriter::write_frame_f32`]).
///
/// # Safety
///
/// `w` is null or a live writer; `samples` points to `count` readable floats.
#[no_mangle]
pub unsafe extern "C" fn ftl_writer_write_f32(
    w: *mut FtlWriter,
    samples: *const f32,
    count: usize,
) -> c_int {
    write_with(w, samples, count, |w, s| w.write_frame_f32(s))
}

/// [`ftl_writer_write_u8`] for `FTL_TYPE_F64` ([`TiffWriter::write_frame_f64`]).
///
/// # Safety
///
/// `w` is null or a live writer; `samples` points to `count` readable
/// doubles.
#[no_mangle]
pub unsafe extern "C" fn ftl_writer_write_f64(
    w: *mut FtlWriter,
    samples: *const f64,
    count: usize,
) -> c_int {
    write_with(w, samples, count, |w, s| w.write_frame_f64(s))
}

/// Append one frame of any sample type as `len` raw little-endian bytes
/// ([`TiffWriter::write_frame_bytes`]): how the types without a function of
/// their own (`I8`, `I16`, `U32`, `I32`, `U64`, `I64`, and `F16` from each
/// half float's 16 bits) are written. `len` is `width * height *
/// samples_per_pixel * bytes_per_sample`.
///
/// The bytes are of the writer's `sample_type` whatever the file stores. Under
/// OME metadata, which has no 64-bit integer, `FTL_TYPE_I64` and
/// `FTL_TYPE_U64` samples are stored as doubles, and a frame with one that no
/// double is exactly (some past 2^53) is `FTL_INVALID_ARGUMENT`, with
/// [`ftl_last_error`] naming the frame and the value. Nothing of that frame is
/// written. The frames before it are in the file, which is not a TIFF until
/// [`ftl_writer_finish`]: finish it without the rest, or [`ftl_writer_free`]
/// the writer and delete what it left.
///
/// # Safety
///
/// `w` is null or a live writer; `data` points to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn ftl_writer_write_bytes(
    w: *mut FtlWriter,
    data: *const c_void,
    len: usize,
) -> c_int {
    write_with(w, data.cast::<u8>(), len, |w, s| w.write_frame_bytes(s))
}

/// How many frames the writer has taken so far; 0 for NULL.
///
/// # Safety
///
/// `w` is null or a live writer.
#[no_mangle]
pub unsafe extern "C" fn ftl_writer_frames_written(w: *const FtlWriter) -> usize {
    w.as_ref().map_or(0, |w| w.inner.frames_written())
}

/// Write the directory, the metadata and the header, and close the file
/// ([`TiffWriter::finish`]); the file is not a TIFF until this succeeds.
/// Frees the writer whatever it returns: on a failure the file left behind is
/// not a valid TIFF. A frame count that does not divide into `channels *
/// slices` is refused here, as it is in Rust.
///
/// # Safety
///
/// `w` is null or a live writer, which is not used again.
#[no_mangle]
pub unsafe extern "C" fn ftl_writer_finish(w: *mut FtlWriter) -> c_int {
    if w.is_null() {
        return ERRORS.fail(FTL_INVALID_ARGUMENT, "the writer handle is NULL");
    }
    let w = Box::from_raw(w);
    ERRORS.guarded(move || {
        let closed = w.inner.finish().and_then(|file| {
            file.into_inner()
                .map_err(|e| e.into_error())
                .context("could not write the file")
        });
        match closed {
            Ok(_) => FTL_OK,
            Err(e) => fail_with(&e),
        }
    })
}

/// Abandon a writer without finishing: the file stays as far as it got, which
/// is not a valid TIFF — delete it. NULL is ignored.
///
/// # Safety
///
/// `w` is null or a live writer, which is not used again.
#[no_mangle]
pub unsafe extern "C" fn ftl_writer_free(w: *mut FtlWriter) {
    if !w.is_null() {
        drop(Box::from_raw(w));
    }
}

#[cfg(test)]
#[path = "capi_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "capi_oracle_tests.rs"]
mod oracle_tests;
