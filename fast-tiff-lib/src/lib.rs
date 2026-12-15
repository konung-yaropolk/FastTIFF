//! Lazy, memory-mapped reading and streaming writing of multi-frame TIFF
//! stacks: IFD indexing, ImageJ and OME-TIFF metadata, and per-frame decoding.
//! The README has the tour.
//!
//! # Reading
//!
//! [`TiffStack::open`] or [`TiffStack::from_bytes`] indexes a file, and
//! [`TiffStack::frame`] hands out one of its frames, a [`Frame`]. Every read
//! of one is [`Frame::read`] or [`Frame::read_into`], in the [units]
//! the samples should come back in — which also fix their type — with a
//! [`DecodeScratch`] the caller keeps, so that a stream of frames allocates
//! nothing frame-sized once it is warm:
//!
//! ```no_run
//! use fast_tiff_lib::units::{Display, File};
//! use fast_tiff_lib::{DecodeScratch, TiffStack};
//!
//! let stack = TiffStack::from_bytes(std::fs::read("movie.tif")?)?;
//! let (mut shown, mut values) = (Vec::new(), Vec::new());
//! let mut scratch = DecodeScratch::new();
//! for i in 0..stack.frame_count() {
//!     let frame = stack.frame(i)?;
//!     // On the u16 display scale; borrowed from the file when it already
//!     // is that, decoded into `shown` otherwise.
//!     let (pixels, maps) = frame.read(Display { range: None }, 0, &mut shown, &mut scratch)?;
//!     println!("frame {i}: {} pixels, shown as {:?}", pixels.len(), maps.plane(0));
//!     // In the file's own units, as f32; `units::FileF64` and
//!     // `units::Native` are the exact reads, for measuring wide data.
//!     let (samples, ()) = frame.read(File, 0, &mut values, &mut scratch)?;
//!     println!("first value {}", samples[0]);
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! [`Frame::crop`] narrows a frame to the strips or tiles covering a band or
//! a rectangle before anything is read, and [`TiffStack::preload`] decodes a
//! whole stack at once, in parallel across frames.
//!
//! # From C and C++
//!
//! With the `capi` feature the crate is also a C library: `capi` is the
//! interface, `include/fast_tiff_lib.h` declares it, and
//!
//! ```text
//! cargo rustc -p fast-tiff-lib --release --features capi --crate-type cdylib,staticlib
//! ```
//!
//! builds it as a shared and a static library. The README's "From C and C++"
//! has the rest: what lands where, how to link it, and what a C caller should
//! know.
//!
//! # Errors
//!
//! Every fallible call returns this crate's [`Result`], whose [`Error`] says
//! what went wrong in words and, through [`Error::kind`], what kind of failure
//! it was: the bytes are [not a TIFF](ErrorKind::NotTiff) at all, the file is
//! [damaged](ErrorKind::Malformed), it uses something this library
//! [does not read](ErrorKind::Unsupported) or this build
//! [left out](ErrorKind::Unavailable), it is [too large](ErrorKind::TooLarge)
//! for this target, the operating system [failed](ErrorKind::Io) an open, a
//! read or a write, or the call itself [asked for what cannot be
//! done](ErrorKind::InvalidInput). Decide on the kind, never on the words:
//!
//! ```no_run
//! use fast_tiff_lib::{ErrorKind, TiffStack};
//!
//! match TiffStack::from_bytes(std::fs::read("scan.dat")?) {
//!     Ok(stack) => println!("{} frames", stack.frames.len()),
//!     // Some other format: hand it to another reader.
//!     Err(e) if e.kind() == ErrorKind::NotTiff => {}
//!     Err(e) => eprintln!("{e:#}"),
//! }
//! # Ok::<(), std::io::Error>(())
//! ```
//!
//! An [`Error`] is a [`std::error::Error`], `Send`, `Sync` and `'static`, so
//! `?` takes it into `anyhow`, `Box<dyn Error>` and the like, and `{:#}`
//! prints its whole cause chain.

pub mod budget;
#[cfg(feature = "capi")]
pub mod capi;
pub mod decode;
pub mod display;
pub mod encode;
mod error;
mod frame;
pub mod ifd;
pub mod index;
pub mod metadata;
pub mod units;

// The test reads (`test_reads.rs`) name the crate as its integration suites
// do, so one file serves both.
#[cfg(test)]
extern crate self as fast_tiff_lib;
#[cfg(test)]
mod test_reads;

pub use decode::{
    parallel_decode_enabled, parallel_decode_scope, set_parallel_decode,
    set_thread_parallel_decode, ParallelDecodeScope, PARALLEL_MIN_PIXELS,
};
pub use display::DisplayMap;
pub use encode::{
    OmeHalfFloats, SampleType, TiffWriter, WriterOptions, DEFAULT_DEFLATE_LEVEL, DEFAULT_ZSTD_LEVEL,
};
pub use error::{Error, ErrorKind, Result};
pub use frame::{Coverage, Crop, DecodeScratch, DisplayMaps, Frame, Pixels};
pub use ifd::{ByteOrder, TiffFlavor};
pub use index::{Bytes, Compression, FrameInfo, SampleFormat, Strips, TiffStack};
pub use metadata::roi::{point_rois_from_imagej, roi_set_zip, PointRoi, RoiPoint};
pub use metadata::{
    color_ramp_lut, colormap_to_lut, composite_color, default_composite_lut, default_lut_for,
    grayscale_lut, resolve_dimensions, ChannelDisplay, DisplayMode, MetadataFormat,
    ResolvedDimensions, StackMeta, StackMetaWrite,
};

/// The readers [`Frame`] replaced are gone, and nothing answers to their
/// names: the 27 functions, the band types `crop` and `crop_rows` returned
/// (now crate-private behind [`Frame::crop`] and its [`Coverage`]), and
/// `TiffStack::prefetch_frame` ([`Frame::touch`]).
///
/// ```compile_fail,E0432
/// use fast_tiff_lib::read_frame_u16;
/// ```
///
/// ```compile_fail,E0432
/// use fast_tiff_lib::decode::read_planes_u8_into;
/// ```
///
/// ```compile_fail,E0432
/// use fast_tiff_lib::preload_frames_u16;
/// ```
///
/// ```compile_fail,E0432
/// use fast_tiff_lib::RowBand;
/// ```
///
/// ```compile_fail,E0603
/// use fast_tiff_lib::index::SampledBand;
/// ```
///
/// ```compile_fail,E0624
/// fn band(info: &fast_tiff_lib::FrameInfo) {
///     let _ = info.crop_rows(0..1);
/// }
/// ```
///
/// ```compile_fail,E0599
/// fn touch(stack: &fast_tiff_lib::TiffStack) {
///     stack.prefetch_frame(&stack.frames[0]);
/// }
/// ```
#[cfg(doctest)]
pub struct TheOldReadersAreGone;
