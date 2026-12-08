//! The units a [`Frame`] read gives its samples in, as types.
//!
//! Each marker fixes the sample type of the destination at compile time —
//! [`Display`] reads into `u16`, [`File`] into `f32`, [`Stored`] into bytes —
//! and what the read reports back. One pair of calls, [`Frame::read`] and
//! [`Frame::read_into`], then covers what used to take a reader per
//! combination of unit, destination and plane selection.
//!
//! | marker | sample | what each element is |
//! |---|---|---|
//! | [`Stored`]`(order)` | `u8` | the plane's samples as the file stores them, each sample's bytes in `order`; 4-bit indices one per byte |
//! | [`Native`]`<T>` | `T` | the stored samples as their own type, exactly: `i32` for a signed 32-bit frame, and so on ([`FrameInfo::sample_type`]) |
//! | [`Display`] | `u16` | the display scale of [`DisplayMap`](crate::DisplayMap): 8-bit widened, signed offset, wide data rescaled from `range` |
//! | [`File`] | `f32` | the file's own value: 200 is 200.0, -1 is -1.0, a float is itself (exact to 2^24) |
//! | [`FileF64`] | `f64` | the file's own value, exact for every type but 64-bit integers past 2^53 |
//! | [`CmykRgb8`], [`CmykRgb16`] | `u8`, `u16` | a CMYK frame converted to red, green and blue |
//!
//! For measuring, the exact reads are [`Native`] and [`FileF64`]. [`File`]
//! holds an integer exactly only up to 2^24 and narrows a double; it is the
//! read for a view, or for values known to fit.

use crate::decode::core;
use crate::frame::{DisplayMaps, Frame};
use crate::ifd::ByteOrder;
use crate::{DecodeScratch, FrameInfo, Result, SampleType};
use std::marker::PhantomData;

pub(crate) mod sealed {
    /// Proof of being inside the crate: the hidden methods of
    /// [`Units`](super::Units) take one, so only this crate can call them, and
    /// only this crate's markers implement the trait.
    pub struct Private;
    pub trait Sealed {}
}

/// The units a read gives its samples in. Implemented by the markers in this
/// module, and only by them.
pub trait Units: Copy + Send + Sync + sealed::Sealed {
    /// One element of a destination.
    type Sample: bytemuck::Pod + Default + Send + Sync;
    /// What a read says about what it did, besides the samples.
    type Report;

    #[doc(hidden)]
    fn planes(self, frame: &Frame<'_>, _: sealed::Private) -> usize;
    #[doc(hidden)]
    fn plane_len(self, info: &FrameInfo, _: sealed::Private) -> Result<usize>;
    #[doc(hidden)]
    fn borrow<'a>(
        self,
        frame: &Frame<'a>,
        plane: usize,
        _: sealed::Private,
    ) -> Option<&'a [Self::Sample]>;
    #[doc(hidden)]
    fn borrowed_report(self, frame: &Frame<'_>, _: sealed::Private) -> Self::Report;
    #[doc(hidden)]
    fn read_into(
        self,
        frame: &Frame<'_>,
        first: usize,
        out: &mut [&mut [Self::Sample]],
        scratch: &mut DecodeScratch,
        _: sealed::Private,
    ) -> Result<Self::Report>;
    /// Whether [`TiffStack::preload`](crate::TiffStack::preload) takes a
    /// frame of `info` in these units: every one but [`Stored`] takes every
    /// frame its reads take.
    #[doc(hidden)]
    fn preloads(self, _info: &FrameInfo, _: sealed::Private) -> Result<()> {
        Ok(())
    }
}

/// A plane's samples exactly as the file stores them — decompressed and with
/// the predictor undone, nothing widened, offset or rescaled — each sample's
/// bytes in the given order. Read as `&[i16]`, `&[u32]`, ... through bytemuck
/// with [`ByteOrder::host`]. 4-bit palette indices come one per byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stored(pub ByteOrder);

/// The `u16` display scale every bit depth is put on, so a renderer can treat
/// every channel alike; [`DisplayMap`](crate::DisplayMap) says how a file
/// value maps onto it. A 32- or 64-bit plane is rescaled linearly from
/// `range`, in the file's units, or from its own smallest and largest values
/// when `range` is `None`. 4-bit samples are palette indices, which have no
/// display scale: read them as [`Stored`] or [`File`]. A 16-bit float plane
/// comes back as its stored bits, as an unsigned 16-bit plane would, under
/// [`DisplayMap::Identity`](crate::DisplayMap::Identity), which is then a map
/// of the bits and not of the values: read those as [`File`] or [`FileF64`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Display {
    pub range: Option<(f32, f32)>,
}

/// `f32` in the file's own units, for every depth: an 8-bit 200 is 200.0, a
/// signed 16-bit -1 is -1.0, a half or single float is itself, a 4-bit index
/// is its index. Integers past 2^24 round, and a double narrows: [`FileF64`]
/// and [`Native`] are exact. 8-bit floats are refused.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct File;

/// `f64` in the file's own units: [`File`]'s values, exact for every type of
/// 32 bits or fewer (half floats included) and for doubles. A 64-bit integer
/// past 2^53 rounds to the nearest double. Converted a piece at a time, while
/// the piece is in cache, like [`File`]. A plane of doubles is borrowed when
/// the file stores it as [`Native`] borrows one: as one run (uncompressed,
/// predictor-free, in strips each starting where the last ends, of a
/// single-sample or planar frame), in the host's byte order, at an address
/// aligned for `f64`; any other is copied. NaN stays NaN. 8-bit floats are
/// refused.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FileF64;

/// A frame's samples as their own type, exactly as stored: `T` is the
/// frame's [`sample_type`](FrameInfo::sample_type) (`i32` for a signed 32-bit
/// frame, `f64` for a double one, `u8` for 4-bit indices), and any other `T`
/// is [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput).
///
/// It is [`Stored`]`(`[`ByteOrder::host`]`)` written through a `&mut [T]`:
/// nothing is converted but the byte order. A plane is borrowed when the
/// file stores it as one run, in the host's byte order, at an address aligned
/// for `T` — strip offsets can be odd, and then the read copies. A half float
/// has no Rust type, so [`SampleType::F16`] frames are read as [`File`],
/// [`FileF64`] or [`Stored`].
///
/// ```no_run
/// use fast_tiff_lib::units::Native;
/// use fast_tiff_lib::{DecodeScratch, SampleType, TiffStack};
///
/// let stack = TiffStack::from_bytes(std::fs::read("labels.tif")?)?;
/// let frame = stack.frame(0)?;
/// if frame.info().sample_type()? == SampleType::I32 {
///     let mut out = Vec::new();
///     let (labels, ()) = frame.read(Native::<i32>::new(), 0, &mut out, &mut DecodeScratch::new())?;
///     println!("first label {}", labels[0]);
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Native<T: NativeSample>(PhantomData<fn() -> T>);

impl<T: NativeSample> Native<T> {
    /// The marker.
    pub const fn new() -> Self {
        Native(PhantomData)
    }
}

impl<T: NativeSample> Default for Native<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: NativeSample> Clone for Native<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: NativeSample> Copy for Native<T> {}

impl<T: NativeSample> PartialEq for Native<T> {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl<T: NativeSample> Eq for Native<T> {}

impl<T: NativeSample> std::fmt::Debug for Native<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Native<{:?}>", T::TYPE)
    }
}

/// The Rust types a [`Native`] read gives samples as, one per [`SampleType`]
/// but the half float: `u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64`,
/// `f32` and `f64`. Sealed.
pub trait NativeSample: bytemuck::Pod + Default + Send + Sync + sealed::Sealed {
    /// The sample type a frame must have for this to read it.
    const TYPE: SampleType;
}

macro_rules! native_samples {
    ($($t:ty => $v:ident),* $(,)?) => {$(
        impl sealed::Sealed for $t {}
        impl NativeSample for $t {
            const TYPE: SampleType = SampleType::$v;
        }
    )*};
}

native_samples! {
    u8 => U8, i8 => I8, u16 => U16, i16 => I16, u32 => U32,
    i32 => I32, u64 => U64, i64 => I64, f32 => F32, f64 => F64,
}

/// A CMYK frame ([`FrameInfo::is_cmyk`], 8-bit inks) as red, green and blue
/// bytes: `R = (1 - C)(1 - K)` and so on, over inks normalised to 0..=1.
/// Three planes, whatever the frame's sample count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CmykRgb8;

/// [`CmykRgb8`] on the `u16` display scale, from 8- or 16-bit inks (8-bit
/// inks widened first, as [`Display`] widens them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CmykRgb16;

impl sealed::Sealed for Stored {}
impl sealed::Sealed for Display {}
impl sealed::Sealed for File {}
impl sealed::Sealed for FileF64 {}
impl<T: NativeSample> sealed::Sealed for Native<T> {}
impl sealed::Sealed for CmykRgb8 {}
impl sealed::Sealed for CmykRgb16 {}

fn spp(info: &FrameInfo) -> usize {
    (info.samples_per_pixel as usize).max(1)
}

impl Units for Stored {
    type Sample = u8;
    type Report = ();
    fn planes(self, frame: &Frame<'_>, _: sealed::Private) -> usize {
        spp(frame.info())
    }
    fn plane_len(self, info: &FrameInfo, _: sealed::Private) -> Result<usize> {
        core::stored_plane_len(info)
    }
    fn borrow<'a>(self, frame: &Frame<'a>, plane: usize, _: sealed::Private) -> Option<&'a [u8]> {
        core::borrow_stored(frame.src(), self.0, plane)
    }
    fn borrowed_report(self, _: &Frame<'_>, _: sealed::Private) {}
    fn read_into(
        self,
        frame: &Frame<'_>,
        first: usize,
        out: &mut [&mut [u8]],
        scratch: &mut DecodeScratch,
        _: sealed::Private,
    ) -> Result<()> {
        core::stored(frame.src(), self.0, first, out, scratch)
    }
    fn preloads(self, info: &FrameInfo, _: sealed::Private) -> Result<()> {
        if !matches!(info.bits_per_sample, 4 | 8) {
            crate::error::bail!(
                InvalidInput,
                "a Stored preload is for 4- and 8-bit stacks, whose bytes are their samples; \
                 this one stores {}-bit samples",
                info.bits_per_sample
            );
        }
        Ok(())
    }
}

impl Units for Display {
    type Sample = u16;
    type Report = DisplayMaps;
    fn planes(self, frame: &Frame<'_>, _: sealed::Private) -> usize {
        spp(frame.info())
    }
    fn plane_len(self, info: &FrameInfo, _: sealed::Private) -> Result<usize> {
        core::display_plane_len(info)
    }
    fn borrow<'a>(self, frame: &Frame<'a>, plane: usize, _: sealed::Private) -> Option<&'a [u16]> {
        core::borrow_display(frame.src(), plane)
    }
    fn borrowed_report(self, _: &Frame<'_>, _: sealed::Private) -> DisplayMaps {
        // Only unsigned 16-bit samples are ever borrowed.
        DisplayMaps::One(crate::DisplayMap::Identity)
    }
    fn read_into(
        self,
        frame: &Frame<'_>,
        first: usize,
        out: &mut [&mut [u16]],
        scratch: &mut DecodeScratch,
        _: sealed::Private,
    ) -> Result<DisplayMaps> {
        core::display(frame.src(), self.range, first, out, scratch)
    }
}

impl Units for File {
    type Sample = f32;
    type Report = ();
    fn planes(self, frame: &Frame<'_>, _: sealed::Private) -> usize {
        spp(frame.info())
    }
    fn plane_len(self, info: &FrameInfo, _: sealed::Private) -> Result<usize> {
        core::file_plane_len(info, "a File read")
    }
    fn borrow<'a>(self, frame: &Frame<'a>, plane: usize, _: sealed::Private) -> Option<&'a [f32]> {
        core::borrow_file(frame.src(), plane)
    }
    fn borrowed_report(self, _: &Frame<'_>, _: sealed::Private) {}
    fn read_into(
        self,
        frame: &Frame<'_>,
        first: usize,
        out: &mut [&mut [f32]],
        scratch: &mut DecodeScratch,
        _: sealed::Private,
    ) -> Result<()> {
        core::file(frame.src(), first, out, scratch)
    }
}

impl Units for FileF64 {
    type Sample = f64;
    type Report = ();
    fn planes(self, frame: &Frame<'_>, _: sealed::Private) -> usize {
        spp(frame.info())
    }
    fn plane_len(self, info: &FrameInfo, _: sealed::Private) -> Result<usize> {
        core::file_plane_len(info, "a FileF64 read")
    }
    fn borrow<'a>(self, frame: &Frame<'a>, plane: usize, _: sealed::Private) -> Option<&'a [f64]> {
        core::borrow_file_f64(frame.src(), plane)
    }
    fn borrowed_report(self, _: &Frame<'_>, _: sealed::Private) {}
    fn read_into(
        self,
        frame: &Frame<'_>,
        first: usize,
        out: &mut [&mut [f64]],
        scratch: &mut DecodeScratch,
        _: sealed::Private,
    ) -> Result<()> {
        core::file_f64(frame.src(), first, out, scratch)
    }
}

impl<T: NativeSample> Units for Native<T> {
    type Sample = T;
    type Report = ();
    fn planes(self, frame: &Frame<'_>, _: sealed::Private) -> usize {
        spp(frame.info())
    }
    fn plane_len(self, info: &FrameInfo, _: sealed::Private) -> Result<usize> {
        core::native_plane_len(info, T::TYPE)
    }
    fn borrow<'a>(self, frame: &Frame<'a>, plane: usize, _: sealed::Private) -> Option<&'a [T]> {
        core::borrow_native(frame.src(), T::TYPE, plane)
    }
    fn borrowed_report(self, _: &Frame<'_>, _: sealed::Private) {}
    fn read_into(
        self,
        frame: &Frame<'_>,
        first: usize,
        out: &mut [&mut [T]],
        scratch: &mut DecodeScratch,
        _: sealed::Private,
    ) -> Result<()> {
        core::require_native(frame.info(), T::TYPE)?;
        // The destinations as the bytes a Stored read in the host's order
        // writes. Up to eight planes need no list of their own, so a serial
        // read stays free of allocation.
        const ON_STACK: usize = 8;
        let host = ByteOrder::host();
        let k = out.len();
        if k <= ON_STACK {
            let mut bytes: [&mut [u8]; ON_STACK] = Default::default();
            for (b, o) in bytes.iter_mut().zip(out.iter_mut()) {
                *b = bytemuck::cast_slice_mut(o);
            }
            core::stored(frame.src(), host, first, &mut bytes[..k], scratch)
        } else {
            let mut bytes: Vec<&mut [u8]> = out
                .iter_mut()
                .map(|o| bytemuck::cast_slice_mut(o))
                .collect();
            core::stored(frame.src(), host, first, &mut bytes, scratch)
        }
    }
}

impl Units for CmykRgb8 {
    type Sample = u8;
    type Report = ();
    fn planes(self, _: &Frame<'_>, _: sealed::Private) -> usize {
        3
    }
    fn plane_len(self, info: &FrameInfo, _: sealed::Private) -> Result<usize> {
        let n = core::cmyk_plane_len(info, "a CmykRgb8 read")?;
        crate::decode::cmyk::require_8bit_inks(info)?;
        Ok(n)
    }
    fn borrow<'a>(self, _: &Frame<'a>, _: usize, _: sealed::Private) -> Option<&'a [u8]> {
        None
    }
    fn borrowed_report(self, _: &Frame<'_>, _: sealed::Private) {}
    fn read_into(
        self,
        frame: &Frame<'_>,
        first: usize,
        out: &mut [&mut [u8]],
        scratch: &mut DecodeScratch,
        _: sealed::Private,
    ) -> Result<()> {
        crate::decode::cmyk::rgb8(frame.src(), first, out, scratch)
    }
}

impl Units for CmykRgb16 {
    type Sample = u16;
    type Report = ();
    fn planes(self, _: &Frame<'_>, _: sealed::Private) -> usize {
        3
    }
    fn plane_len(self, info: &FrameInfo, _: sealed::Private) -> Result<usize> {
        core::cmyk_plane_len(info, "a CmykRgb16 read")
    }
    fn borrow<'a>(self, _: &Frame<'a>, _: usize, _: sealed::Private) -> Option<&'a [u16]> {
        None
    }
    fn borrowed_report(self, _: &Frame<'_>, _: sealed::Private) {}
    fn read_into(
        self,
        frame: &Frame<'_>,
        first: usize,
        out: &mut [&mut [u16]],
        scratch: &mut DecodeScratch,
        _: sealed::Private,
    ) -> Result<()> {
        crate::decode::cmyk::rgb16(frame.src(), first, out, scratch)
    }
}
