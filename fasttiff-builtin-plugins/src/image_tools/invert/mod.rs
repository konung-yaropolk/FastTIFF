//! Invert: the smallest useful filter, and the boundary's oracle.
//!
//! It inverts **whatever is loaded**. A single-plane file is a stack with one
//! plane in it, so there is one tool rather than two and nothing to choose
//! between: open a photograph and it inverts the photograph, open a timelapse
//! and it inverts the timelapse.
//!
//! # About the type's range, not the plane's
//!
//! `255 - v` for 8-bit, `65535 - v` for 16-bit — which is what ImageJ's
//! `Edit > Invert` does, and it buys two properties that reflecting about each
//! plane's own min and max does not:
//!
//! * **It is exactly reversible.** Running it twice is the identity, because
//!   the range it reflects about does not depend on the data.
//! * **It is comparable across planes.** A per-plane range gives every plane a
//!   different mapping, so a dim frame and a bright frame come back equally
//!   bright — which destroys exactly the signal a timelapse is of.
//!
//! It also keeps the file's bit depth, where a per-plane range has to widen to
//! float: there is no 16-bit answer to "reflect about 41.6".
//!
//! Every integer type is inverted so, in its own type: each plane is read as
//! it is stored and each sample reflected exactly, `lo + hi - v` about the
//! type's ends — `-1 - v` for the signed ones, `4294967295 - v` for unsigned
//! 32-bit — which in a type's whole range is the complement of the sample's
//! bits. A 32-bit integer stack keeps every value, where `f32` would have
//! rounded those past 2^24.
//!
//! # Float has no range of its own
//!
//! So for a float stack there is nothing to reflect about without looking at
//! the data, and it is measured: one pass for the stack's global minimum and
//! maximum, then `min + max - v`. Global rather than per-plane, for the
//! comparability reason above, and said in the log — unlike the integer cases,
//! the mapping depends on the file. A stack of doubles is measured and
//! inverted in `f64`, and stays a stack of doubles.

use fasttiff_plugin_api::{
    HostContext, HostContextExt, ImageInfo, ImageSpec, ImageStream, Lane, Outcome, ParamDecl,
    Params, PixelType, Plane, Plugin, PluginError, PluginInfo,
};

use crate::shared::{in_new_window, target};

/// Invert every plane of whatever is loaded, about the sample type's range.
#[derive(Default)]
pub struct Invert;

impl Plugin for Invert {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.fasttiff.invert", "Invert")
            .menu_path("Filters")
            .version(env!("CARGO_PKG_VERSION"))
            .author("FastTIFF")
            .description(
                "Invert about the sample type's full range — 255-v for 8-bit, 65535-v for \
                 16-bit. Every plane of a stack, or the one plane of a single image. \
                 Exactly reversible, and keeps the file's bit depth.",
            )
    }

    fn params(&self, _host: &dyn HostContext) -> Vec<ParamDecl> {
        vec![in_new_window()]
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

/// The result: the stack's shape, type and metadata, streamed.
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

    // The whole stack comes back, so it is handed over a plane at a time.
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
