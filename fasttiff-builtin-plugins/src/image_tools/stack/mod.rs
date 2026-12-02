//! Stack Tools: the operations that change a stack's *shape* rather than its
//! pixels' meaning.
//!
//! [`SliceKeeper`] and [`SliceRemover`] take planes out along an axis, and
//! [`SliceOrderInvert`] reverses their order. [`SplitStack`] divides a stack
//! along time or depth. It opens both parts in separate windows.
//!
//! # Axes, and what "a slice" means
//!
//! ImageJ's stack is a flat list of slices. FastTIFF's has three axes, so
//! "remove slices 3 to 7" is ambiguous until it says *along what*. Each tool
//! that takes planes out therefore offers an axis, exactly as `ZProject` does,
//! and operates along it while keeping every channel: a channel is not a slice,
//! and dropping half of one would leave a stack whose channels no longer line
//! up.
//!
//! # The plane order
//!
//! A result's planes are `xyczt` — channel fastest, then Z, then T — whether
//! returned whole or, as every tool here does, streamed to the host as they
//! are read. The one formula every tool here depends on is therefore
//!
//! ```text
//!     index = t * (slices * channels) + z * channels + c
//! ```
//!
//! # Shared with `Filters > Invert` and with deconvolution
//!
//! [`Store`], [`deliver`] and [`in_new_window`] used to live here, because
//! `Filters > Invert` is built from them as well and this was where three of
//! the four users were. They are in [`shared`](crate::shared) now: deconvolution
//! became a fourth user, and each of these is a Cargo feature that can be
//! compiled out on its own, which a plugin reaching into another plugin's module
//! does not survive.
//!
//! None of these tools has to *call* that formula: each walks the planes in
//! that order and emits them in that order, so the order is the loop nesting.
//! What they do instead is choose which `(z, t)` pairs to walk, and hand them
//! to `push_planes` already in order — which is why that is the one place
//! the ordering has to be right.
//!
//! # The samples as they are
//!
//! Every tool here moves planes and computes nothing, so each reads a plane
//! in the stack's own type and pushes it as it came (`Store::push_native`,
//! in `shared`): a 16-bit sample is read once and written once, never
//! widened to `f32` and rounded back, and a signed one keeps its bits.

use crate::shared::Store;
use fasttiff_plugin_api::{
    HostContext, ImageInfo, ImageSpec, ImageStream, NativeBuf, Plane, PluginError,
};

mod order;
mod slices;
mod split;
mod split_stack;

pub use order::SliceOrderInvert;
pub use slices::{SliceKeeper, SliceRemover};
pub use split::SplitChannels;
pub use split_stack::SplitStack;

/// An axis planes can be taken along.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Axis {
    Z,
    T,
}

impl Axis {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Axis::Z => "Z (slices)",
            Axis::T => "T (frames)",
        }
    }

    pub(crate) fn depth(self, info: &ImageInfo) -> usize {
        match self {
            Axis::Z => info.slices.max(1),
            Axis::T => info.frames.max(1),
        }
    }
}

/// The axes worth offering, in dialog order.
///
/// Never empty, for the reason `ZProject` gives: an empty dropdown reads as
/// broken, where a selector plus a refusal reads as inapplicable.
pub(crate) fn axes(info: &ImageInfo) -> Vec<Axis> {
    let found: Vec<Axis> = [Axis::Z, Axis::T]
        .into_iter()
        .filter(|a| a.depth(info) > 1)
        .collect();
    if found.is_empty() {
        vec![Axis::Z]
    } else {
        found
    }
}

/// Read the planes of every `(z, t)` pair in `keep`, every channel of each,
/// in `xyczt` order, and push each to `out` as it was read.
///
/// Shared because three of the four tools are "walk the planes and keep some of
/// them": what differs is which. Kept planes go to the host as they are read,
/// so a tool that keeps most of a recording never holds it — `out` is the
/// result the tool began, declared as `store`, the stack's own type, and each
/// plane is the host's before the next is read. One buffer holds every plane
/// on its way through.
///
/// `Ok(false)` means the user cancelled, which is the house convention and is
/// not the same thing as an error. Returning `Err` for it — which this once
/// did — puts the word "cancelled" in the status bar styled as a failure, for
/// something the user asked for.
pub(crate) fn push_planes(
    host: &mut dyn HostContext,
    keep: &[(usize, usize)],
    store: Store,
    out: &mut ImageStream,
) -> Result<bool, PluginError> {
    let info = host.image();
    let channels = info.channels.max(1);
    let mut buf = NativeBuf::new();
    let total = (keep.len() * channels).max(1);
    let mut done = 0usize;
    for &(z, t) in keep {
        for c in 0..channels {
            if !host.progress(done as f32 / total as f32) {
                return Ok(false);
            }
            store.push_native(host, Plane::new(c, z, t), &mut buf, out)?;
            done += 1;
        }
    }
    Ok(true)
}

/// The result of a tool here: the source's frame and calibration, with the
/// axes the tool left, at the source's own width, named for what was done.
pub(crate) fn result_spec(
    host: &dyn HostContext,
    store: Store,
    slices: usize,
    frames: usize,
    suffix: &str,
) -> ImageSpec {
    let info = host.image();
    ImageSpec {
        width: info.width,
        height: info.height,
        channels: info.channels.max(1),
        slices,
        frames,
        pixel_type: store.pixel_type(),
        channel_colors: Vec::new(),
        metadata: Some(host.stack_info().clone()),
        name: format!("{}-{suffix}", host.stack_info().stem()),
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
