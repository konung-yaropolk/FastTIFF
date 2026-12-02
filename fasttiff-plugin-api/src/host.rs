//! The handle a plugin uses to reach the host.

use crate::image::{ImageInfo, Plane, ViewParams};
use crate::meta::StackInfo;
use crate::PluginError;

/// What the host lends a plugin for the duration of one run.
///
/// Pull-based and buffer-filling on purpose. A plugin asks for one plane at a
/// time into a buffer it owns, rather than being handed the stack: a 4 GB
/// stack cannot be copied across a plugin boundary, and lending a borrowed
/// slice of the host's memory map is exactly the thing that stops being sound
/// the moment the plugin is a separate library compiled by a different
/// toolchain. Filling a caller-owned buffer works identically for a built-in
/// plugin, a `.dll` behind a C ABI, and (later) a subprocess writing into
/// shared memory — which is why the shape is this and not `-> &[u16]`.
///
/// The host guarantees, for the whole run:
///   * [`image`](Self::image) and [`view`](Self::view) do not change;
///   * a plane that was in range stays in range;
///   * every `read_*` either writes every sample of the buffer or returns
///     `Err` — never a short read.
///
/// # Reading a plane
///
/// The reads an implementor provides take a slice exactly
/// [`plane_len()`](ImageInfo::plane_len) long, and write into it: nothing is
/// staged in host memory and copied across, and nothing in the buffer is
/// read first, so it needs no clearing between planes. A slice of any other
/// length is refused with nothing written.
///
/// Most plugins call the [`Vec`] forms in [`HostContextExt`] instead —
/// `read_plane_f32(plane, &mut buf)` — which size the buffer to the plane
/// and then read into it. They resize only when the length differs, so a
/// buffer reused from plane to plane is allocated and zeroed once per run.
///
/// # One thread, one call at a time
///
/// Every call on a host — reading a plane, reporting progress, logging,
/// pushing a plane of the result — is made from the thread the run was
/// called on, and one at a time: never two at once, and never from inside
/// another. `&mut self` already says so to a Rust plugin, which cannot share
/// the host between threads without going out of its way to; a plugin that
/// does its work on a pool of threads hands what they made back to the run's
/// own thread to read the next plane or push the last one.
///
/// It is a rule rather than a courtesy because of what is behind the trait.
/// A plugin in a shared library reaches the host through the C table in
/// `fasttiff-plugin-abi`, whose callbacks share one context: reading a plane
/// on one thread while pushing one on another would be two mutable borrows
/// of the same host at once. The app's host refuses a call that arrives while
/// another is still in progress, and the run then fails saying so.
pub trait HostContext {
    /// The stack's shape, in file coordinates.
    fn image(&self) -> ImageInfo;

    /// Whether the frame coordinate addresses the slices of a Z-only source.
    /// Plane reads still use `t`; shape-preserving results can label it as Z.
    fn frame_axis_is_z(&self) -> bool {
        false
    }

    /// The viewer's state when the run started.
    fn view(&self) -> &ViewParams;

    /// Name, calibration, channel names, and the rest of the file's metadata.
    fn stack_info(&self) -> &StackInfo;

    /// Decode one plane as `u16` into `out`, which must be exactly
    /// `image().plane_len()` long.
    ///
    /// 8-bit data is widened (`v << 8 | v`, matching how the viewer treats it),
    /// signed data is offset into unsigned, and 32- or 64-bit data — float or
    /// integer — is rescaled through the channel's contrast window
    /// ([`ChannelView`](crate::ChannelView), in the file's units). A plugin
    /// that needs the untouched values should use
    /// [`read_plane_f32_into`](Self::read_plane_f32_into).
    ///
    /// `Ok` means every sample of `out` was written. A slice of the wrong
    /// length is an `Err` with nothing written; after any other `Err`, what
    /// `out` holds is unspecified. What it held before is never read.
    fn read_plane_u16_into(&mut self, plane: Plane, out: &mut [u16]) -> Result<(), PluginError>;

    /// Decode one plane as `f32`, in the file's own units — no windowing, no
    /// rescaling — into `out`, which must be exactly `image().plane_len()`
    /// long. This is the one to process with.
    ///
    /// Written and refused as [`read_plane_u16_into`](Self::read_plane_u16_into)
    /// is.
    fn read_plane_f32_into(&mut self, plane: Plane, out: &mut [f32]) -> Result<(), PluginError>;

    /// How long a buffer a read of `plane` takes — `image().plane_len()` —
    /// or why the plane cannot be read, said before anything is allocated
    /// for it.
    ///
    /// What the [`Vec`] reads in [`HostContextExt`] ask before they grow a
    /// buffer. A host that can tell from the file that a plane cannot be
    /// decoded — a header claiming more pixels than the file holds bytes for,
    /// which is what a damaged or hostile file looks like — refuses here, so
    /// a plugin is not made to allocate and zero a buffer of the size the
    /// header claims only for the read to refuse it.
    ///
    /// Provided: a host that cannot tell answers `image().plane_len()`, which
    /// is the length every read takes anyway, and leaves the refusal to the
    /// read. A plugin across the C table is one of those: the table has no
    /// call to ask this through, so `fasttiff-plugin`'s host keeps the
    /// default.
    fn plane_len(&self, plane: Plane) -> Result<usize, PluginError> {
        let _ = plane;
        Ok(self.image().plane_len())
    }

    /// Report progress, `0.0..=1.0`.
    ///
    /// Returns `false` when the user has asked to cancel; a well-behaved plugin
    /// stops and returns [`crate::Outcome::Cancelled`]. A plugin that ignores it
    /// is not a correctness problem — the host discards the result of a
    /// cancelled run — but it does leave a core busy until it finishes.
    ///
    /// # This is the whole asynchrony contract
    ///
    /// Plugins run on a worker thread, and this one method is all a plugin has
    /// to do about that. There is no status to poll, nothing to register, and
    /// no second entry point: call it as the work goes and the window draws a
    /// bar with your progress on it; do not call it and the window draws an
    /// animated bar that says your plugin's name. Both are correct. A short
    /// plugin should not bother.
    ///
    /// Call it often enough that stopping feels immediate — the return value is
    /// only read when it is called, so a plugin that reports once per minute
    /// takes a minute to stop.
    fn progress(&mut self, fraction: f32) -> bool;

    /// The regions the user has drawn on the picture.
    ///
    /// Empty until a plot has asked for a selection tool and something has been
    /// drawn with it — and empty is not "no answer", it is **the whole frame**:
    /// that is the question the plugin was asked before anything was selected.
    ///
    /// Provided rather than required, so no existing host or plugin has to know
    /// this exists. A host that offers no tool answers with nothing, which is
    /// the correct answer for it.
    fn selection(&self) -> crate::plot::Selection<'_> {
        &[]
    }

    /// The values the dialog is holding right now.
    ///
    /// Empty everywhere except inside [`crate::Plugin::params`], and that is
    /// the whole point of it: a plugin declaring its dialog can look at what
    /// has been chosen so far and declare a *different* dialog. A
    /// deconvolution offering nine algorithms has a dozen parameters between
    /// them and two or three belonging to any one of them; without this it
    /// must show all twelve and leave the user to work out which nine are
    /// being ignored.
    ///
    /// The host asks again whenever a value changes, so a plugin reading this
    /// gets a dialog that follows the choice. Values for controls that are no
    /// longer declared are kept rather than discarded, so going back to a
    /// method restores what was set for it.
    ///
    /// Provided rather than required: a host that does not re-ask answers
    /// with nothing, and a plugin that ignores it declares the same dialog
    /// every time, which is what every plugin did before this existed.
    fn pending_params(&self) -> &crate::params::Params {
        &crate::params::NO_PARAMS
    }

    /// Whether an animation this plugin started is playing on the 3D view, or
    /// being rendered to a file, right now.
    ///
    /// Only this plugin's: another plugin's animation is none of its business,
    /// and a Stop button offered for it would stop something the user did not
    /// start here. Read in [`crate::Plugin::params`] it is what lets a dialog
    /// offer Play or Stop; the host asks for the dialog again whenever this
    /// changes — when the animation starts, ends, or is stopped because the
    /// user took the view back.
    ///
    /// Provided rather than required: a host that cannot animate answers
    /// `false`, which is the truth for it.
    fn animating(&self) -> bool {
        false
    }

    /// A line for the host to show the user. Not an error; use the returned
    /// `Err` for that.
    fn log(&mut self, message: &str);

    /// Whether this host takes a result plane by plane, during the run —
    /// what [`begin_image`](Self::begin_image) and
    /// [`push_plane`](Self::push_plane) are for.
    ///
    /// A plugin does not ask this itself: [`ImageStream`](crate::ImageStream)
    /// does, and keeps the planes for a host that answers `false`. Provided
    /// rather than required, and `false`, so a host that has never heard of
    /// streaming — a test harness, an older embedding — is still a correct
    /// host, taking every result whole as it always did.
    fn streams_results(&self) -> bool {
        false
    }

    /// Declare the result about to be pushed. Once per run, before the first
    /// [`push_plane`](Self::push_plane).
    ///
    /// Plugins call this through [`ImageStream::begin`](crate::ImageStream::begin),
    /// which checks the declaration first and asks only a host that
    /// [streams results](Self::streams_results).
    fn begin_image(&mut self, _spec: &crate::ImageSpec) -> Result<(), PluginError> {
        Err(PluginError::unsupported(
            "this host takes a result only whole, not plane by plane",
        ))
    }

    /// One plane of the result [`begin_image`](Self::begin_image) declared,
    /// in `xyczt` order. The host has finished with `plane` when this returns.
    fn push_plane(&mut self, _plane: crate::PlaneRef<'_>) -> Result<(), PluginError> {
        Err(PluginError::unsupported(
            "this host takes a result only whole, not plane by plane",
        ))
    }

    /// Restate the description of the result being streamed — its colours,
    /// its metadata and the channel names in it — at any point after
    /// [`begin_image`](Self::begin_image) and before the run returns, planes
    /// pushed or not. The shape and the name are `begin_image`'s, and a
    /// `spec` that changes them is refused.
    ///
    /// Plugins call this through
    /// [`ImageStream::describe`](crate::ImageStream::describe). A host writes
    /// a result's description when it finishes the result, so what is said
    /// last is what the result says.
    fn describe_image(&mut self, _spec: &crate::ImageSpec) -> Result<(), PluginError> {
        Err(PluginError::unsupported(
            "this host takes a result only whole, not plane by plane",
        ))
    }

    /// Give the streamed result explicit display tables. A multi-document
    /// result uses this to carry one source channel's exact LUT into its own
    /// output file. Ordinary results inherit the view's tables and never call
    /// it.
    fn set_result_luts(&mut self, _luts: Vec<crate::Lut>) -> Result<(), PluginError> {
        Err(PluginError::unsupported(
            "this host cannot set lookup tables on a streamed result",
        ))
    }

    /// Close the current streamed image so the next `begin_image` starts a
    /// second document. This is only used by [`Outcome::NewDocuments`](crate::Outcome::NewDocuments).
    fn finish_document(&mut self) -> Result<(), PluginError> {
        Err(PluginError::unsupported(
            "this host cannot stream more than one result document",
        ))
    }
}

/// Convenience helpers, available on every `HostContext` and not part of what
/// an implementor has to provide.
///
/// The plane reads here are the ones most plugins call: they take a [`Vec`]
/// and size it to the plane, so a plugin need not know the plane's length
/// before its first read. Each resizes only when the length differs — a
/// buffer reused from plane to plane is allocated and zero-filled once per
/// run, not once per plane — and then reads into it through the host's own
/// slice read, so the host writes straight into the plugin's memory. A
/// buffer that has to grow is grown to what the host's
/// [`plane_len`](HostContext::plane_len) says, after it has had the chance to
/// refuse the plane, and fallibly: a plane too large to allocate is an `Err`.
pub trait HostContextExt: HostContext {
    /// Decode one plane as `u16` into `out`, resized to `image().plane_len()`
    /// if it is not that already. See
    /// [`read_plane_u16_into`](HostContext::read_plane_u16_into) for what the
    /// values are.
    fn read_plane_u16(&mut self, plane: Plane, out: &mut Vec<u16>) -> Result<(), PluginError> {
        fit(self, plane, out)?;
        self.read_plane_u16_into(plane, out)
    }

    /// Decode one plane as `f32`, in the file's own units, into `out`,
    /// resized to `image().plane_len()` if it is not that already. This is the
    /// one to process with; see
    /// [`read_plane_f32_into`](HostContext::read_plane_f32_into).
    fn read_plane_f32(&mut self, plane: Plane, out: &mut Vec<f32>) -> Result<(), PluginError> {
        fit(self, plane, out)?;
        self.read_plane_f32_into(plane, out)
    }

    /// Read the plane the viewer is currently showing for display channel 0 —
    /// the common case for a filter that just wants "the frame on screen".
    fn read_current_plane_f32(&mut self, out: &mut Vec<f32>) -> Result<(), PluginError> {
        let t = self.view().frame_index;
        self.read_plane_f32(Plane::new(0, 0, t), out)
    }

    /// Every plane of one timepoint, in `xyczt` order: the channels of slice
    /// 0, then those of slice 1, and so on.
    ///
    /// `out` keeps its buffers from one call to the next — it is resized to
    /// the timepoint's plane count and each buffer read into as
    /// [`read_plane_f32`](Self::read_plane_f32) does — so a plugin walking
    /// the timepoints allocates once. After an `Err`, what it holds is
    /// unspecified.
    fn read_timepoint_f32(&mut self, t: usize, out: &mut Vec<Vec<f32>>) -> Result<(), PluginError> {
        let info = self.image();
        let (slices, channels) = (info.slices.max(1), info.channels.max(1));
        out.resize_with(slices * channels, Vec::new);
        for (i, buf) in out.iter_mut().enumerate() {
            self.read_plane_f32(Plane::new(i % channels, i / channels, t), buf)?;
        }
        Ok(())
    }

    /// Start a result that is handed over plane by plane:
    /// [`ImageStream::begin`](crate::ImageStream::begin) on this host.
    fn stream_image(&mut self, spec: crate::ImageSpec) -> Result<crate::ImageStream, PluginError> {
        crate::ImageStream::begin(self, spec)
    }
}

impl<T: HostContext + ?Sized> HostContextExt for T {}

/// Make `out` the length a read of `plane` takes, keeping what it holds.
///
/// A buffer one plane long already is left alone, which is what makes a
/// reused one free. Any other is sized by the host's
/// [`plane_len`](HostContext::plane_len), so a plane the host can tell is
/// unreadable is refused before it is allocated; and grown fallibly, so a
/// length no allocation can hold — a header's claim the host could not check
/// — is an `Err` rather than the end of the process. The read that follows
/// writes every sample, so only a buffer that grows is zero-filled, and only
/// in the part that is new.
fn fit<H, T>(host: &H, plane: Plane, out: &mut Vec<T>) -> Result<(), PluginError>
where
    H: HostContext + ?Sized,
    T: Copy + Default,
{
    if out.len() == host.image().plane_len() {
        return Ok(());
    }
    let n = host.plane_len(plane)?;
    if let Some(more) = n.checked_sub(out.len()) {
        out.try_reserve_exact(more).map_err(|_| {
            PluginError::failed(format!(
                "a plane of {n} samples is more than this process can allocate"
            ))
        })?;
    }
    out.resize(n, T::default());
    Ok(())
}

#[cfg(test)]
#[path = "host_tests.rs"]
mod tests;
