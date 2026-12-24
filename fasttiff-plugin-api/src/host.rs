//! The handle a plugin uses to reach the host.

use crate::image::{ImageInfo, PixelType, Plane, ViewParams};
use crate::meta::StackInfo;
use crate::{PlaneData, PlaneRef, PluginError};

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
/// Those give every stack in one type: float in the file's units — `f32`, or
/// `f64`, which holds every 32-bit integer and every double exactly — or the
/// display's `u16`. A plugin that keeps the samples as they are — copies
/// planes, crops them, drops some — reads
/// [`read_plane_native`](Self::read_plane_native) instead, the plane in the
/// stack's own type, and pushes it back out unchanged.
///
/// # Reading part of a plane
///
/// A plugin measuring a region reads just the region's box:
/// [`read_region_f32_into`](Self::read_region_f32_into),
/// [`read_region_f64_into`](Self::read_region_f64_into) and
/// [`read_region_native`](Self::read_region_native), and their `Vec` forms
/// in [`HostContextExt`], take a box `(x, y, width, height)` and give its
/// samples row by row. A host reading a file decodes only the strips or
/// tiles under the box, so a trace of a small region through a thousand
/// large planes costs about the region a thousand times, not the planes.
/// The box for a selection is [`RowSpans::bounds`](crate::RowSpans::bounds).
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
    /// signed data is offset into unsigned, and the data of an
    /// [`F32`](crate::PixelType::F32) plane — 32- or 64-bit, float or integer,
    /// and 16-bit floats — is rescaled through the channel's contrast window
    /// ([`ChannelView`](crate::ChannelView)) onto `0..=65535`, the window's low
    /// end to 0 and its high end to 65535, clamped outside it: the plane as it
    /// is drawn, from its values, however narrow the window. A channel with no
    /// window is rescaled through its plane's own range. A plugin that needs
    /// the untouched values should use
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

    /// Decode one plane as `f64`, in the file's own units, into `out`, which
    /// must be exactly `image().plane_len()` long: the values
    /// [`read_plane_f32_into`](Self::read_plane_f32_into) gives, without its
    /// rounding. Every integer of 32 bits or fewer and every double arrives
    /// exactly, where `f32` holds integers exactly only to 2^24 — 16_777_217
    /// reads as 16_777_216.0 — and a double to about seven digits; 64-bit
    /// integers past 2^53 are rounded to the nearest double.
    ///
    /// Written and refused as [`read_plane_u16_into`](Self::read_plane_u16_into)
    /// is.
    ///
    /// Provided, and **lossy**: the plane read as `f32`, into a buffer made
    /// for the call, and widened, which gives `f32`'s values in `f64`s, no
    /// more exact than they were. That is right for a test host whose planes
    /// are `f32` already; a host holding wider samples overrides it and
    /// reads them exactly, as FastTIFF's does. Across the C table,
    /// `fasttiff-plugin`'s host asks the host for them, and widens the `f32`
    /// read when the host is too old to answer.
    fn read_plane_f64_into(&mut self, plane: Plane, out: &mut [f64]) -> Result<(), PluginError> {
        let image = self.image();
        fits_len(&image, plane, out.len())?;
        let mut values = Vec::new();
        grow(&mut values, image.plane_len())?;
        self.read_plane_f32_into(plane, &mut values)?;
        for (o, &v) in out.iter_mut().zip(&values) {
            *o = f64::from(v);
        }
        Ok(())
    }

    /// Decode one plane in the stack's own sample type —
    /// [`image().pixel_type`](ImageInfo::pixel_type) — into `out`, which must
    /// be the lane that type travels in ([`NativeMut::holds`]) and exactly
    /// `image().plane_len()` long.
    ///
    /// The values are the file's own, the ones
    /// [`read_plane_f64_into`](Self::read_plane_f64_into) gives, held in the
    /// type itself, with nothing rescaled or windowed: a signed sample as its
    /// bits in the unsigned lane of its width, `U16` or `U32`, as
    /// [`PlaneRef`] carries it, and a narrower sample the type holds as its
    /// value — FastTIFF reports signed 8-bit stacks as `I16`, so theirs
    /// arrive sign-extended. A value the type cannot hold, as in a frame
    /// stored in another sign or format than the reported type, arrives as
    /// the file's value narrowed ([`NativeMut::narrow_from`],
    /// [`NativeMut::narrow_from_f64`]): rounded and clamped. So a plugin that
    /// moves samples rather than computing with them — a crop, a subset of
    /// the slices, a split — pushes what it read as it is, at the width it
    /// was read, where reading float and narrowing back would move every
    /// sample three times. Most call
    /// [`read_plane_native_buf`](HostContextExt::read_plane_native_buf),
    /// which picks the lane and sizes it, or, to compute in the type,
    /// [`read_plane_native_vec`](HostContextExt::read_plane_native_vec).
    ///
    /// Written and refused as [`read_plane_u16_into`](Self::read_plane_u16_into)
    /// is; a buffer in another lane than the stack's type is refused as well,
    /// with nothing written.
    ///
    /// Provided: the plane read in the file's units into a buffer made for
    /// the call, then narrowed — the 8- and 16-bit lanes and `F32` from the
    /// `f32` read ([`NativeMut::narrow_from`]), the wide lanes from the `f64`
    /// one ([`NativeMut::narrow_from_f64`]) — which for the stack's own type
    /// gives the same values, as exactly as those reads give them. That is
    /// right for a test host, but it allocates a plane on every call, so a
    /// host that serves real runs overrides it. One that holds the samples
    /// in their own type writes them straight in, as FastTIFF's does; across
    /// the C table, `fasttiff-plugin`'s host asks the host for them, and
    /// narrows into a buffer it keeps for the run when the host is too old
    /// to answer.
    fn read_plane_native(
        &mut self,
        plane: Plane,
        mut out: NativeMut<'_>,
    ) -> Result<(), PluginError> {
        let image = self.image();
        out.fits(&image, plane)?;
        if out.is_wide() {
            let mut values = Vec::new();
            grow(&mut values, image.plane_len())?;
            self.read_plane_f64_into(plane, &mut values)?;
            return out.narrow_from_f64(image.pixel_type, &values);
        }
        let mut values = Vec::new();
        grow(&mut values, image.plane_len())?;
        self.read_plane_f32_into(plane, &mut values)?;
        out.narrow_from(image.pixel_type, &values)
    }

    /// Decode a box of one plane as `f32`, in the file's own units, into
    /// `out`: the box `region`, `(x, y, width, height)` — its top-left pixel
    /// and its extent — row by row, the values
    /// [`read_plane_f32_into`](Self::read_plane_f32_into) gives at those
    /// pixels. `out` must be exactly `width * height` long.
    ///
    /// For measuring part of a plane: a host reading a file decodes only the
    /// strips or tiles covering the box, so the read costs about the region
    /// rather than the plane — FastTIFF's does, across the C table too. The
    /// box to read for a selection is the tight box of the pixels it covers,
    /// [`RowSpans::bounds`](crate::RowSpans::bounds), and
    /// [`RegionStats::add_box`](crate::RegionStats::add_box) measures what
    /// comes back.
    ///
    /// The box must have a pixel and lie in the plane
    /// ([`ImageInfo::region_len`]): one that does not is
    /// [`PluginError::OutOfRange`], as a plane outside the stack is, with
    /// nothing written. Otherwise written and refused as
    /// [`read_plane_u16_into`](Self::read_plane_u16_into) is, with the box's
    /// samples in place of the plane's.
    ///
    /// Provided: the whole plane read into a buffer made for the call, and
    /// the box copied out of it — the same values, at the cost of the plane
    /// and of an allocation per call. That is right for a test host; a host
    /// that serves real runs overrides it, as FastTIFF's does. Across the C
    /// table, `fasttiff-plugin`'s host asks the host for the box, and on a
    /// host too old to answer reads the plane into a buffer it keeps for the
    /// run.
    fn read_region_f32_into(
        &mut self,
        plane: Plane,
        region: (u32, u32, u32, u32),
        out: &mut [f32],
    ) -> Result<(), PluginError> {
        let image = self.image();
        image.fits_region(plane, region, out.len())?;
        let mut whole = Vec::new();
        fit(self, plane, &mut whole)?;
        self.read_plane_f32_into(plane, &mut whole)?;
        image.copy_region(&whole, region, out)
    }

    /// As [`read_region_f32_into`](Self::read_region_f32_into), as `f64`: the
    /// values [`read_plane_f64_into`](Self::read_plane_f64_into) gives, exact
    /// for every integer of 32 bits or fewer and every double.
    ///
    /// Provided as that one is, from the whole plane's `f64` read.
    fn read_region_f64_into(
        &mut self,
        plane: Plane,
        region: (u32, u32, u32, u32),
        out: &mut [f64],
    ) -> Result<(), PluginError> {
        let image = self.image();
        image.fits_region(plane, region, out.len())?;
        let mut whole = Vec::new();
        fit(self, plane, &mut whole)?;
        self.read_plane_f64_into(plane, &mut whole)?;
        image.copy_region(&whole, region, out)
    }

    /// As [`read_region_f32_into`](Self::read_region_f32_into), in the
    /// stack's own sample type: the samples
    /// [`read_plane_native`](Self::read_plane_native) gives at those pixels,
    /// into `out`, which must be the lane that type travels in and exactly
    /// the box's `width * height` long. A buffer in another lane is refused
    /// with nothing written, as a box outside the plane is.
    ///
    /// What measures a region in the samples' own type, with no conversion:
    /// read with [`read_region_native_vec`](HostContextExt::read_region_native_vec)
    /// and add to a [`RegionStats`](crate::RegionStats) of that type.
    ///
    /// Provided as that one is, from the whole plane's native read.
    fn read_region_native(
        &mut self,
        plane: Plane,
        region: (u32, u32, u32, u32),
        out: NativeMut<'_>,
    ) -> Result<(), PluginError> {
        /// `plane` read whole into a buffer made for the call, in `T`'s lane,
        /// and the box copied out into `out`.
        fn cut<H: HostContext + ?Sized, T: Lane>(
            host: &mut H,
            plane: Plane,
            region: (u32, u32, u32, u32),
            out: &mut [T],
        ) -> Result<(), PluginError> {
            let image = host.image();
            let mut whole: Vec<T> = Vec::new();
            fit(host, plane, &mut whole)?;
            host.read_plane_native(plane, T::native(&mut whole))?;
            image.copy_region(&whole, region, out)
        }
        out.fits_region(&self.image(), plane, region)?;
        match out {
            NativeMut::U8(o) => cut(self, plane, region, o),
            NativeMut::U16(o) => cut(self, plane, region, o),
            NativeMut::F32(o) => cut(self, plane, region, o),
            NativeMut::U32(o) => cut(self, plane, region, o),
            NativeMut::F64(o) => cut(self, plane, region, o),
        }
    }

    /// How long a buffer a read of `plane` takes — `image().plane_len()` —
    /// or why the plane cannot be read, said before anything is allocated
    /// for it.
    ///
    /// What the [`Vec`] reads in [`HostContextExt`] ask before they grow a
    /// buffer. A host that can tell from the file that a plane cannot be
    /// decoded — a header claiming more pixels than the file holds bytes for,
    /// which is what a damaged or hostile file looks like — refuses here, so
    /// a plugin is not made to allocate and zero a buffer of the size the
    /// header claims only for the read to refuse it. FastTIFF's host does;
    /// across the C table, `fasttiff-plugin`'s host asks it through
    /// `FtHost::check_plane`.
    ///
    /// Provided: a plane outside the stack is [`PluginError::OutOfRange`],
    /// which `image()` alone can tell; any other is `image().plane_len()`,
    /// the length every read takes anyway, with whether the file holds it
    /// left to the read.
    fn check_plane(&self, plane: Plane) -> Result<usize, PluginError> {
        let image = self.image();
        if !image.contains(plane.c, plane.z, plane.t) {
            return Err(PluginError::OutOfRange(format!(
                "plane (c{}, z{}, t{})",
                plane.c, plane.z, plane.t
            )));
        }
        Ok(image.plane_len())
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
/// [`check_plane`](HostContext::check_plane) says, after it has had the chance
/// to refuse the plane, and fallibly: a plane too large to allocate is an
/// `Err`.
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

    /// Decode one plane as `f64`, in the file's own units, into `out`,
    /// resized to `image().plane_len()` if it is not that already: the exact
    /// values of 32-bit integers and doubles; see
    /// [`read_plane_f64_into`](HostContext::read_plane_f64_into).
    fn read_plane_f64(&mut self, plane: Plane, out: &mut Vec<f64>) -> Result<(), PluginError> {
        fit(self, plane, out)?;
        self.read_plane_f64_into(plane, out)
    }

    /// Decode one plane in the stack's own sample type into the buffer of
    /// `buf` that type travels in — sized to the plane if it is not that
    /// already, as [`read_plane_f32`](Self::read_plane_f32) sizes its own —
    /// and lend it back as the plane to push. See
    /// [`read_plane_native`](HostContext::read_plane_native) for what the
    /// values are.
    ///
    /// What a tool that keeps planes as they are reads with: a result
    /// declared with the stack's own `pixel_type` takes the returned plane
    /// unchanged, so each sample is read once and pushed once, at its own
    /// width. `buf` is kept for the run, so its buffer is allocated once.
    fn read_plane_native_buf<'b>(
        &mut self,
        plane: Plane,
        buf: &'b mut NativeBuf,
    ) -> Result<PlaneRef<'b>, PluginError> {
        /// `plane` into `out`, lent back as the plane to push.
        fn lend<'b, H: HostContext + ?Sized, T: Lane>(
            host: &mut H,
            plane: Plane,
            out: &'b mut Vec<T>,
        ) -> Result<PlaneRef<'b>, PluginError> {
            host.read_plane_native_vec(plane, out)?;
            Ok(T::plane_ref(out))
        }
        match self.image().pixel_type {
            PixelType::U8 => lend(self, plane, &mut buf.u8),
            PixelType::U16 | PixelType::I16 => lend(self, plane, &mut buf.u16),
            PixelType::F32 => lend(self, plane, &mut buf.f32),
            PixelType::U32 | PixelType::I32 => lend(self, plane, &mut buf.u32),
            PixelType::F64 => lend(self, plane, &mut buf.f64),
        }
    }

    /// Decode one plane in the stack's own sample type into `out`, a `Vec`
    /// of the lane that type travels in — sized to the plane if it is not
    /// that already, as [`read_plane_f32`](Self::read_plane_f32) sizes its
    /// own. See [`read_plane_native`](HostContext::read_plane_native) for
    /// what the values are, and [`Lane`] for which `T` each type takes.
    ///
    /// What a tool that computes in the sample type itself reads with — a
    /// maximum taken in `u16`, an inversion of `i32` — where
    /// [`read_plane_native_buf`](Self::read_plane_native_buf) only lends
    /// the plane out to be pushed. Match on `image().pixel_type` once, and
    /// run a loop generic over `T` in each arm:
    ///
    /// ```
    /// # use fasttiff_plugin_api::*;
    /// /// The brightest sample of `plane`, in a stack of `T`'s lane.
    /// fn brightest<T: Lane + Ord>(
    ///     host: &mut dyn HostContext,
    ///     plane: Plane,
    /// ) -> Result<Option<T>, PluginError> {
    ///     let mut buf: Vec<T> = Vec::new(); // kept for the run, in a real one
    ///     host.read_plane_native_vec(plane, &mut buf)?;
    ///     Ok(buf.iter().copied().max())
    /// }
    /// ```
    ///
    /// A `T` that is not the lane of `image().pixel_type` is refused before
    /// `out` is grown, with nothing written.
    fn read_plane_native_vec<T: Lane>(
        &mut self,
        plane: Plane,
        out: &mut Vec<T>,
    ) -> Result<(), PluginError> {
        let image = self.image();
        if !T::native(&mut []).holds(image.pixel_type) {
            // The refusal `read_plane_native` would give, which names the
            // lane, without a plane allocated for it first.
            return T::native(out).fits(&image, plane);
        }
        fit(self, plane, out)?;
        self.read_plane_native(plane, T::native(out))
    }

    /// Decode the box `region`, `(x, y, width, height)`, of one plane as
    /// `f32` into `out`, resized to the box's `width * height` if it is not
    /// that already. See
    /// [`read_region_f32_into`](HostContext::read_region_f32_into) for what
    /// the values are and what a host decodes for them.
    ///
    /// A box outside the plane is refused before `out` is grown, and so is
    /// a plane the host's [`check_plane`](HostContext::check_plane) says
    /// cannot be read.
    fn read_region_f32(
        &mut self,
        plane: Plane,
        region: (u32, u32, u32, u32),
        out: &mut Vec<f32>,
    ) -> Result<(), PluginError> {
        fit_region(self, plane, region, out)?;
        self.read_region_f32_into(plane, region, out)
    }

    /// As [`read_region_f32`](Self::read_region_f32), as `f64`; see
    /// [`read_region_f64_into`](HostContext::read_region_f64_into).
    fn read_region_f64(
        &mut self,
        plane: Plane,
        region: (u32, u32, u32, u32),
        out: &mut Vec<f64>,
    ) -> Result<(), PluginError> {
        fit_region(self, plane, region, out)?;
        self.read_region_f64_into(plane, region, out)
    }

    /// Decode the box `region` of one plane in the stack's own sample type
    /// into `out`, a `Vec` of the lane that type travels in, resized to the
    /// box if it is not that already: what
    /// [`read_plane_native_vec`](Self::read_plane_native_vec) is to the
    /// plane. See [`read_region_native`](HostContext::read_region_native).
    ///
    /// A `T` that is not the lane of `image().pixel_type` is refused before
    /// `out` is grown, with nothing written, as a box outside the plane is.
    fn read_region_native_vec<T: Lane>(
        &mut self,
        plane: Plane,
        region: (u32, u32, u32, u32),
        out: &mut Vec<T>,
    ) -> Result<(), PluginError> {
        let image = self.image();
        if !T::native(&mut []).holds(image.pixel_type) {
            // The refusal `read_region_native` would give, which names the
            // lane, without a buffer grown for it first.
            return T::native(out).fits_region(&image, plane, region);
        }
        fit_region(self, plane, region, out)?;
        self.read_region_native(plane, region, T::native(out))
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
/// [`check_plane`](HostContext::check_plane), so a plane the host can tell is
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
    grow(out, host.check_plane(plane)?)
}

/// `Ok` when a slice `len` long is one plane of `image`; the error names
/// `plane`. What a provided read checks before it allocates or writes.
fn fits_len(image: &ImageInfo, plane: Plane, len: usize) -> Result<(), PluginError> {
    let n = image.plane_len();
    if len == n {
        return Ok(());
    }
    Err(PluginError::failed(format!(
        "a buffer of {len} samples cannot hold plane (c{}, z{}, t{}), which has {n}",
        plane.c, plane.z, plane.t
    )))
}

/// Make `out` the length a region read of `region` in `plane` takes. As
/// [`fit`]: a buffer that length already is left alone; any other is grown
/// only once the box is known to be in the plane and the host's
/// [`check_plane`](HostContext::check_plane) has not refused the plane.
fn fit_region<H, T>(
    host: &H,
    plane: Plane,
    region: (u32, u32, u32, u32),
    out: &mut Vec<T>,
) -> Result<(), PluginError>
where
    H: HostContext + ?Sized,
    T: Copy + Default,
{
    let n = host.image().region_samples(plane, region)?;
    if out.len() == n {
        return Ok(());
    }
    host.check_plane(plane)?;
    grow(out, n)
}

/// Make `out` `n` long, keeping what it holds: grown fallibly, zero-filled
/// only in the part that is new; or cut short.
fn grow<T: Copy + Default>(out: &mut Vec<T>, n: usize) -> Result<(), PluginError> {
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

/// One plane's worth of memory in the lane a stack's sample type travels in:
/// what [`HostContext::read_plane_native`] writes a plane into.
///
/// The lanes of [`PlaneRef`], and its rule for signed samples: a
/// [`PixelType::I16`] stack's samples travel in `U16` as their bits
/// (`v as u16`), and a [`PixelType::I32`] stack's in `U32` (`v as u32`), the
/// stack's type saying what they mean. So a plane read into one is pushed
/// back out as it is.
#[derive(Debug)]
pub enum NativeMut<'a> {
    U8(&'a mut [u8]),
    U16(&'a mut [u16]),
    F32(&'a mut [f32]),
    U32(&'a mut [u32]),
    F64(&'a mut [f64]),
}

impl NativeMut<'_> {
    /// Samples it holds.
    pub fn len(&self) -> usize {
        self.as_plane_ref().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether this is the lane `pixel_type`'s samples travel in: `U16` for
    /// both 16-bit integer types, `U32` for both 32-bit ones.
    pub fn holds(&self, pixel_type: PixelType) -> bool {
        self.as_plane_ref().carries(pixel_type)
    }

    /// The samples, borrowed as the plane a result is pushed as.
    pub fn as_plane_ref(&self) -> PlaneRef<'_> {
        match self {
            NativeMut::U8(s) => PlaneRef::U8(s),
            NativeMut::U16(s) => PlaneRef::U16(s),
            NativeMut::F32(s) => PlaneRef::F32(s),
            NativeMut::U32(s) => PlaneRef::U32(s),
            NativeMut::F64(s) => PlaneRef::F64(s),
        }
    }

    /// Whether this is one of the lanes `f32` cannot hold every value of —
    /// `U32` and `F64` — which the provided reads fill from the `f64` read.
    pub fn is_wide(&self) -> bool {
        matches!(self, NativeMut::U32(_) | NativeMut::F64(_))
    }

    /// `Ok` when a plane of `image` can be read into this: the lane of its
    /// type, exactly one plane long. The error names `plane` and says which
    /// it is not. What a host checks before it writes anything.
    pub fn fits(&self, image: &ImageInfo, plane: Plane) -> Result<(), PluginError> {
        let at = || format!("plane (c{}, z{}, t{})", plane.c, plane.z, plane.t);
        if !self.holds(image.pixel_type) {
            return Err(PluginError::failed(format!(
                "a {} buffer cannot hold {}, whose samples are {:?}",
                self.lane(),
                at(),
                image.pixel_type
            )));
        }
        let (len, n) = (self.len(), image.plane_len());
        if len != n {
            return Err(PluginError::failed(format!(
                "a buffer of {len} samples cannot hold {}, which has {n}",
                at()
            )));
        }
        Ok(())
    }

    /// `Ok` when the box `region`, `(x, y, width, height)`, of a plane of
    /// `image` can be read into this: the lane of its type, a box with a
    /// pixel inside the plane ([`ImageInfo::region_len`]; one outside is
    /// [`PluginError::OutOfRange`]), and exactly the box's samples long.
    /// What a host checks before a region read writes anything.
    pub fn fits_region(
        &self,
        image: &ImageInfo,
        plane: Plane,
        region: (u32, u32, u32, u32),
    ) -> Result<(), PluginError> {
        if !self.holds(image.pixel_type) {
            return Err(PluginError::failed(format!(
                "a {} buffer cannot hold a box of plane (c{}, z{}, t{}), whose samples are {:?}",
                self.lane(),
                plane.c,
                plane.z,
                plane.t,
                image.pixel_type
            )));
        }
        image.fits_region(plane, region, self.len()).map(drop)
    }

    /// Store `values` here as `pixel_type`'s samples: each rounded to the
    /// nearest whole sample and clamped into the type's range — `NaN` as the
    /// bottom of it — a signed one as its bits, a float one as it is.
    ///
    /// The one narrowing, so that a value read as `f32` and stored in its own
    /// type comes back the same whoever narrows it: for a plane of that type
    /// it is exact, every sample a whole number in range. `NaN` goes to the
    /// bottom rather than to zero, which for a signed type is mid-grey rather
    /// than nothing. Into a wide lane each value is widened to `f64` first,
    /// exactly, and stored as [`narrow_from_f64`](Self::narrow_from_f64)
    /// stores it.
    ///
    /// Refused with nothing written when this is not `pixel_type`'s lane, or
    /// `values` is not as long as this.
    pub fn narrow_from(
        &mut self,
        pixel_type: PixelType,
        values: &[f32],
    ) -> Result<(), PluginError> {
        self.check_narrowing(pixel_type, values.len())?;
        match (self, pixel_type) {
            (NativeMut::U8(out), _) => {
                for (o, &v) in out.iter_mut().zip(values) {
                    *o = whole(v, 0.0, 255.0) as u8;
                }
            }
            (NativeMut::U16(out), PixelType::I16) => {
                for (o, &v) in out.iter_mut().zip(values) {
                    *o = whole(v, -32768.0, 32767.0) as i16 as u16;
                }
            }
            (NativeMut::U16(out), _) => {
                for (o, &v) in out.iter_mut().zip(values) {
                    *o = whole(v, 0.0, 65535.0) as u16;
                }
            }
            (NativeMut::F32(out), _) => out.copy_from_slice(values),
            (NativeMut::U32(out), PixelType::I32) => {
                for (o, &v) in out.iter_mut().zip(values) {
                    *o = whole64(f64::from(v), I32_LO, I32_HI) as i32 as u32;
                }
            }
            (NativeMut::U32(out), _) => {
                for (o, &v) in out.iter_mut().zip(values) {
                    *o = whole64(f64::from(v), 0.0, U32_HI) as u32;
                }
            }
            (NativeMut::F64(out), _) => {
                for (o, &v) in out.iter_mut().zip(values) {
                    *o = f64::from(v);
                }
            }
        }
        Ok(())
    }

    /// Store `values` here as `pixel_type`'s samples, by the rule of
    /// [`narrow_from`](Self::narrow_from): each rounded to the nearest whole
    /// sample, half away from zero, and clamped into the type's range, `NaN`
    /// as the bottom of it; a signed one as its bits; into `F32` rounded to
    /// the nearest `f32`, into `F64` as it is.
    ///
    /// Exact for every value a 32-bit integer type holds — `i32::MIN`,
    /// `u32::MAX` and everything between arrive as themselves — where an
    /// `f32` holds integers exactly only to 2^24. So a value read through
    /// [`read_plane_f64_into`](HostContext::read_plane_f64_into) and stored
    /// in its own type comes back as it was, whoever stores it. An `f32`
    /// value narrows to what [`narrow_from`](Self::narrow_from) gives it.
    ///
    /// Refused with nothing written when this is not `pixel_type`'s lane, or
    /// `values` is not as long as this.
    pub fn narrow_from_f64(
        &mut self,
        pixel_type: PixelType,
        values: &[f64],
    ) -> Result<(), PluginError> {
        self.check_narrowing(pixel_type, values.len())?;
        match (self, pixel_type) {
            (NativeMut::U8(out), _) => {
                for (o, &v) in out.iter_mut().zip(values) {
                    *o = whole64(v, 0.0, 255.0) as u8;
                }
            }
            (NativeMut::U16(out), PixelType::I16) => {
                for (o, &v) in out.iter_mut().zip(values) {
                    *o = whole64(v, -32768.0, 32767.0) as i16 as u16;
                }
            }
            (NativeMut::U16(out), _) => {
                for (o, &v) in out.iter_mut().zip(values) {
                    *o = whole64(v, 0.0, 65535.0) as u16;
                }
            }
            (NativeMut::F32(out), _) => {
                for (o, &v) in out.iter_mut().zip(values) {
                    *o = v as f32;
                }
            }
            (NativeMut::U32(out), PixelType::I32) => {
                for (o, &v) in out.iter_mut().zip(values) {
                    *o = whole64(v, I32_LO, I32_HI) as i32 as u32;
                }
            }
            (NativeMut::U32(out), _) => {
                for (o, &v) in out.iter_mut().zip(values) {
                    *o = whole64(v, 0.0, U32_HI) as u32;
                }
            }
            (NativeMut::F64(out), _) => out.copy_from_slice(values),
        }
        Ok(())
    }

    /// `Ok` when `n` values can be stored here as `pixel_type`: this is its
    /// lane, and as long as them. What both narrowings refuse.
    fn check_narrowing(&self, pixel_type: PixelType, n: usize) -> Result<(), PluginError> {
        if self.holds(pixel_type) && n == self.len() {
            return Ok(());
        }
        Err(PluginError::failed(format!(
            "{n} values cannot be stored as {pixel_type:?} in a {} buffer of {}",
            self.lane(),
            self.len()
        )))
    }

    /// The lane's name, for a refusal.
    fn lane(&self) -> &'static str {
        match self {
            NativeMut::U8(_) => "u8",
            NativeMut::U16(_) => "u16",
            NativeMut::F32(_) => "f32",
            NativeMut::U32(_) => "u32",
            NativeMut::F64(_) => "f64",
        }
    }
}

/// The 32-bit integer ranges, as the `f64`s that hold them exactly.
const I32_LO: f64 = i32::MIN as f64;
const I32_HI: f64 = i32::MAX as f64;
const U32_HI: f64 = u32::MAX as f64;

/// `x` to the nearest whole number, half away from zero, within `lo..=hi`,
/// and `NaN` to `lo`: `x.clamp(lo, hi).round()`, with `NaN` as the bottom.
///
/// Not written that way because `f32::round` is a call into the C library on
/// a target without SSE4.1, x86-64's baseline among them, once a sample. On
/// Windows, narrowing a 2048x2048 plane that way took 9 ms against the
/// static C runtime FastTIFF links, and 38 ms against the DLL one, a
/// plugin's default there; this takes about 5 ms against either, where
/// reading the plane takes about 1. Here the bounds are whole numbers no
/// larger than 65535, so a clamped `x` truncates exactly (`as i32`), its
/// fraction `x - t` is exact, and the rounding is a comparison of that
/// fraction. Every `f32` gives the same whole number as the formula above,
/// which a test checks at every boundary and a run over all 2^32 of them
/// confirmed.
#[inline(always)]
fn whole(x: f32, lo: f32, hi: f32) -> i32 {
    // `max` takes the other operand over a `NaN`, so this is the clamp with
    // `NaN` going to the bottom.
    let x = x.max(lo).min(hi);
    let t = x as i32;
    let f = x - t as f32;
    t + i32::from(f >= 0.5) - i32::from(f <= -0.5)
}

/// [`whole`] in `f64`, for bounds as wide as the 32-bit integer types':
/// `x.clamp(lo, hi).round()`, half away from zero, with `NaN` as `lo`.
///
/// The same reasoning makes it exact: the bounds are whole numbers within
/// `±2^32`, so a clamped `x` truncates exactly (`as i64`), its fraction
/// `x - t` is exact in an `f64`'s 53 bits, and the rounding is a comparison
/// of that fraction.
#[inline(always)]
fn whole64(x: f64, lo: f64, hi: f64) -> i64 {
    let x = x.max(lo).min(hi);
    let t = x as i64;
    let f = x - t as f64;
    t + i64::from(f >= 0.5) - i64::from(f <= -0.5)
}

/// The buffers [`HostContextExt::read_plane_native_buf`] reads into, one per
/// lane, kept by a plugin for its run: whatever the stack's type, its planes
/// go into one buffer, allocated at the first and reused after.
#[derive(Debug, Default)]
pub struct NativeBuf {
    u8: Vec<u8>,
    u16: Vec<u16>,
    f32: Vec<f32>,
    u32: Vec<u32>,
    f64: Vec<f64>,
}

impl NativeBuf {
    pub fn new() -> Self {
        NativeBuf::default()
    }
}

mod sealed {
    pub trait Sealed {}
}

/// The Rust type one of the contract's lanes holds its samples in — `u8`,
/// `u16`, `u32`, `f32` or `f64` — which
/// [`read_plane_native_vec`](HostContextExt::read_plane_native_vec) reads a
/// plane into, and a result's plane is pushed or stored as.
///
/// Signed samples travel in the unsigned lane of their width as their bits,
/// so `u16` is the lane of both 16-bit types and `u32` of both 32-bit ones:
///
/// | [`PixelType`] | lane |
/// |---|---|
/// | `U8` | `u8` |
/// | `U16`, `I16` | `u16` |
/// | `U32`, `I32` | `u32` |
/// | `F32` | `f32` |
/// | `F64` | `f64` |
///
/// The stack's type says what the bits mean: a tool that orders or
/// reflects signed samples reads them as `v as i16` or `v as i32`. Sealed:
/// the list is the contract's lanes.
pub trait Lane: sealed::Sealed + Copy + Default + Send + Sync + 'static {
    /// `samples`, lent to a native read.
    fn native(samples: &mut [Self]) -> NativeMut<'_>;
    /// `samples`, lent to be pushed as a plane of a streamed result.
    fn plane_ref(samples: &[Self]) -> PlaneRef<'_>;
    /// `samples`, as a plane of a whole result.
    fn plane(samples: Vec<Self>) -> PlaneData;
}

macro_rules! lanes {
    ($($t:ty => $lane:ident),* $(,)?) => {$(
        impl sealed::Sealed for $t {}
        impl Lane for $t {
            fn native(samples: &mut [Self]) -> NativeMut<'_> {
                NativeMut::$lane(samples)
            }
            fn plane_ref(samples: &[Self]) -> PlaneRef<'_> {
                PlaneRef::$lane(samples)
            }
            fn plane(samples: Vec<Self>) -> PlaneData {
                PlaneData::$lane(samples)
            }
        }
    )*};
}

lanes!(u8 => U8, u16 => U16, u32 => U32, f32 => F32, f64 => F64);

#[cfg(test)]
#[path = "host_tests.rs"]
mod tests;
