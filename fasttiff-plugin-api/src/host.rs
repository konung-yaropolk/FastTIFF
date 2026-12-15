//! The handle a plugin uses to reach the host.

use crate::image::{ImageInfo, PixelType, Plane, ViewParams};
use crate::meta::StackInfo;
use crate::{PlaneRef, PluginError};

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
/// Those two give every stack in one type: float in the file's units, or the
/// display's `u16`. A plugin that keeps the samples as they are — copies
/// planes, crops them, drops some — reads
/// [`read_plane_native`](Self::read_plane_native) instead, the plane in the
/// stack's own type, and pushes it back out unchanged.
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

    /// Decode one plane in the stack's own sample type —
    /// [`image().pixel_type`](ImageInfo::pixel_type) — into `out`, which must
    /// be the lane that type travels in ([`NativeMut::holds`]) and exactly
    /// `image().plane_len()` long.
    ///
    /// The values are the file's own, the ones
    /// [`read_plane_f32_into`](Self::read_plane_f32_into) gives, held in the
    /// type itself, with nothing rescaled or windowed: a signed 16-bit sample
    /// as its bits in the `U16` lane, as [`PlaneRef`] carries it, and a
    /// narrower sample the type holds as its value — FastTIFF reports signed
    /// 8-bit stacks as `I16`, so theirs arrive sign-extended. A value the
    /// type cannot hold, as in a frame stored in another sign or format than
    /// the reported type, arrives as the `f32` read narrowed
    /// ([`NativeMut::narrow_from`]): rounded and clamped. So a plugin that
    /// moves samples rather than computing with them — a crop, a subset of
    /// the slices, a split — pushes what it read as it is, at the width it
    /// was read, where reading float and narrowing back would move every
    /// sample three times. Most call
    /// [`read_plane_native_buf`](HostContextExt::read_plane_native_buf),
    /// which picks the lane and sizes it.
    ///
    /// Written and refused as [`read_plane_u16_into`](Self::read_plane_u16_into)
    /// is; a buffer in another lane than the stack's type is refused as well,
    /// with nothing written.
    ///
    /// Provided: the plane read as `f32` into a buffer made for the call,
    /// then narrowed ([`NativeMut::narrow_from`]), which for the stack's own
    /// type gives the same values. That is right for a test host, but it
    /// allocates a plane of `f32` on every call, so a host that serves real
    /// runs overrides it. One that holds the samples in their own type
    /// writes them straight in, as FastTIFF's does; across the C table,
    /// `fasttiff-plugin`'s host asks the host for them, and narrows into a
    /// buffer it keeps for the run when the host is too old to answer.
    fn read_plane_native(
        &mut self,
        plane: Plane,
        mut out: NativeMut<'_>,
    ) -> Result<(), PluginError> {
        let image = self.image();
        out.fits(&image, plane)?;
        let mut values = Vec::new();
        grow(&mut values, image.plane_len())?;
        self.read_plane_f32_into(plane, &mut values)?;
        out.narrow_from(image.pixel_type, &values)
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
        match self.image().pixel_type {
            PixelType::U8 => {
                fit(self, plane, &mut buf.u8)?;
                self.read_plane_native(plane, NativeMut::U8(&mut buf.u8))?;
                Ok(PlaneRef::U8(&buf.u8))
            }
            PixelType::U16 | PixelType::I16 => {
                fit(self, plane, &mut buf.u16)?;
                self.read_plane_native(plane, NativeMut::U16(&mut buf.u16))?;
                Ok(PlaneRef::U16(&buf.u16))
            }
            PixelType::F32 => {
                fit(self, plane, &mut buf.f32)?;
                self.read_plane_native(plane, NativeMut::F32(&mut buf.f32))?;
                Ok(PlaneRef::F32(&buf.f32))
            }
        }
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
    grow(out, host.plane_len(plane)?)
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
/// (`v as u16`), the stack's type saying what they mean. So a plane read into
/// one is pushed back out as it is.
#[derive(Debug)]
pub enum NativeMut<'a> {
    U8(&'a mut [u8]),
    U16(&'a mut [u16]),
    F32(&'a mut [f32]),
}

impl NativeMut<'_> {
    /// Samples it holds.
    pub fn len(&self) -> usize {
        match self {
            NativeMut::U8(s) => s.len(),
            NativeMut::U16(s) => s.len(),
            NativeMut::F32(s) => s.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether this is the lane `pixel_type`'s samples travel in: `U16` for
    /// both 16-bit types.
    pub fn holds(&self, pixel_type: PixelType) -> bool {
        matches!(
            (self, pixel_type),
            (NativeMut::U8(_), PixelType::U8)
                | (NativeMut::U16(_), PixelType::U16 | PixelType::I16)
                | (NativeMut::F32(_), PixelType::F32)
        )
    }

    /// The samples, borrowed as the plane a result is pushed as.
    pub fn as_plane_ref(&self) -> PlaneRef<'_> {
        match self {
            NativeMut::U8(s) => PlaneRef::U8(s),
            NativeMut::U16(s) => PlaneRef::U16(s),
            NativeMut::F32(s) => PlaneRef::F32(s),
        }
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

    /// Store `values` here as `pixel_type`'s samples: each rounded to the
    /// nearest whole sample and clamped into the type's range — `NaN` as the
    /// bottom of it — a signed one as its bits, a float one as it is.
    ///
    /// The one narrowing, so that a value read as `f32` and stored in its own
    /// type comes back the same whoever narrows it: for a plane of that type
    /// it is exact, every sample a whole number in range. `NaN` goes to the
    /// bottom rather than to zero, which for a signed type is mid-grey rather
    /// than nothing.
    ///
    /// Refused with nothing written when this is not `pixel_type`'s lane, or
    /// `values` is not as long as this.
    pub fn narrow_from(
        &mut self,
        pixel_type: PixelType,
        values: &[f32],
    ) -> Result<(), PluginError> {
        if !self.holds(pixel_type) || values.len() != self.len() {
            return Err(PluginError::failed(format!(
                "{} values cannot be stored as {pixel_type:?} in a {} buffer of {}",
                values.len(),
                self.lane(),
                self.len()
            )));
        }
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
        }
        Ok(())
    }

    /// The lane's name, for a refusal.
    fn lane(&self) -> &'static str {
        match self {
            NativeMut::U8(_) => "u8",
            NativeMut::U16(_) => "u16",
            NativeMut::F32(_) => "f32",
        }
    }
}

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

/// The buffers [`HostContextExt::read_plane_native_buf`] reads into, one per
/// lane, kept by a plugin for its run: whatever the stack's type, its planes
/// go into one buffer, allocated at the first and reused after.
#[derive(Debug, Default)]
pub struct NativeBuf {
    u8: Vec<u8>,
    u16: Vec<u16>,
    f32: Vec<f32>,
}

impl NativeBuf {
    pub fn new() -> Self {
        NativeBuf::default()
    }
}

#[cfg(test)]
#[path = "host_tests.rs"]
mod tests;
