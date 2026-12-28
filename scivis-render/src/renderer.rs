//! What every backend does, as two traits a host is generic over.
//!
//! The backends were once kept in step by hand: each had an
//! `ImageRenderResources` of its own with some thirty inherent methods of the
//! same names and signatures, and nothing tied them together. A host picked
//! one with a `#[cfg]` re-export, and only a build of that host with the other
//! backend noticed when the two drifted. Now both implement [`ImageRenderer`]
//! and [`VolumeRenderer`], so a host's per-frame code is written once against
//! the traits — FastTIFF's whole decode-to-GPU sync is — and compiles with no
//! backend at all, which is also what lets it be tested against a double with
//! no GPU.
//!
//! Static dispatch throughout: a host's code is generic over the traits and is
//! compiled for the one backend it hands in, so a call costs what the inherent
//! method it replaced did. Nothing here is meant as `dyn`.
//!
//! What is not in a trait is what cannot share a signature: construction (a
//! wgpu device and queue, or a GL context), painting (into a wgpu render pass,
//! or with a live GL context), and the wgpu backend's `prepare_volume`, which
//! records into the host's command encoder. Those stay inherent, and are named
//! only where a host hands the renderer to its drawing layer.

use crate::budget::GpuLedger;
use crate::pack::{self, PackedVolume, TexelFormat, VolumeLayout};
use crate::{
    ChannelKind, ChannelUniform, Lut, VolumeImage, VolumeInterp, VolumeKind, VolumeParams,
    VolumeUploadError,
};
use std::sync::Arc;

/// The 2D composite: up to [`MAX_CHANNELS`](crate::MAX_CHANNELS) channels of
/// an image, each windowed and coloured through its own LUT, and summed.
///
/// Three tiers, from least to most frequent: [`ensure_size`] when the image's
/// shape or channel layout changes, [`upload_lut`] when a channel's colours
/// do, and the uploads and [`set_params`] every frame. `ensure_size`
/// reallocates the channel textures, so every channel's pixels are to be
/// uploaded again after it changed anything; the LUTs it leaves as they are.
///
/// Every call that changes what the renderer holds takes `&mut self`, the
/// uploads included. wgpu and glow only queue those writes, and so could take
/// `&self`, but that is a property of those two and not of a renderer: one
/// that keeps the pixels itself (a CPU compositor, the recording double
/// FastTIFF's viewer tests its sync with) would need interior mutability for
/// it, and would no longer be `Sync`. Every caller holds the renderer
/// mutably anyway, as it also sizes and parameterizes it.
///
/// [`ensure_size`]: Self::ensure_size
/// [`upload_lut`]: Self::upload_lut
/// [`set_params`]: Self::set_params
pub trait ImageRenderer {
    /// Largest per-axis 2D-texture dimension the device supports.
    ///
    /// A frame wider or taller than this cannot be uploaded at all: wgpu
    /// rejects the texture and, its errors being fatal by default, takes the
    /// process with it. A host subsamples or windows the frame to fit
    /// instead, as FastTIFF's viewer does (`fast-tiff-viewer/src/roi.rs`).
    fn max_2d_texture_size(&self) -> u32;

    /// Like [`ensure_size`](Self::ensure_size), with a chance to retry a
    /// smaller size if the device runs out of memory. WebGPU may need another
    /// frame to answer. Until ready, leave the pixels alone and call again.
    fn try_ensure_size(
        &mut self,
        width: u32,
        height: u32,
        kinds: &[ChannelKind],
    ) -> std::task::Poll<Result<(), String>> {
        self.ensure_size(width, height, kinds);
        std::task::Poll::Ready(Ok(()))
    }

    /// Allocate textures for a `width` x `height` image with one
    /// [`ChannelKind`] per display channel. An `Int8` or `Int16` channel gets
    /// a full-size R8Uint or R16Uint texture and a `Float` one a full-size
    /// R32F texture, the other of its pair a 1x1 dummy; channels past
    /// `kinds.len()` are unused (both 1x1). No-op when nothing changed, so a
    /// host may call it every frame; otherwise every uploaded pixel is gone.
    fn ensure_size(&mut self, width: u32, height: u32, kinds: &[ChannelKind]);

    /// Give the 2D textures' GPU memory back: 1x1 placeholders in their
    /// place, until the next [`ensure_size`](Self::ensure_size) makes them
    /// again. Free by the time the driver is next asked
    /// ([`gpu_headroom`](Self::gpu_headroom)), which then counts it free,
    /// and before any textures are made in its place, which are never on
    /// the GPU beside the ones they replace, where the backend can see to
    /// it. Not by the time it returns: wgpu frees it once the work that drew
    /// it is done, and waits for that only where one of those follows, so
    /// that a host giving the textures back with nothing to follow (on
    /// entering a view that draws none) never waits on the GPU. The default
    /// is `ensure_size(1, 1, &[])`.
    ///
    /// For a host whose 2D textures hold nothing of further use, or whose
    /// room is worth more than they are: another document or channel
    /// layout, whose planes they cannot show, or a view that does not draw
    /// them and wants the memory, as FastTIFF's 3D view does for a volume
    /// the VRAM limit would reduce beside them. One that keeps them keeps
    /// the frame in them, for an instant way back.
    fn release_image(&mut self) {
        self.ensure_size(1, 1, &[]);
    }

    /// Upload one `Int8` channel's raw 8-bit samples, `width * height` of
    /// them, row-major. No widening on the CPU: the window is in 0..255
    /// units instead. Each upload must match the kind and size
    /// [`ensure_size`](Self::ensure_size) was given for its channel; a
    /// channel past `MAX_CHANNELS` is ignored.
    fn upload_channel_u8(&mut self, channel: usize, width: u32, height: u32, samples: &[u8]);

    /// Upload one `Int16` channel's raw 16-bit samples; as
    /// [`upload_channel_u8`](Self::upload_channel_u8).
    fn upload_channel_u16(&mut self, channel: usize, width: u32, height: u32, samples: &[u16]);

    /// Upload one `Float` channel's raw 32-bit float samples; as
    /// [`upload_channel_u8`](Self::upload_channel_u8).
    fn upload_channel_f32(&mut self, channel: usize, width: u32, height: u32, samples: &[f32]);

    /// Set channel `channel`'s LUT. Sticky: it stays until replaced. The 3D
    /// volume is coloured through the same LUTs.
    fn upload_lut(&mut self, channel: usize, lut: &Lut);

    /// This frame's per-channel window/level, on/off and float flags, how
    /// many channels to composite, and the visible part of the image:
    /// `sampled_uv = uv_offset + uv * uv_scale`, so `([0, 0], [1, 1])` shows
    /// all of it. The windows are in the units of each channel's texture: raw
    /// 0..255 for `Int8`, raw 0..65535 for `Int16`, the data's own for
    /// `Float`.
    fn set_params(
        &mut self,
        channels: &[ChannelUniform],
        num_channels: u32,
        uv_offset: [f32; 2],
        uv_scale: [f32; 2],
    );

    /// The ledger the renderer's GPU memory is leased from, every texture of
    /// it by [`Class`](crate::budget::Class), as it makes and drops them,
    /// and the total the host holds all of it to: what sizes the 2D view's
    /// textures and a volume to what the rest leaves, and what to share with
    /// anything else that allocates on the same device. Leased when an
    /// allocation is made or let go of, never on a frame that keeps what it
    /// has.
    ///
    /// Each backend's `new` makes one of its own, and its `with_ledger`
    /// leases from one the host made. Either way the ledger is the
    /// renderer's alone ([`GpuLedger::claim_for_renderer`]): the device's
    /// other users lease from it under classes of their own. A double that
    /// holds nothing on a GPU keeps one that nothing is leased from.
    fn gpu_ledger(&self) -> &Arc<GpuLedger>;

    /// What the driver says is left of this process's GPU memory, in bytes:
    /// what it may still allocate, beyond what it holds. `None`, the
    /// default, when the driver will not say — see each backend for where —
    /// or the GPU is integrated, whose memory is the host's RAM.
    ///
    /// Asks the driver on every call, which can cost a system call or two:
    /// ask when a figure is about to decide something, once per document or
    /// volume and not once per frame, and note the answer in the
    /// [ledger](Self::gpu_ledger) ([`GpuLedger::observe_driver`]), which
    /// adds what the renderer holds to make what it could hold in all. What
    /// the renderer has given back counts as free: a backend whose GPU frees
    /// it later (wgpu, once the work that drew it is done) waits for that
    /// first.
    fn gpu_headroom(&self) -> Option<u64> {
        None
    }
}

/// The 3D view: a volume packed by [`crate::pack`], ray-marched through the
/// channels' LUTs.
///
/// A supertrait of [`ImageRenderer`] because the volume has no colours of its
/// own: it is drawn through the LUTs [`ImageRenderer::upload_lut`] uploads.
pub trait VolumeRenderer: ImageRenderer {
    /// What this device can hold of a volume: its size limit, and the texel
    /// format each kind of sample is stored as. Fixed for the renderer's
    /// life, and cheap.
    fn volume_caps(&self) -> VolumeCaps;

    /// Upload a volume packed by [`crate::pack`], every level of every
    /// texture, and the brick maxima empty space is skipped with. A volume of
    /// the shape and format already there (a 4D timepoint step) refills it
    /// in place.
    ///
    /// Refused as [`VolumeUploadError::Unsupported`] when it is not one
    /// [`VolumeCaps::check`] passes, or its buffers are not the sizes its
    /// layout says ([`PackedVolume::check`]). Fails with
    /// [`VolumeUploadError::OutOfMemory`] when the GPU had no room, leaving
    /// 1x1x1 placeholders and no volume: build a smaller one and try again.
    fn upload_packed_volume(&mut self, volume: &PackedVolume) -> Result<(), VolumeUploadError>;

    /// Upload a volume packed by [`crate::pack`] a share at a time: about
    /// `max_bytes` of it this call ([`UploadCursor::slabs`] says how a share
    /// is cut), and [`UploadProgress::More`] while there is more to come.
    /// Call again with the same volume, on a later frame, for the next share,
    /// until it answers [`UploadProgress::Done`]. For a host that cannot spend
    /// the time a whole volume takes to hand over in one frame.
    ///
    /// Only a volume that needs new textures is cut into shares, and it is
    /// not drawn until its last share is written: until then
    /// [`volume_pending`](Self::volume_pending) is true, and the host is to
    /// keep frames coming. One of the shape and format of the complete volume
    /// already there (a 4D timepoint step) refills it in place in this one
    /// call, whatever `max_bytes` says, as
    /// [`upload_packed_volume`](Self::upload_packed_volume) does: written a
    /// share at a time, the volume on screen would be two timepoints at once.
    ///
    /// What is drawn meanwhile is `meanwhile`'s to say, on a volume's first
    /// call (the calls after go on as it said): nothing, the textures there
    /// let go of before the new ones are made, so the two volumes are never in
    /// memory together ([`Meanwhile::Nothing`]); or the complete volume there,
    /// until the new one takes its place ([`Meanwhile::Previous`]): with its
    /// last share, or, where the device says late whether there was room
    /// for it (WebGPU), at the first call after it has, `More` until then.
    /// A volume part written, or one the device has yet to say there was
    /// room for, is not complete: nothing is drawn meanwhile then either
    /// way. Out of memory, the volume drawn meanwhile
    /// goes too, as every volume does (placeholders, and no volume): a host
    /// that hands the new one over again, alone, may find room for it.
    ///
    /// Another volume handed over before the last one's shares are all
    /// written replaces it, from its first share. So does a call to
    /// [`upload_packed_volume`](Self::upload_packed_volume), and
    /// [`release_volume`](Self::release_volume) drops it. Either way that one
    /// is over, even when the other volume is refused: its part-written
    /// textures go back then, and nothing is pending. A host that wants the
    /// volume under way drawn hands over its last share before another.
    /// Refused and failing as
    /// [`upload_packed_volume`](Self::upload_packed_volume) is, on whichever
    /// call finds it out: a device that says late that there was no room for
    /// the textures (WebGPU) fails the next call, and nothing more is written
    /// to them.
    ///
    /// The default is the whole upload in one call, for a backend that has
    /// nothing to gain from shares: there is no meanwhile.
    ///
    /// [`UploadCursor::slabs`]: crate::pack::UploadCursor::slabs
    fn upload_packed_volume_sliced(
        &mut self,
        volume: &Arc<PackedVolume>,
        max_bytes: u64,
        meanwhile: Meanwhile,
    ) -> Result<UploadProgress, VolumeUploadError> {
        let _ = (max_bytes, meanwhile);
        self.upload_packed_volume(volume)
            .map(|()| UploadProgress::Done)
    }

    /// (Re)upload a volume given one buffer per channel — `w * h * d` samples
    /// of its `kind`, native-endian, x fastest — packed here, on the calling
    /// thread, as [`volume_caps`](Self::volume_caps) says to store it. A
    /// builder with a thread of its own should pack there instead and call
    /// [`upload_packed_volume`](Self::upload_packed_volume).
    fn upload_volumes(
        &mut self,
        w: u32,
        h: u32,
        d: u32,
        channels: &[(VolumeKind, Vec<u8>)],
    ) -> Result<(), VolumeUploadError> {
        let kinds: Vec<VolumeKind> = channels.iter().map(|(k, _)| *k).collect();
        let format = self.volume_caps().texel_format(pack::common_kind(&kinds));
        let borrowed: Vec<(VolumeKind, &[u8])> =
            channels.iter().map(|(k, b)| (*k, b.as_slice())).collect();
        self.upload_packed_volume(&PackedVolume::from_channels((w, h, d), &borrowed, format))
    }

    /// Give the volume's GPU memory back: 1x1x1 placeholders in its place,
    /// until the next upload makes a new one.
    ///
    /// For a host whose volume has no further use — the stack it was built
    /// from closed or replaced. Without it the textures stayed resident until
    /// the next volume arrived, which for a session that never returned to 3D
    /// was never: up to half the free VRAM of a 2 GB card, held for nothing.
    fn release_volume(&mut self);

    /// An upload that returned `Ok` and was then refused for want of memory,
    /// and the bytes its volume took. Only WebGPU does this: it says whether
    /// there was room through a promise an upload cannot wait for. The volume
    /// is gone, as after an upload that failed, and `None` is returned from
    /// then on: build a smaller one. Ask once a frame; until the answer is
    /// in, the volume is not drawn.
    fn take_late_upload_error(&mut self) -> Option<(VolumeUploadError, usize)>;

    /// Whether the volume is waiting for the device to say there was room for
    /// it (WebGPU only; see [`take_late_upload_error`]), or for the rest of
    /// its shares ([`upload_packed_volume_sliced`]). It is not drawn until
    /// then — the one before it may be, meanwhile — and nothing but the host
    /// can ask for the frame that draws it: keep frames coming while this is
    /// true.
    ///
    /// [`take_late_upload_error`]: Self::take_late_upload_error
    /// [`upload_packed_volume_sliced`]: Self::upload_packed_volume_sliced
    fn volume_pending(&mut self) -> bool;

    /// How the volume is sampled. Cheap and idempotent: set it every 3D
    /// frame.
    fn set_volume_interp(&mut self, interp: VolumeInterp);

    /// Switch the two accelerations on or off: skipping parts of the volume
    /// that cannot be seen (exact: the picture is the same either way) and,
    /// in the maximum projection, reading coarser mip levels where a voxel is
    /// smaller than a pixel. Both are on unless switched off; off is for
    /// comparing, measuring, or ruling them out.
    fn set_volume_acceleration(&mut self, skip_empty: bool, mip_levels: bool);

    /// The size the 3D view is painted at, in pixels, and how many times
    /// smaller per axis to render it: 1 renders every pixel, and more renders
    /// a reduced picture the paint scales up — for a view that is moving,
    /// where a sharp frame is wasted (see [`crate::MOVING_DOWNSCALE`]). Set
    /// every frame. The glow backend takes the size from the viewport the
    /// host has set when it paints, and uses only `downscale`.
    fn set_volume_target(&mut self, width: u32, height: u32, downscale: u32);

    /// This frame's camera, per-channel windows and mode. Cheap: set it every
    /// 3D frame.
    fn set_volume_params(&mut self, params: VolumeParams);

    /// Render the volume off screen at `width` x `height` pixels, with the
    /// params last given to [`set_volume_params`](Self::set_volume_params),
    /// and read it back; collect the picture with
    /// [`take_volume_capture`](Self::take_volume_capture). Every pixel is a
    /// ray, so a larger capture has more detail rather than larger pixels;
    /// the aspect ratio is the size's. Rendered in tiles of
    /// [`CAPTURE_TILE`](crate::CAPTURE_TILE) pixels, so that no one GPU job
    /// runs long enough for the system to reset the GPU. One at a time.
    ///
    /// Not while a volume is part written
    /// ([`upload_packed_volume_sliced`](Self::upload_packed_volume_sliced)),
    /// whatever is drawn meanwhile: wgpu starts the capture once all of it is
    /// in, glow, which renders here and now, refuses it.
    fn capture_volume(&mut self, width: u32, height: u32) -> Result<(), String>;

    /// The picture [`capture_volume`](Self::capture_volume) asked for, once
    /// it is all in: `None` while it is still being rendered (wgpu reads back
    /// a frame or more later, glow at once), or when none was asked for. Call
    /// once a frame until it answers.
    fn take_volume_capture(&mut self) -> Option<Result<VolumeImage, String>>;
}

/// What a renderer draws while a volume that needs new textures is handed
/// over a share at a time ([`VolumeRenderer::upload_packed_volume_sliced`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Meanwhile {
    /// Nothing: the volume there is let go of before the new one's textures
    /// are made, so the two are never in memory together.
    #[default]
    Nothing,
    /// The complete volume there, until the new one is all written and takes
    /// its place: both in memory meanwhile. For a host that shows a coarse
    /// volume while the full one is on its way, and has room for both.
    Previous,
}

/// How far [`VolumeRenderer::upload_packed_volume_sliced`] has got with a
/// volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadProgress {
    /// All of it is written: it is drawn once the device has said there was
    /// room for it ([`VolumeRenderer::volume_pending`]).
    Done,
    /// There is more of it to write: hand it over again, on a later frame.
    /// It is not drawn until then.
    More,
}

/// What a backend's device can hold of a volume: what a builder must know
/// before it packs one, and what an upload is checked against.
///
/// The backends store volumes differently on purpose, and this is where it is
/// said. Both read a volume through a filtering sampler (trilinear and
/// tricubic sampling need it). OpenGL 3 filters 16-bit unorm and 32-bit float
/// textures as core, so the glow backend keeps every kind at its own width.
/// wgpu filters a 16-bit unorm only under `TEXTURE_FORMAT_16BIT_NORM` and a
/// full float only under `FLOAT32_FILTERABLE`, which the backend asks for
/// where the adapter has them (`wgpu_backend::optional_features`). Many mobile
/// GPUs and most browsers lack the second, and a half float is enough for a
/// volume normalized to `0..=1`, as the FastTIFF viewer normalizes them, so
/// on wgpu a float volume is a half float on every device, half the size of a
/// full one, and a 16-bit one too without the first. A
/// [`VolumeKind::F32Wide`] volume, which a half float cannot hold, is a full
/// float wherever the device filters one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VolumeCaps {
    /// Largest per-axis 3D-texture dimension the device supports. A volume
    /// past it is refused: reduce it to fit before packing, there is no
    /// automatic downscale.
    pub max_3d_size: u32,
    /// 16-bit normalized textures can be sampled filtered.
    pub unorm16: bool,
    /// Full 32-bit float textures can be sampled filtered.
    pub float32: bool,
    /// [`VolumeKind::F32`] volumes are stored as half floats even where full
    /// floats filter: the wgpu backend's choice, which keeps a float volume
    /// the same size on every device. [`VolumeKind::F32Wide`] ones are full
    /// floats wherever [`float32`](Self::float32) says they filter.
    pub half_floats: bool,
}

impl VolumeCaps {
    /// How a volume whose channels are `kind` is stored: what a builder
    /// should pack it as (use [`pack::common_kind`] for mixed channels).
    /// 8-bit stays 8-bit; 16-bit is a 16-bit unorm where the device filters
    /// one and a half float where it does not; float is a full float where
    /// the device filters one and the backend keeps floats at full width
    /// ([`half_floats`](Self::half_floats)), else a half float; wide float a
    /// full float wherever the device filters one, else a half float.
    pub fn texel_format(&self, kind: VolumeKind) -> TexelFormat {
        match kind {
            VolumeKind::U8 => TexelFormat::Unorm8,
            VolumeKind::U16 if self.unorm16 => TexelFormat::Unorm16,
            VolumeKind::F32 if self.float32 && !self.half_floats => TexelFormat::Float32,
            VolumeKind::F32Wide if self.float32 => TexelFormat::Float32,
            VolumeKind::U16 | VolumeKind::F32 | VolumeKind::F32Wide => TexelFormat::Float16,
        }
    }

    /// Whether a volume of `layout` can be uploaded: stored in a format
    /// [`texel_format`](Self::texel_format) gives for some kind — which is
    /// all a backend allocates textures for — and within the size limit.
    pub fn check(&self, layout: &VolumeLayout) -> Result<(), VolumeUploadError> {
        let stored = [
            VolumeKind::U8,
            VolumeKind::U16,
            VolumeKind::F32,
            VolumeKind::F32Wide,
        ]
        .map(|k| self.texel_format(k));
        if !stored.contains(&layout.format) {
            return Err(VolumeUploadError::Unsupported(format!(
                "this GPU stores 8-bit, 16-bit, float and wide float volumes as {:?}, {:?}, \
                 {:?} and {:?}, not {:?}: pack it as VolumeCaps::texel_format says",
                stored[0], stored[1], stored[2], stored[3], layout.format
            )));
        }
        let max = self.max_3d_size;
        let (w, h, d) = layout.dims;
        if w > max || h > max || d > max {
            return Err(VolumeUploadError::Unsupported(format!(
                "a {w} x {h} x {d} volume is beyond this GPU's 3D texture limit of {max}"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "renderer_tests.rs"]
mod tests;
