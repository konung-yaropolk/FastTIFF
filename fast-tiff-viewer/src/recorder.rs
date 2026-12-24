//! [`Recorder`]: a renderer that keeps a list of what it is sent, for testing
//! [`Viewer::sync`](crate::Viewer::sync) with no GPU.
//!
//! The sync is generic over scivis-render's [`ImageRenderer`] and
//! [`VolumeRenderer`], so this stands where a backend would, and says
//! afterwards what reached it and in what order: which textures were sized,
//! which channel planes and LUTs were uploaded, what the shader was given, and
//! what the volume path asked. What it answers — the texture limits, how
//! volumes are stored, the GPU memory, whether an upload fits — is set by the
//! test, which is what lets the budget and the out-of-memory paths run here.
//!
//! It leases what it holds from its GPU memory ledger as a backend does: the
//! 2D textures [`ensure_size`](ImageRenderer::ensure_size) makes, and the
//! volume textures, those of one handed over beside the volume drawn
//! included. So the headroom it reports is what the test gave it, the
//! [`memory`](Recorder::memory), less what it holds, as a driver's falls as
//! textures are made, and every budget the sync works out of the ledger sees
//! what the sync made.
//!
//! It stands for the driver as wgpu, the default backend, leaves it: what is
//! given back is still counted until the GPU is waited on
//! ([`unfreed`](Recorder::unfreed)), the 2D textures for a new size are
//! made before the old ones go, and those it is still to say there was room
//! for (WebGPU's) are held meanwhile. It waits where the wgpu backend does
//! ([`waits`](Recorder::waits)): before the driver is asked, before 2D
//! textures are made in the place of ones given back
//! ([`release_image`](ImageRenderer::release_image)), which is not waited
//! on itself, and before a volume's textures are made.
//! [`peak`](Recorder::peak) is the most the driver counted at once.
//!
//! It holds what it is sent to what a backend needs of it, and panics where a
//! backend would fail (a wgpu validation error is fatal) or the trait's
//! contract is broken: textures within the 2D limit it reports, a plane of
//! the kind and size [`ensure_size`](ImageRenderer::ensure_size) last gave
//! its channel, and a volume that passes the checks an upload makes. So every
//! test of the sync also checks the contract between the sync and a backend.
//!
//! A volume handed over a share at a time
//! ([`upload_packed_volume_sliced`](VolumeRenderer::upload_packed_volume_sliced))
//! is cut into shares as the backends cut it ([`UploadCursor`]), into new
//! textures only, and is pending until its last share is in, as theirs is.
//! Asked to draw the complete volume there meanwhile
//! ([`Meanwhile::Previous`]), it keeps that one's layout as
//! [`held`](Recorder::held) until then.

use scivis_render::budget::{Class, GpuLedger, Lease};
use scivis_render::pack::{PackedVolume, TexelFormat, UploadCursor, VolumeLayout};
use scivis_render::uniforms::CompositeParams;
use scivis_render::{
    ChannelKind, ChannelUniform, ImageRenderer, Lut, Meanwhile, UploadProgress, VolumeCaps,
    VolumeImage, VolumeInterp, VolumeParams, VolumeRenderer, VolumeUploadError,
};
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::Arc;

/// One call a [`Recorder`] was sent.
#[derive(Clone, Debug)]
pub(crate) enum Call {
    EnsureSize {
        width: u32,
        height: u32,
        kinds: Vec<ChannelKind>,
    },
    /// A channel plane: its texture's kind, size, and its first sample, which
    /// the tests' stacks make say which plane of the file it is.
    Upload {
        channel: usize,
        kind: ChannelKind,
        width: u32,
        height: u32,
        first: f64,
    },
    /// A channel's LUT, by its brightest entry, which tells a ramp from a
    /// tinted one.
    Lut {
        channel: usize,
        top: [u8; 3],
    },
    /// What the composite's shader is given, packed as both backends pack it.
    Params(CompositeParams),
    ReleaseVolume,
    /// The 2D textures given back
    /// ([`release_image`](ImageRenderer::release_image)).
    ReleaseImage,
    /// An upload of a packed volume, refused or not.
    UploadVolume {
        dims: (u32, u32, u32),
        channels: usize,
        format: TexelFormat,
        bytes: usize,
        /// Each channel's voxel at the volume's origin, as stored (a unorm
        /// read back as `0..=1`), which the tests' stacks make say which
        /// plane of the file the first slice was built from. Empty for a
        /// volume whose buffers are not the sizes its layout says.
        corner: Vec<f32>,
    },
    /// A share of a volume handed over a share at a time, the first included:
    /// the bytes written, whether that was the last of them, and whether the
    /// complete volume before it is drawn meanwhile.
    VolumeShare {
        bytes: u64,
        done: bool,
        held: bool,
    },
    VolumeInterp(VolumeInterp),
    VolumeTarget {
        width: u32,
        height: u32,
        downscale: u32,
    },
    VolumeParams(VolumeParams),
}

/// A 2D frame's size and its channels' kinds, as `ensure_size` is given them.
pub(crate) type FrameSize = (u32, u32, Vec<ChannelKind>);

/// A renderer that records every call it is sent; see the [module docs](self).
pub(crate) struct Recorder {
    /// Read with [`take`](Self::take).
    pub(crate) calls: Vec<Call>,
    /// What the last `ensure_size` allocated: the size and each channel's
    /// kind. `None` before the first.
    pub(crate) allocated: Option<FrameSize>,
    /// How many times the driver was asked how much GPU memory is free
    /// ([`gpu_headroom`](ImageRenderer::gpu_headroom)). A `Cell`, as a
    /// backend answers it through `&self`.
    pub(crate) driver_asks: Cell<usize>,
    /// What the 2D textures held when the driver was last asked, those
    /// still waiting on the device's word included.
    pub(crate) frame_at_ask: Cell<Option<u64>>,
    /// What was given back that the driver still counts: wgpu frees a
    /// texture dropped or destroyed only once the work that drew it is known
    /// to be done, at a later submit or when the GPU is waited on. Freed
    /// where the wgpu backend waits (see the [module docs](self)).
    pub(crate) unfreed: Cell<u64>,
    /// Whether 2D textures were given back since the GPU was last waited
    /// on: textures made next wait for them first, as wgpu's do.
    pub(crate) released: Cell<bool>,
    /// How many times the GPU was waited on: each holds the UI thread up
    /// for work in flight on the device, which can be a registration's
    /// batch.
    pub(crate) waits: Cell<usize>,
    /// The most the driver counted at once: what was leased and what was
    /// [`unfreed`](Self::unfreed), noted as textures are made.
    pub(crate) peak: Cell<u64>,
    pub(crate) image_results: VecDeque<std::task::Poll<Result<(), String>>>,
    /// The 2D-texture limit it reports.
    pub(crate) max_2d: u32,
    /// How it says it stores volumes.
    pub(crate) caps: VolumeCaps,
    /// What the driver says this process could have of the GPU's memory in
    /// all, what it holds included: the headroom it reports is this less
    /// what is leased from its [`ledger`](Self::ledger). `None` for a driver
    /// that cannot say.
    pub(crate) memory: Option<u64>,
    /// What its textures are leased from, as a backend's are.
    pub(crate) ledger: Arc<GpuLedger>,
    /// The 2D textures' lease: the size `ensure_size` last gave them, at
    /// each channel's sample width.
    pub(crate) frame_lease: Lease,
    /// The 2D textures made for a size [`try_ensure_size`] answered
    /// [`Pending`] for, with that size and the kinds: held, as wgpu holds
    /// textures the device is still to say there was room for, until they
    /// are installed or given up.
    ///
    /// [`try_ensure_size`]: ImageRenderer::try_ensure_size
    /// [`Pending`]: std::task::Poll::Pending
    pub(crate) pending_frame: Option<(FrameSize, Lease)>,
    /// The volume textures': of the volume there, and of the one drawn
    /// meanwhile while another is handed over ([`held`](Self::held)).
    pub(crate) volume_lease: Lease,
    /// What its next volume uploads return, in turn; `Ok` once these run out.
    pub(crate) upload_results: VecDeque<Result<(), VolumeUploadError>>,
    /// An error it reports once, late, through `take_late_upload_error`.
    pub(crate) late: Option<(VolumeUploadError, usize)>,
    /// Whether it says the volume is still waiting to hear there was room.
    pub(crate) pending: bool,
    /// What its volume textures are made for, as a backend's are: `None`
    /// for placeholders, before the first upload and after a release or a
    /// volume there was no room for.
    pub(crate) textures: Option<VolumeLayout>,
    /// A volume being handed over a share at a time, and how far it has got.
    pub(crate) sliced: Option<(Arc<PackedVolume>, UploadCursor)>,
    /// The layout of the complete volume drawn while the one
    /// [`sliced`](Self::sliced) is handed over into textures of its own
    /// ([`Meanwhile::Previous`]): both are in memory until that one is all
    /// in. `None` when nothing is drawn meanwhile.
    pub(crate) held: Option<VolumeLayout>,
}

impl Default for Recorder {
    /// A device with room for any 2D frame the tests make, that stores
    /// volumes as the glow backend does, and will not say how much memory it
    /// has.
    fn default() -> Self {
        let ledger = Arc::new(GpuLedger::default());
        Recorder {
            calls: Vec::new(),
            allocated: None,
            driver_asks: Cell::new(0),
            frame_at_ask: Cell::new(None),
            unfreed: Cell::new(0),
            released: Cell::new(false),
            waits: Cell::new(0),
            peak: Cell::new(0),
            image_results: VecDeque::new(),
            max_2d: 16384,
            caps: VolumeCaps {
                max_3d_size: 2048,
                unorm16: true,
                float32: true,
                half_floats: false,
            },
            memory: None,
            frame_lease: ledger.lease(Class::Frame2d, 0),
            pending_frame: None,
            volume_lease: ledger.lease(Class::Volume, 0),
            ledger,
            upload_results: VecDeque::new(),
            late: None,
            pending: false,
            textures: None,
            sliced: None,
            held: None,
        }
    }
}

impl Recorder {
    /// The calls since the last `take`, in order, and forget them.
    pub(crate) fn take(&mut self) -> Vec<Call> {
        std::mem::take(&mut self.calls)
    }

    /// Lease what the volume textures now hold: the volume there, part
    /// written or not, and the one drawn meanwhile.
    fn lease_volume(&mut self) {
        let bytes = [&self.textures, &self.held]
            .into_iter()
            .flatten()
            .map(|layout| layout.total_bytes() as u64)
            .sum();
        let before = self.volume_lease.bytes();
        self.volume_lease.resize(bytes);
        if bytes > before {
            self.note_peak();
        } else {
            self.given_back(before - bytes);
        }
    }

    /// `bytes` given back, which the driver counts until the GPU is waited
    /// on.
    fn given_back(&self, bytes: u64) {
        self.unfreed.set(self.unfreed.get() + bytes);
    }

    /// The GPU waited on: what was given back is freed.
    fn wait(&self) {
        self.waits.set(self.waits.get() + 1);
        self.unfreed.set(0);
        self.released.set(false);
    }

    /// Before 2D textures are made: wait for any given back to be freed, as
    /// wgpu's backend does.
    fn make_room(&self) {
        if self.released.get() {
            self.wait();
        }
    }

    /// The 2D textures still waiting on the device's word given up: given
    /// back, as wgpu drops them.
    fn drop_pending_frame(&mut self) {
        if let Some((_, lease)) = self.pending_frame.take() {
            self.given_back(lease.bytes());
        }
    }

    /// Note what the driver counts now in [`peak`](Self::peak).
    fn note_peak(&self) {
        let counted = self.ledger.held() + self.unfreed.get();
        self.peak.set(self.peak.get().max(counted));
    }

    /// An upload of `volume` begins: recorded, checked as a backend checks
    /// it, and answered as the test said. A volume there was no room for
    /// leaves placeholders, as a backend's does, the one drawn meanwhile
    /// gone too; one refused while another is part written ends that one
    /// all the same, and leaves what was drawn meanwhile.
    fn begin_volume(&mut self, volume: &PackedVolume) -> Result<(), VolumeUploadError> {
        // As wgpu's waits before making a volume's textures.
        self.wait();
        let layout = &volume.layout;
        self.calls.push(Call::UploadVolume {
            dims: layout.dims,
            channels: layout.channels,
            format: layout.format,
            bytes: layout.total_bytes(),
            corner: corner(volume),
        });
        let answer = volume
            .check()
            .map_err(VolumeUploadError::Unsupported)
            .and_then(|()| self.caps.check(layout))
            .and_then(|()| self.upload_results.pop_front().unwrap_or(Ok(())));
        if let Err(e) = answer {
            if matches!(e, VolumeUploadError::OutOfMemory(_)) {
                // Every volume goes, the one drawn meanwhile too.
                self.textures = None;
                self.sliced = None;
                self.held = None;
            } else if self.sliced.take().is_some() {
                // Over: drawn meanwhile, the one before is still there.
                self.textures = self.held.take();
            }
            self.lease_volume();
            return Err(e);
        }
        Ok(())
    }

    /// Record a plane, after holding it to what a backend needs of one: as
    /// many samples as its size says, which a GPU would otherwise read past,
    /// and the kind and size of the texture `ensure_size` made its channel,
    /// which a backend writes it into. A plane of another kind or size breaks
    /// the trait's contract, and what a backend then does varies, from a
    /// validation error to garbled pixels, so the recorder refuses it outright.
    fn upload(
        &mut self,
        channel: usize,
        kind: ChannelKind,
        (width, height): (u32, u32),
        len: usize,
        first: impl FnOnce() -> f64,
    ) {
        assert_eq!(
            len,
            width as usize * height as usize,
            "channel {channel}: {len} samples for a {width} x {height} texture"
        );
        let Some((aw, ah, kinds)) = &self.allocated else {
            panic!("channel {channel} was uploaded before any ensure_size");
        };
        assert_eq!(
            (kinds.get(channel), width, height),
            (Some(&kind), *aw, *ah),
            "channel {channel}: a {kind:?} {width} x {height} plane, into the textures \
             ensure_size made for {kinds:?} at {aw} x {ah}"
        );
        self.calls.push(Call::Upload {
            channel,
            kind,
            width,
            height,
            first: first(),
        });
    }
}

impl ImageRenderer for Recorder {
    fn max_2d_texture_size(&self) -> u32 {
        self.max_2d
    }

    fn gpu_ledger(&self) -> &Arc<GpuLedger> {
        &self.ledger
    }

    /// The [`memory`](Self::memory) less what is leased, once the GPU is
    /// waited on, as wgpu's backend waits before it asks.
    fn gpu_headroom(&self) -> Option<u64> {
        self.driver_asks.set(self.driver_asks.get() + 1);
        self.frame_at_ask
            .set(Some(self.ledger.used(Class::Frame2d)));
        self.wait();
        let counted = self.ledger.held() + self.unfreed.get();
        Some(self.memory?.saturating_sub(counted))
    }

    /// Placeholders in the place of any textures made, as
    /// `ensure_size(1, 1, &[])` leaves them, those still waiting on the
    /// device's word given up too, and not waited on, as wgpu's backend
    /// does not: freed when the GPU next is.
    fn release_image(&mut self) {
        self.calls.push(Call::ReleaseImage);
        if self.allocated.is_some() {
            self.allocated = Some((1, 1, Vec::new()));
        }
        let held = self.ledger.used(Class::Frame2d);
        let none = self.ledger.lease(Class::Frame2d, 0);
        let old = std::mem::replace(&mut self.frame_lease, none);
        self.given_back(old.bytes());
        drop(old);
        self.drop_pending_frame();
        if held > 0 {
            self.released.set(true);
        }
    }

    fn try_ensure_size(
        &mut self,
        width: u32,
        height: u32,
        kinds: &[ChannelKind],
    ) -> std::task::Poll<Result<(), String>> {
        use std::task::Poll;
        // Unchanged storage has no new allocation to refuse.
        if self
            .allocated
            .as_ref()
            .is_some_and(|(w, h, k)| (*w, *h) == (width, height) && k == kinds)
        {
            self.ensure_size(width, height, kinds);
            return Poll::Ready(Ok(()));
        }
        let result = self
            .image_results
            .pop_front()
            .unwrap_or(Poll::Ready(Ok(())));
        let size = (width, height, kinds.to_vec());
        match result {
            Poll::Pending => {
                // Made, as wgpu makes them, and held until the device says.
                if self.pending_frame.as_ref().map(|(s, _)| s) != Some(&size) {
                    self.drop_pending_frame();
                    self.make_room();
                    let bytes = frame_bytes(width, height, kinds);
                    self.pending_frame = Some((size, self.ledger.lease(Class::Frame2d, bytes)));
                    self.note_peak();
                }
            }
            Poll::Ready(Ok(())) => {
                // Those made while it was pending are the ones installed.
                if self.pending_frame.as_ref().is_some_and(|(s, _)| *s == size) {
                    self.pending_frame = None;
                }
                self.ensure_size(width, height, kinds);
            }
            // There was no room for them: nothing was had.
            Poll::Ready(Err(_)) => self.pending_frame = None,
        }
        result
    }

    /// Held to the limit it reports: both backends refuse a texture past it
    /// (wgpu with a validation error, which is fatal), so a sync that sized
    /// one past the device's limit would fail on any GPU, uploaded to or not.
    fn ensure_size(&mut self, width: u32, height: u32, kinds: &[ChannelKind]) {
        assert!(
            (1..=self.max_2d).contains(&width) && (1..=self.max_2d).contains(&height),
            "ensure_size({width} x {height}) on a device whose 2D textures are at most \
             {0} x {0}",
            self.max_2d
        );
        let made = (width, height, kinds.to_vec());
        if self.allocated.as_ref() != Some(&made) {
            // As wgpu makes them: the new textures, once any given back are
            // freed, then the old ones go, which the driver counts until the
            // GPU is waited on.
            self.drop_pending_frame();
            let bytes = frame_bytes(width, height, kinds);
            if bytes > 0 {
                self.make_room();
            }
            let new = self.ledger.lease(Class::Frame2d, bytes);
            self.note_peak();
            let old = std::mem::replace(&mut self.frame_lease, new);
            self.given_back(old.bytes());
        }
        self.allocated = Some(made);
        self.calls.push(Call::EnsureSize {
            width,
            height,
            kinds: kinds.to_vec(),
        });
    }

    fn upload_channel_u8(&mut self, channel: usize, width: u32, height: u32, samples: &[u8]) {
        self.upload(
            channel,
            ChannelKind::Int8,
            (width, height),
            samples.len(),
            || samples[0] as f64,
        );
    }

    fn upload_channel_u16(&mut self, channel: usize, width: u32, height: u32, samples: &[u16]) {
        self.upload(
            channel,
            ChannelKind::Int16,
            (width, height),
            samples.len(),
            || samples[0] as f64,
        );
    }

    fn upload_channel_f32(&mut self, channel: usize, width: u32, height: u32, samples: &[f32]) {
        self.upload(
            channel,
            ChannelKind::Float,
            (width, height),
            samples.len(),
            || samples[0] as f64,
        );
    }

    fn upload_lut(&mut self, channel: usize, lut: &Lut) {
        let top = *lut
            .iter()
            .max_by_key(|c| c.iter().map(|&v| v as u32).sum::<u32>())
            .expect("256 entries");
        self.calls.push(Call::Lut { channel, top });
    }

    fn set_params(
        &mut self,
        channels: &[ChannelUniform],
        num_channels: u32,
        uv_offset: [f32; 2],
        uv_scale: [f32; 2],
    ) {
        self.calls.push(Call::Params(CompositeParams::new(
            channels,
            num_channels,
            uv_offset,
            uv_scale,
        )));
    }
}

/// What a `width` x `height` frame of `kinds` takes of the GPU's memory.
fn frame_bytes(width: u32, height: u32, kinds: &[ChannelKind]) -> u64 {
    let per_texel: u64 = kinds.iter().map(|k| k.bytes_per_sample() as u64).sum();
    width as u64 * height as u64 * per_texel
}

/// Each channel's voxel at `volume`'s origin, level 0, as stored; empty when
/// its buffers are not the sizes its layout says.
fn corner(volume: &PackedVolume) -> Vec<f32> {
    if volume.check().is_err() {
        return Vec::new();
    }
    let layout = &volume.layout;
    let bytes = layout.format.bytes();
    (0..layout.channels)
        .map(|c| {
            let (t, component) = layout.place(c);
            layout
                .format
                .decode(&volume.levels[t][0][component * bytes..])
        })
        .collect()
}

impl VolumeRenderer for Recorder {
    fn volume_caps(&self) -> VolumeCaps {
        self.caps
    }

    /// Checked as a backend checks it, then answered as the test said.
    fn upload_packed_volume(&mut self, volume: &PackedVolume) -> Result<(), VolumeUploadError> {
        self.begin_volume(volume)?;
        self.textures = Some(volume.layout.clone());
        self.sliced = None;
        self.held = None;
        self.lease_volume();
        Ok(())
    }

    /// Begun as [`upload_packed_volume`](VolumeRenderer::upload_packed_volume)
    /// begins, a [`Call::VolumeShare`] a call after that. The complete volume
    /// there is [`held`](Self::held) meanwhile when `meanwhile` asks it to
    /// be, and the new one needs textures of its own.
    fn upload_packed_volume_sliced(
        &mut self,
        volume: &Arc<PackedVolume>,
        max_bytes: u64,
        meanwhile: Meanwhile,
    ) -> Result<UploadProgress, VolumeUploadError> {
        let going_on = self
            .sliced
            .as_ref()
            .is_some_and(|(v, _)| Arc::ptr_eq(v, volume));
        if !going_on {
            // Begun before the upload it replaces goes, which a volume
            // refused here ends as one taken does (see `begin_volume`).
            self.begin_volume(volume)?;
            // What is there once the one under way, if any, is given up: the
            // volume drawn meanwhile, or, written into in place, nothing
            // complete.
            let replaced = match self.sliced.take() {
                Some(_) if self.held.is_some() => {
                    self.textures = self.held.take();
                    false
                }
                Some(_) => true,
                None => false,
            };
            let made = self.textures.as_ref() != Some(&volume.layout);
            if !made && !replaced {
                // A refill of the complete volume there: whole, at once.
                self.calls.push(Call::VolumeShare {
                    bytes: volume.layout.total_bytes() as u64,
                    done: true,
                    held: false,
                });
                self.lease_volume();
                return Ok(UploadProgress::Done);
            }
            let complete = !replaced && self.textures.is_some();
            if meanwhile == Meanwhile::Previous && complete {
                self.held = self.textures.take();
            }
            self.textures = Some(volume.layout.clone());
            self.sliced = Some((Arc::clone(volume), UploadCursor::default()));
            self.lease_volume();
        }
        let (volume, mut cursor) = self.sliced.take().expect("under way");
        let bytes = cursor
            .slabs(&volume.layout, max_bytes, u64::MAX)
            .map(|slab| slab.bytes.len() as u64)
            .sum();
        let done = cursor.done(&volume.layout);
        let held = self.held.is_some();
        self.calls.push(Call::VolumeShare { bytes, done, held });
        if done {
            // Takes the place of the one drawn meanwhile.
            self.held = None;
            self.lease_volume();
            return Ok(UploadProgress::Done);
        }
        self.sliced = Some((volume, cursor));
        Ok(UploadProgress::More)
    }

    fn release_volume(&mut self) {
        self.calls.push(Call::ReleaseVolume);
        self.textures = None;
        self.sliced = None;
        self.held = None;
        self.lease_volume();
    }

    /// As the test said; a backend has let go of the volume by then, part
    /// written or not, and of the one drawn meanwhile.
    fn take_late_upload_error(&mut self) -> Option<(VolumeUploadError, usize)> {
        let late = self.late.take();
        if late.is_some() {
            self.textures = None;
            self.sliced = None;
            self.held = None;
            self.lease_volume();
        }
        late
    }

    fn volume_pending(&mut self) -> bool {
        self.pending || self.sliced.is_some()
    }

    fn set_volume_interp(&mut self, interp: VolumeInterp) {
        self.calls.push(Call::VolumeInterp(interp));
    }

    fn set_volume_acceleration(&mut self, _skip_empty: bool, _mip_levels: bool) {}

    fn set_volume_target(&mut self, width: u32, height: u32, downscale: u32) {
        self.calls.push(Call::VolumeTarget {
            width,
            height,
            downscale,
        });
    }

    fn set_volume_params(&mut self, params: VolumeParams) {
        self.calls.push(Call::VolumeParams(params));
    }

    fn capture_volume(&mut self, _width: u32, _height: u32) -> Result<(), String> {
        Err("the recorder renders nothing".into())
    }

    fn take_volume_capture(&mut self) -> Option<Result<VolumeImage, String>> {
        None
    }
}
