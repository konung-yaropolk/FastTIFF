//! [`Recorder`]: a renderer that keeps a list of what it is sent, for testing
//! [`Viewer::sync`](crate::Viewer::sync) with no GPU.
//!
//! The sync is generic over scivis-render's [`ImageRenderer`] and
//! [`VolumeRenderer`], so this stands where a backend would, and says
//! afterwards what reached it and in what order: which textures were sized,
//! which channel planes and LUTs were uploaded, what the shader was given, and
//! what the volume path asked. What it answers — the texture limits, how
//! volumes are stored, the free memory, whether an upload fits — is set by the
//! test, which is what lets the budget and the out-of-memory paths run here.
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

/// A renderer that records every call it is sent; see the [module docs](self).
pub(crate) struct Recorder {
    /// Read with [`take`](Self::take).
    pub(crate) calls: Vec<Call>,
    /// What the last `ensure_size` allocated: the size and each channel's
    /// kind. `None` before the first.
    pub(crate) allocated: Option<(u32, u32, Vec<ChannelKind>)>,
    /// How many times the free memory was asked for. A `Cell`, as a backend
    /// answers it through `&self`.
    pub(crate) memory_asks: Cell<usize>,
    pub(crate) image_memory_asks: Cell<usize>,
    pub(crate) image_results: VecDeque<std::task::Poll<Result<(), String>>>,
    /// The 2D-texture limit it reports.
    pub(crate) max_2d: u32,
    /// How it says it stores volumes.
    pub(crate) caps: VolumeCaps,
    /// The free GPU memory it reports.
    pub(crate) free: Option<u64>,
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
        Recorder {
            calls: Vec::new(),
            allocated: None,
            memory_asks: Cell::new(0),
            image_memory_asks: Cell::new(0),
            image_results: VecDeque::new(),
            max_2d: 16384,
            caps: VolumeCaps {
                max_3d_size: 2048,
                unorm16: true,
                float32: true,
                half_floats: false,
            },
            free: None,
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

    /// An upload of `volume` begins: recorded, checked as a backend checks
    /// it, and answered as the test said. A volume there was no room for
    /// leaves placeholders, as a backend's does, the one drawn meanwhile
    /// gone too; one refused while another is part written ends that one
    /// all the same, and leaves what was drawn meanwhile.
    fn begin_volume(&mut self, volume: &PackedVolume) -> Result<(), VolumeUploadError> {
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

    fn image_memory_available(&self) -> Option<u64> {
        self.image_memory_asks.set(self.image_memory_asks.get() + 1);
        self.free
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
        if matches!(result, Poll::Ready(Ok(()))) {
            self.ensure_size(width, height, kinds);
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
        self.allocated = Some((width, height, kinds.to_vec()));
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

    fn volume_memory_available(&self) -> Option<u64> {
        self.memory_asks.set(self.memory_asks.get() + 1);
        self.free
    }

    /// Checked as a backend checks it, then answered as the test said.
    fn upload_packed_volume(&mut self, volume: &PackedVolume) -> Result<(), VolumeUploadError> {
        self.begin_volume(volume)?;
        self.textures = Some(volume.layout.clone());
        self.sliced = None;
        self.held = None;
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
                return Ok(UploadProgress::Done);
            }
            let complete = !replaced && self.textures.is_some();
            if meanwhile == Meanwhile::Previous && complete {
                self.held = self.textures.take();
            }
            self.textures = Some(volume.layout.clone());
            self.sliced = Some((Arc::clone(volume), UploadCursor::default()));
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
    }

    /// As the test said; a backend has let go of the volume by then, part
    /// written or not, and of the one drawn meanwhile.
    fn take_late_upload_error(&mut self) -> Option<(VolumeUploadError, usize)> {
        let late = self.late.take();
        if late.is_some() {
            self.textures = None;
            self.sliced = None;
            self.held = None;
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
