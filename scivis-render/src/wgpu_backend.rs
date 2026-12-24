//! wgpu rendering for the composited image: the render pipeline, two per-channel
//! texture sets (R16Uint for integer sources, R32F for 32-bit-float sources),
//! the LUT texture array, and the uniform buffer carrying per-channel
//! window/level + enabled + is-float flags.
//!
//! Each channel is either integer or float: the one carrying its data is a
//! full-size texture, the other a 1x1 dummy (`is_float` in the uniform tells the
//! shader which to sample). Float channels skip the per-frame CPU rescale —
//! window/level is done on the GPU in the data's own units.
//!
//! The 3D volume view shares the LUT and sampler: the channels packed four to
//! an RGBA 3D texture with a mip chain (see [`crate::pack`]), a small 3D
//! texture saying which bricks of the volume can be seen, a separate ray-march
//! pipeline (`volume.wgsl`), and its own uniform. Every format used is
//! filterable, so linear/cubic sampling use the hardware sampler.
//!
//! What a host does with it each frame is the crate's [`ImageRenderer`] and
//! [`VolumeRenderer`]; what is this type's own is making it, painting, and
//! the volume's `prepare_volume`, which records into the host's encoder.
//!
//! # Host responsibilities
//!
//! The host creates the device and queue (both are cheap `Clone` handles, so we
//! keep our own) and owns the render pass. Two entry points need its
//! cooperation each 3D frame: [`ImageRenderResources::prepare_volume`] must run
//! before [`ImageRenderResources::paint_volume`] — under egui_wgpu that's
//! `prepare` then `paint`, elsewhere just call them in order. `prepare_volume`
//! is also where the view is rendered at reduced size while it moves (see
//! [`ImageRenderResources::set_volume_target`]), into a texture `paint_volume`
//! then scales up.

use crate::budget::{Class, GpuLedger, Lease, RendererClaim};
use crate::cpu_state::{ChannelAllocation, VolumeState};
use crate::pack::{PackedVolume, TexelFormat, UploadCursor};
use crate::renderer::{ImageRenderer, Meanwhile, UploadProgress, VolumeCaps, VolumeRenderer};
use crate::shaders::{self, composite_bindings as binding};
use crate::uniforms::{self, CompositeParams};
use crate::{
    capture_tiles, tile_params, ChannelKind, ChannelUniform, Lut, VolumeImage, VolumeInterp,
    VolumeParams, VolumeUploadError, CAPTURE_TILE, MAX_CHANNELS,
};
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

/// The LUT texture's width, as wgpu sizes take it.
const LUT_WIDTH: u32 = uniforms::LUT_WIDTH as u32;

/// Short human-readable backend name, for a host that wants to show it.
pub const BACKEND: &str = "wgpu";

/// The optional device features this backend benefits from, intersected with
/// what `adapter` actually offers — pass the result as `required_features` when
/// you create the device.
///
/// Today that's `TEXTURE_FORMAT_16BIT_NORM` (nearly universal on desktop, often
/// absent on WebGL): with it, 16-bit volume data keeps full precision in
/// R16Unorm instead of rounding through f16's ~11 bits. And
/// `FLOAT32_FILTERABLE` (most desktops, some browsers): with it, a
/// [`VolumeKind::F32Wide`](crate::VolumeKind::F32Wide) volume holds every
/// value in R32Float rather than saturating a half float. Everything falls
/// back cleanly when they're missing, so these are quality knobs, not
/// requirements: [`VolumeCaps::unorm16`] and [`VolumeCaps::float32`] say
/// whether the device has them.
pub fn optional_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features()
        & (wgpu::Features::TEXTURE_FORMAT_16BIT_NORM | wgpu::Features::FLOAT32_FILTERABLE)
}

// The volume's uniform, as the shader lays it out. Each field matches the
// member of the same name in the WGSL struct, at the same offset and of the
// same size, which `wgpu_backend_tests.rs` checks against naga's layout of the
// shader: a field added on one side only fails a test instead of a draw.
// `Pod` rules out padding the compiler would add, so the padding the shader
// has is named. The composite's uniform is the one the glow backend draws
// with too, `uniforms::CompositeParams`, and is checked the same way.

/// The volume's uniform: `VolParams` in `volume.wgsl`. Every field is a vec4
/// (or vec4-packed) so the uniform layout is unambiguous.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VolParamsGpu {
    /// Per channel: `(window.min, window.max, enabled, isosurface albedo t)`.
    channels: [[f32; 4]; MAX_CHANNELS],
    cam_eye: [f32; 4],
    cam_forward: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    box_he: [f32; 4],
    /// `(tan_half_fov, aspect, density, iso)`.
    misc: [f32; 4],
    gain: [f32; 4],
    /// `(num_channels, render_mode, interp, max_steps)`.
    modes: [i32; 4],
    /// `(size of one pixel at unit distance, highest mip level a MIP may read,
    /// brick size, skip empty bricks)`.
    accel: [f32; 4],
}

pub struct ImageRenderResources {
    /// Our own handles on the host's device/queue. Both are `Clone` in wgpu
    /// (internally reference-counted), so this is a refcount bump, not a second
    /// device — and it's what lets every upload method drop the per-call
    /// context parameter the eframe-coupled version needed.
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    uniform_buffer: wgpu::Buffer,
    channel_textures: [wgpu::Texture; MAX_CHANNELS], // R16Uint (integer channels)
    channel_ftextures: [wgpu::Texture; MAX_CHANNELS], // R32Float (float channels)
    lut_texture: wgpu::Texture,
    sampler: wgpu::Sampler,
    /// What the channel textures are allocated for, so they and the bind group
    /// are only rebuilt when the frame size or the per-channel int/float
    /// layout changes (e.g. opening a different stack).
    channels: ChannelAllocation,
    /// WebGPU resolves the allocation check asynchronously. Keep the old
    /// bind group valid until the new textures have passed the check.
    pending_image: Option<Box<(ImageTextures, LateCheck)>>,
    /// 2D textures given back ([`ImageRenderer::release_image`]) that the
    /// GPU may still hold, by a submission made after every one that could
    /// have drawn them: wgpu frees them once it knows that one is done.
    /// Textures made in their place wait for it first
    /// ([`make_room`](Self::make_room)), which costs nothing once it is.
    given_back: Option<wgpu::SubmissionIndex>,
    /// The device's 2D-texture limit, asked once.
    max_2d: u32,
    /// What every texture here takes of the GPU's memory, leased beside it
    /// (see [`crate::budget`]): by the bytes their formats pack, the 1x1
    /// placeholders bound where nothing is left out, as are the two uniform
    /// buffers, a few hundred bytes made once, and a capture's readback
    /// buffer, which is the host's memory.
    ledger: Arc<GpuLedger>,
    _claim: RendererClaim,
    /// The channel textures' ([`ChannelAllocation::resident_bytes`]); the
    /// lease of textures still waiting on the device's word
    /// ([`pending_image`](Self::pending_image)) is theirs until installed.
    frame_lease: Lease,
    _lut_lease: Lease,

    // --- 3D volume ---------------------------------------------------------
    volume_pipeline: wgpu::RenderPipeline,
    volume_bind_group_layout: wgpu::BindGroupLayout,
    volume_bind_group: wgpu::BindGroup,
    volume_uniform_buffer: wgpu::Buffer,
    /// The packed volume: channels 0..3 and channels 4..5 (1x1x1 dummies until
    /// a volume is uploaded, and the second one whenever there are at most four
    /// channels). See [`crate::pack`].
    volume_textures: [wgpu::Texture; 2],
    /// One texel per brick of the volume: whether a ray must sample there.
    occupancy_texture: wgpu::Texture,
    /// Each volume texture's, every level ([`VolumeLayout::texture_bytes`]),
    /// and the occupancy texture's: none for a placeholder.
    ///
    /// [`VolumeLayout::texture_bytes`]: crate::pack::VolumeLayout::texture_bytes
    volume_leases: [Lease; 2],
    occupancy_lease: Lease,
    /// What is uploaded, the params it is drawn with, and the host's
    /// switches; its `occupancy_for` is what `occupancy_texture` holds.
    volume: VolumeState,
    /// Per volume texture, the device's answer to whether there was room for
    /// it, when that had not come by the time the upload returned: on WebGPU
    /// it comes through a promise. The volume is not drawn until both have
    /// come, since a texture there was no room for is invalid, and drawing it
    /// would invalidate the host's whole frame, its own UI included.
    volume_checks: [Option<LateCheck>; 2],
    /// An upload that returned `Ok` and was refused after all, with the bytes
    /// its volume took, for `take_late_upload_error`.
    volume_lost: Option<(VolumeUploadError, usize)>,
    /// A new volume being written a share a call
    /// (`upload_packed_volume_sliced`), and how far it has got. Nothing is
    /// drawn while it is written into the volume's own textures, which are
    /// part written; the volume there is, while it is written into textures
    /// of its own ([`SlicedUpload::staged`]).
    upload: Option<SlicedUpload>,
    /// What this device holds of a volume, asked once: its 3D limit, and
    /// whether it has `TEXTURE_FORMAT_16BIT_NORM` and `FLOAT32_FILTERABLE`
    /// (see `optional_features`).
    caps: VolumeCaps,
    /// The size the view is painted at, in pixels (see `set_volume_target`);
    /// how much smaller to render it is `volume.downscale`.
    volume_target: (u32, u32),
    /// The reduced-size render and what scales it up.
    lowres: Option<LowRes>,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    /// Whether `prepare_volume` rendered this frame at reduced size, for
    /// `paint_volume` to scale up instead of ray-marching.
    lowres_ready: bool,
    /// The adapter the device came from, for asking how much memory it has
    /// (see `set_adapter`).
    adapter: Option<wgpu::Adapter>,
    /// The format the pipelines were built for, which an offscreen render has
    /// to use too.
    target_format: wgpu::TextureFormat,
    /// The tile texture and readback buffer `capture_volume` renders through,
    /// made on the first capture and kept.
    capture_target: Option<CaptureTarget>,
    /// The capture under way, if one is.
    capture: Option<CaptureJob>,
}

/// A volume written into new textures a share a call: the volume, kept for
/// the calls to come, and where the writing has got to.
struct SlicedUpload {
    volume: Arc<PackedVolume>,
    cursor: UploadCursor,
    /// The textures it is written into when they are not the volume's own:
    /// the complete volume there is drawn meanwhile
    /// ([`Meanwhile::Previous`]), and these take its place once it is all
    /// written.
    staged: Option<Staged>,
}

/// What a volume texture must be for a layout: its size, format and number
/// of levels, and whether the texture there is not that
/// (`ImageRenderResources::texture_specs`).
#[derive(Clone, Copy)]
struct TextureSpec {
    size: (u32, u32, u32),
    format: wgpu::TextureFormat,
    levels: u32,
    stale: bool,
}

/// Textures a volume is written into beside the volume drawn, and the
/// device's answer to whether there was room for each, as
/// `volume_checks` holds the drawn one's.
struct Staged {
    textures: [wgpu::Texture; 2],
    checks: [Option<LateCheck>; 2],
    /// Each texture's, as `volume_leases`: given back with them, or taking
    /// the place of the volume's when they do.
    leases: [Lease; 2],
}

/// The 3D view rendered at reduced size, and the bind group that reads it.
struct LowRes {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    _lease: Lease,
}

/// One tile's worth of render target, and the buffer it is read back through.
struct CaptureTarget {
    texture: wgpu::Texture,
    buffer: wgpu::Buffer,
    /// Bytes per row in `buffer`: a tile's row padded to wgpu's copy alignment.
    padded_row: u32,
    _lease: Lease,
}

/// An off-screen capture under way, a tile at a time (see [`CAPTURE_TILE`]).
struct CaptureJob {
    width: u32,
    height: u32,
    /// The params it was asked for with, kept: the view's own may move on
    /// while the tiles are being rendered.
    params: VolumeParams,
    tiles: Vec<(u32, u32, u32, u32)>,
    /// The tile being rendered and read back; those before it are in `rgba`.
    next: usize,
    rgba: Vec<u8>,
    /// Set by the map callback when the tile's readback has landed (or
    /// failed). `None` while it is on its way.
    mapped: Arc<Mutex<Option<Result<(), String>>>>,
    /// Whether the first tile has been submitted: held back while the device
    /// has not yet said there was room for the volume (`volume_checks`).
    started: bool,
}

impl ImageRenderResources {
    /// Build every pipeline, texture and buffer on `device`. `target_format` is
    /// the format of the color attachment the host will later paint into — the
    /// pipelines are compiled against it, so it must match the render pass.
    ///
    /// Both handles are kept (cheap refcounted clones); the host does not need
    /// to hand them back on later calls.
    ///
    /// Its GPU memory is leased from a ledger of its own
    /// ([`ImageRenderer::gpu_ledger`]); [`with_ledger`](Self::with_ledger)
    /// leases from one the host made.
    pub fn new(gpu: wgpu::Device, queue: wgpu::Queue, target_format: wgpu::TextureFormat) -> Self {
        Self::with_ledger(gpu, queue, target_format, Arc::default())
    }

    /// [`new`](Self::new), leasing what it makes from `ledger`: one made
    /// before the renderer, for the device's other users (a registration, an
    /// atlas) to lease from under classes of their own.
    ///
    /// # Panics
    ///
    /// When another renderer leases from `ledger`: a ledger is one
    /// renderer's ([`GpuLedger::claim_for_renderer`]).
    pub fn with_ledger(
        gpu: wgpu::Device,
        queue: wgpu::Queue,
        target_format: wgpu::TextureFormat,
        ledger: Arc<GpuLedger>,
    ) -> Self {
        let _claim = ledger.claim_for_renderer();
        let device = &gpu;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("FastTIFFcomposite shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::composite_wgsl().into()),
        });

        let mut layout_entries = vec![wgpu::BindGroupLayoutEntry {
            binding: binding::PARAMS,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(std::mem::size_of::<CompositeParams>() as u64),
            },
            count: None,
        }];
        layout_entries.push(wgpu::BindGroupLayoutEntry {
            binding: binding::LUT,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        });
        layout_entries.push(wgpu::BindGroupLayoutEntry {
            binding: binding::SAMPLER,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
        for c in 0..MAX_CHANNELS as u32 {
            layout_entries.push(int_texture_entry(binding::INT_TEXTURE + c));
        }
        for c in 0..MAX_CHANNELS as u32 {
            layout_entries.push(float_texture_entry(binding::FLOAT_TEXTURE + c));
        }
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("FastTIFFbind group layout"),
            entries: &layout_entries,
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("FastTIFFpipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("FastTIFFcomposite pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(target_format.into())],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FastTIFFparams"),
            size: std::mem::size_of::<CompositeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // 1x1 placeholder textures to start; resized via `ensure_size`.
        let channel_textures = std::array::from_fn(|i| {
            create_int_texture(
                device,
                1,
                1,
                wgpu::TextureFormat::R16Uint,
                &format!("FastTIFFchannel {i}"),
            )
        });
        let channel_ftextures = std::array::from_fn(|i| {
            create_float_texture(device, 1, 1, &format!("FastTIFFchannel-f {i}"))
        });
        let lut_texture = create_lut_texture(device);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("FastTIFFlut sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let bind_group = build_bind_group(
            device,
            &bind_group_layout,
            &uniform_buffer,
            &channel_textures,
            &channel_ftextures,
            &lut_texture,
            &sampler,
        );

        let volume = create_volume_resources(device, target_format, &lut_texture, &sampler);
        let (blit_pipeline, blit_bind_group_layout) = create_blit_pipeline(device, target_format);
        // The channel textures and the volume's are placeholders: nothing.
        let frame_lease = ledger.lease(Class::Frame2d, 0);
        let _lut_lease = ledger.lease(Class::Shared, texture_bytes(&lut_texture));
        let volume_leases = [(); 2].map(|()| ledger.lease(Class::Volume, 0));
        let occupancy_lease = ledger.lease(Class::Volume, 0);
        let limits = device.limits();
        let caps = VolumeCaps {
            max_3d_size: limits.max_texture_dimension_3d,
            unorm16: device
                .features()
                .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM),
            // Asked for where the adapter has it (see `optional_features`),
            // for the volumes a half float cannot hold. Missing on many
            // mobile GPUs and most browsers, and a half float holds a volume
            // normalized to about 0..=1 well enough, so float volumes are half
            // floats on every device.
            float32: device
                .features()
                .contains(wgpu::Features::FLOAT32_FILTERABLE),
            half_floats: true,
        };

        Self {
            device: gpu.clone(),
            queue,
            pipeline,
            bind_group_layout,
            bind_group,
            uniform_buffer,
            channel_textures,
            channel_ftextures,
            lut_texture,
            sampler,
            channels: ChannelAllocation::default(),
            pending_image: None,
            given_back: None,
            max_2d: limits.max_texture_dimension_2d,
            ledger,
            _claim,
            frame_lease,
            _lut_lease,
            volume_pipeline: volume.pipeline,
            volume_bind_group_layout: volume.layout,
            volume_bind_group: volume.bind_group,
            volume_uniform_buffer: volume.uniform_buffer,
            volume_textures: volume.textures,
            occupancy_texture: volume.occupancy,
            volume_leases,
            occupancy_lease,
            volume: VolumeState::default(),
            volume_checks: [None, None],
            volume_lost: None,
            upload: None,
            caps,
            volume_target: (0, 0),
            lowres: None,
            blit_pipeline,
            blit_bind_group_layout,
            lowres_ready: false,
            adapter: None,
            target_format,
            capture_target: None,
            capture: None,
        }
    }

    // --- 3D volume ---------------------------------------------------------

    /// Hand over the adapter the device came from, so the renderer can ask
    /// the driver how much GPU memory there is
    /// ([`ImageRenderer::gpu_headroom`]). Optional: without it the answer is
    /// "unknown".
    pub fn set_adapter(&mut self, adapter: wgpu::Adapter) {
        self.adapter = Some(adapter);
    }

    /// Drop the volume: placeholders in its place, the occupancy texture's
    /// included, and nothing bound that a failed upload left half made.
    fn clear_volume(&mut self) {
        for (t, label) in ["FastTIFFvol a", "FastTIFFvol b"].into_iter().enumerate() {
            self.volume_textures[t] = create_volume_texture(
                &self.device,
                (1, 1, 1),
                wgpu::TextureFormat::R8Unorm,
                1,
                label,
            );
            self.volume_leases[t].resize(0);
            write_volume_region(
                &self.queue,
                &self.volume_textures[t],
                0,
                (1, 1),
                1,
                0,
                1,
                &[0],
            );
        }
        // Nothing reads it until the next volume's is worked out, which
        // makes it again at that volume's brick grid.
        self.occupancy_texture = create_volume_texture(
            &self.device,
            (1, 1, 1),
            wgpu::TextureFormat::R8Unorm,
            1,
            "FastTIFFvol occupancy",
        );
        self.occupancy_lease.resize(0);
        self.volume.forget();
        self.volume_checks = [None, None];
        self.upload = None;
        self.rebuild_volume_bind_group();
    }

    /// Whether the volume is ready for a capture: the device has said there
    /// was room for it ([`settle_volume_checks`](Self::settle_volume_checks)),
    /// and it is all written (no [`upload`](Self::upload) under way, of it
    /// or of the next).
    fn volume_ready(&mut self) -> bool {
        self.settle_volume_checks() && self.upload.is_none()
    }

    /// Whether the volume may be drawn: the device has said there was room
    /// for it, and it is not being written into (an [`upload`](Self::upload)
    /// into textures of its own, beside it, leaves it whole).
    fn volume_drawable(&mut self) -> bool {
        self.settle_volume_checks() && self.drawn_whole()
    }

    /// Whether there is a volume, and nothing is being written into its own
    /// textures. With none, given back or never handed over, the textures
    /// are placeholders, and nothing is drawn of them.
    fn drawn_whole(&self) -> bool {
        self.volume.layout.is_some() && self.upload.as_ref().is_none_or(|up| up.staged.is_some())
    }

    /// Collect the answers of [`volume_checks`](Self::volume_checks), and of
    /// a volume's being written beside it ([`Staged::checks`]), that have
    /// come. A refusal of either drops every volume, as a failed upload
    /// does, and is kept for `take_late_upload_error` with the bytes of the
    /// volume refused. Returns whether every answer about the volume drawn
    /// is in.
    fn settle_volume_checks(&mut self) -> bool {
        let staged = self
            .upload
            .as_mut()
            .and_then(|up| Some((up.volume.layout.total_bytes(), up.staged.as_mut()?)));
        let (staged_bytes, staged_checks) = match staged {
            Some((bytes, staged)) => (bytes, Some(&mut staged.checks)),
            None => (0, None),
        };
        let mut refused = None;
        let drawn = self.volume_checks.iter_mut().map(|c| (c, false));
        let beside = staged_checks
            .into_iter()
            .flat_map(|checks| checks.iter_mut().map(|c| (c, true)));
        for (check, staged) in drawn.chain(beside) {
            let answer = check
                .as_ref()
                .and_then(|c| c.lock().ok().and_then(|a| a.clone()));
            match answer {
                None => {}
                Some(None) => *check = None,
                Some(Some(why)) => refused = Some((why, staged)),
            }
        }
        if let Some((why, staged)) = refused {
            let bytes = if staged {
                staged_bytes
            } else {
                self.volume_leases.iter().map(Lease::bytes).sum::<u64>() as usize
            };
            self.clear_volume();
            self.volume_lost = Some((VolumeUploadError::OutOfMemory(why), bytes));
        }
        self.volume_checks.iter().all(Option::is_none)
    }

    /// Rebuild the volume bind group after a texture was recreated.
    fn rebuild_volume_bind_group(&mut self) {
        self.volume_bind_group = build_volume_bind_group(
            &self.device,
            &self.volume_bind_group_layout,
            &self.volume_uniform_buffer,
            &self.volume_textures,
            &self.occupancy_texture,
            &self.lut_texture,
            &self.sampler,
        );
    }

    /// Work out which bricks can be seen under the current params, if that
    /// changed, and upload it.
    fn refresh_occupancy(&mut self) {
        let Some(occ) = self.volume.stale_occupancy() else {
            return;
        };
        let (bx, by, bz) = occ.dims;
        let want = wgpu::Extent3d {
            width: bx,
            height: by,
            depth_or_array_layers: bz,
        };
        if self.occupancy_texture.size() != want {
            self.occupancy_texture = create_volume_texture(
                &self.device,
                (bx, by, bz),
                wgpu::TextureFormat::R8Unorm,
                1,
                "FastTIFFvol occupancy",
            );
            self.rebuild_volume_bind_group();
        }
        self.occupancy_lease.resize(occ.bytes.len() as u64);
        write_volume_level(
            &self.queue,
            &self.occupancy_texture,
            0,
            (bx, by, bz),
            1,
            &occ.bytes,
        );
        self.volume.occupancy_for = Some(occ.vis);
    }

    /// Marshal the stashed params into the volume uniform buffer for a
    /// full-size render. Kept for a host that does not reduce the view: it is
    /// [`prepare_volume`] with nothing to record. No-op until
    /// `set_volume_params` has run.
    ///
    /// [`prepare_volume`]: Self::prepare_volume
    pub fn write_volume_uniform(&mut self) {
        self.lowres_ready = false;
        self.settle_volume_checks();
        if let Some(p) = self.volume.params {
            self.write_volume_uniform_with(&p, self.volume_target.1);
        }
    }

    /// Get the frame ready: marshal the params into the uniform buffer and,
    /// when `set_volume_target` asked for a reduced render, record that render
    /// into `encoder` (it then runs ahead of the host's own pass, which
    /// [`paint_volume`] scales it into). Under egui_wgpu this is the
    /// callback's `prepare`, with the encoder it is handed.
    ///
    /// [`paint_volume`]: Self::paint_volume
    pub fn prepare_volume(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.lowres_ready = false;
        if !self.volume_drawable() {
            return;
        }
        let Some(p) = self.volume.params else { return };
        let (w, h) = self.volume_target;
        let f = self.volume.downscale;
        if f <= 1 || w == 0 || h == 0 {
            self.write_volume_uniform_with(&p, h);
            return;
        }
        let size = (w.div_ceil(f).max(1), h.div_ceil(f).max(1));
        self.write_volume_uniform_with(&p, size.1);
        self.ensure_lowres(size);
        let lowres = self.lowres.as_ref().expect("made above");
        let view = lowres.texture.create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("FastTIFFvolume reduced"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.volume_pipeline);
        pass.set_bind_group(0, &self.volume_bind_group, &[]);
        pass.draw(0..6, 0..1);
        drop(pass);
        self.lowres_ready = true;
    }

    /// The reduced-size render target, `size` pixels, made or remade to fit.
    fn ensure_lowres(&mut self, size: (u32, u32)) {
        let fits = self.lowres.as_ref().is_some_and(|l| {
            let s = l.texture.size();
            (s.width, s.height) == size
        });
        if fits {
            return;
        }
        // The old one let go of first, so the two are never on the books
        // together.
        self.lowres = None;
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("FastTIFFvolume reduced"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("FastTIFFvolume reduced bind group"),
            layout: &self.blit_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.lowres = Some(LowRes {
            _lease: self.ledger.lease(Class::Capture, texture_bytes(&texture)),
            texture,
            bind_group,
        });
    }

    /// Marshal `p` + the interp mode and the accelerations into the volume
    /// uniform buffer, for a render `height` pixels tall (0: not known, and
    /// then no coarser mip level is read).
    fn write_volume_uniform_with(&self, p: &VolumeParams, height: u32) {
        let mut gpu = VolParamsGpu {
            channels: [[0.0; 4]; MAX_CHANNELS],
            cam_eye: [p.eye[0], p.eye[1], p.eye[2], 0.0],
            cam_forward: [p.forward[0], p.forward[1], p.forward[2], 0.0],
            cam_right: [p.right[0], p.right[1], p.right[2], 0.0],
            cam_up: [p.up[0], p.up[1], p.up[2], 0.0],
            box_he: [p.box_he[0], p.box_he[1], p.box_he[2], 0.0],
            misc: [p.tan_half_fov, p.aspect, p.density, p.iso],
            gain: [p.brightness, 0.0, 0.0, 0.0],
            modes: [
                p.num_channels,
                p.render_mode.shader_mode(),
                self.volume.interp.shader_mode(),
                p.max_steps,
            ],
            accel: self.volume.accel(p, height),
        };
        for c in 0..MAX_CHANNELS {
            gpu.channels[c] = [
                p.windows[c * 2],
                p.windows[c * 2 + 1],
                p.enabled[c],
                p.albedo_t[c],
            ];
        }
        self.queue
            .write_buffer(&self.volume_uniform_buffer, 0, bytemuck::bytes_of(&gpu));
    }

    /// Draw the volume into the host's pass: the ray-march itself, or — when
    /// `prepare_volume` rendered a reduced picture this frame — that picture,
    /// scaled up to fill the pass's viewport.
    pub fn paint_volume(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        // Nothing until the device has said there was room for the volume
        // (see `volume_checks`), which `prepare_volume` waits for, nor while
        // it is part written.
        if self.volume.params.is_none()
            || self.volume_checks.iter().any(Option::is_some)
            || !self.drawn_whole()
        {
            return;
        }
        if let (true, Some(lowres)) = (self.lowres_ready, &self.lowres) {
            render_pass.set_pipeline(&self.blit_pipeline);
            render_pass.set_bind_group(0, &lowres.bind_group, &[]);
            render_pass.draw(0..3, 0..1);
            return;
        }
        render_pass.set_pipeline(&self.volume_pipeline);
        render_pass.set_bind_group(0, &self.volume_bind_group, &[]);
        render_pass.draw(0..6, 0..1);
    }

    /// Render the job's next tile into the tile texture, copy it to the
    /// readback buffer and start mapping it.
    fn submit_capture_tile(&mut self) {
        let Some(job) = self.capture.as_mut() else {
            return;
        };
        job.started = true;
        let job = &*job;
        let tile = job.tiles[job.next];
        let params = tile_params(&job.params, (job.width, job.height), tile);
        let mapped = Arc::clone(&job.mapped);
        let (_, _, w, h) = tile;
        // This tile's uniform, ahead of its submit. The view's own paint
        // writes the uniform again before its draw, from its own params.
        self.write_volume_uniform_with(&params, h);

        let target = self.capture_target.as_ref().expect("made with the job");
        let view = target.texture.create_view(&Default::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("volume capture"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("volume capture"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            // An edge tile is drawn into the corner of the tile texture, at
            // its own size, so its pixels are the picture's pixels.
            pass.set_viewport(0.0, 0.0, w as f32, h as f32, 0.0, 1.0);
            pass.set_pipeline(&self.volume_pipeline);
            pass.set_bind_group(0, &self.volume_bind_group, &[]);
            pass.draw(0..6, 0..1);
        }
        encoder.copy_texture_to_buffer(
            target.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &target.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(target.padded_row),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        *mapped.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let slot = Arc::clone(&mapped);
        target
            .buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                *slot.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(result.map_err(|e| e.to_string()));
            });
    }

    fn create_capture_target(&self) -> CaptureTarget {
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("volume capture tile"),
            size: wgpu::Extent3d {
                width: CAPTURE_TILE,
                height: CAPTURE_TILE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let padded_row = (CAPTURE_TILE * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("volume capture readback"),
            size: padded_row as u64 * CAPTURE_TILE as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        CaptureTarget {
            // The tile: the readback buffer is mapped for reading, the
            // host's memory, not the GPU's.
            _lease: self.ledger.lease(Class::Capture, texture_bytes(&texture)),
            texture,
            buffer,
            padded_row,
        }
    }

    /// Draw the composited image into the host's pass, which the host has
    /// given the image's on-screen rect as its viewport.
    pub fn paint(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.draw(0..6, 0..1);
    }
}

/// Each channel's integer and float texture.
type TexturePairs = ([wgpu::Texture; MAX_CHANNELS], [wgpu::Texture; MAX_CHANNELS]);

struct ImageTextures {
    layout: ChannelAllocation,
    int: [wgpu::Texture; MAX_CHANNELS],
    float: [wgpu::Texture; MAX_CHANNELS],
    /// What they take ([`ChannelAllocation::resident_bytes`]), from when
    /// they are made: the old textures' while both are in memory, until
    /// these are installed in their place.
    lease: Lease,
}

impl ImageTextures {
    fn new(device: &wgpu::Device, layout: ChannelAllocation, ledger: &Arc<GpuLedger>) -> Self {
        let want = layout.textures();
        let int = std::array::from_fn(|c| {
            // R8Uint or R16Uint, both sampled through the same
            // `texture_2d<u32>`.
            let (w, h) = want[c].int_size;
            let format = if want[c].int_8bit {
                wgpu::TextureFormat::R8Uint
            } else {
                wgpu::TextureFormat::R16Uint
            };
            create_int_texture(device, w, h, format, &format!("FastTIFFchannel {c}"))
        });
        let float = std::array::from_fn(|c| {
            let (w, h) = want[c].float_size;
            create_float_texture(device, w, h, &format!("FastTIFFchannel-f {c}"))
        });
        let lease = ledger.lease(Class::Frame2d, layout.resident_bytes());
        Self {
            layout,
            int,
            float,
            lease,
        }
    }
}

impl ImageRenderResources {
    /// Bind `textures` in the place of the channel textures there, whose
    /// lease goes with them; returned, integer and float, as nothing binds
    /// them now.
    fn install_image(&mut self, textures: ImageTextures) -> TexturePairs {
        self.channels = textures.layout;
        let int = std::mem::replace(&mut self.channel_textures, textures.int);
        let float = std::mem::replace(&mut self.channel_ftextures, textures.float);
        self.frame_lease = textures.lease;
        self.bind_group = build_bind_group(
            &self.device,
            &self.bind_group_layout,
            &self.uniform_buffer,
            &self.channel_textures,
            &self.channel_ftextures,
            &self.lut_texture,
            &self.sampler,
        );
        (int, float)
    }

    /// Wait until the GPU has done the work submitted so far, which frees
    /// what was destroyed or dropped meanwhile: wgpu frees a texture only
    /// once the submissions that used it are known to be done, at a later
    /// submit or here. Nothing in a browser, where the device is polled for
    /// us.
    ///
    /// All of it: the device's other users (a registration's compute
    /// batches, on a device shared with TurboReg or suite2p) submit to the
    /// same queue, so the UI thread can wait here for one of their batches.
    /// Hence only where a figure or an allocation turns on it: before the
    /// driver is asked (FastTIFF's viewer asks once a layout and once a
    /// volume generation) and before a volume's textures are made again. Textures made in the place of 2D
    /// ones given back wait only for the work that could have drawn those
    /// ([`make_room`](Self::make_room)).
    fn wait_idle(&self) {
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
    }

    /// Before textures are made: wait until the GPU has freed the 2D
    /// textures given back ([`given_back`](Self::given_back)), so the two
    /// are never in memory together. Only for the work submitted before they
    /// were given back, which a frame or two later is long done, so that
    /// returning to a view costs no wait.
    fn make_room(&mut self) {
        if let Some(index) = self.given_back.take() {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            });
        }
    }
}

impl ImageRenderer for ImageRenderResources {
    fn max_2d_texture_size(&self) -> u32 {
        self.max_2d
    }

    fn ensure_size(&mut self, width: u32, height: u32, kinds: &[ChannelKind]) {
        let mut layout = self.channels;
        if layout.update(width, height, kinds) {
            self.pending_image = None;
            if layout.resident_bytes() > 0 {
                self.make_room();
            }
            self.install_image(ImageTextures::new(&self.device, layout, &self.ledger));
        }
    }

    /// Placeholders bound, and the textures there and any still waiting on
    /// the device's word destroyed. Not waited on: wgpu frees them once the
    /// work that drew them is known to be done, at a later frame's submit,
    /// [`gpu_headroom`](ImageRenderer::gpu_headroom), or textures made in
    /// their place, which wait for it first. So giving them back costs no
    /// wait where nothing follows, as on returning to the 3D view with its
    /// volume kept.
    fn release_image(&mut self) {
        let pending = self.pending_image.take();
        if self.channels == ChannelAllocation::default() && pending.is_none() {
            return;
        }
        let placeholders =
            ImageTextures::new(&self.device, ChannelAllocation::default(), &self.ledger);
        let (int, float) = self.install_image(placeholders);
        let pending = pending.map(|p| (p.0.int, p.0.float));
        for (int, float) in std::iter::once((int, float)).chain(pending) {
            for texture in int.iter().chain(&float) {
                texture.destroy();
            }
        }
        // Submitted after every submission that could have drawn them: done,
        // they are freed. Nothing to submit, so this costs a fence signal,
        // and frees at once what is done already.
        self.given_back = Some(self.queue.submit([]));
    }

    fn try_ensure_size(
        &mut self,
        width: u32,
        height: u32,
        kinds: &[ChannelKind],
    ) -> std::task::Poll<Result<(), String>> {
        use std::task::Poll;
        let mut layout = self.channels;
        if !layout.update(width, height, kinds) {
            return Poll::Ready(Ok(()));
        }
        if let Some(pending) = self.pending_image.take() {
            if pending.0.layout == layout {
                let answer = pending.1.lock().unwrap_or_else(|e| e.into_inner()).take();
                match answer {
                    None => {
                        self.pending_image = Some(pending);
                        return Poll::Pending;
                    }
                    Some(Some(why)) => return Poll::Ready(Err(why)),
                    Some(None) => {
                        self.install_image(pending.0);
                        return Poll::Ready(Ok(()));
                    }
                }
            }
        }
        if layout.resident_bytes() > 0 {
            self.make_room();
        }
        // An allocation that runs out of memory returns an invalid texture.
        // Check before creating views, binding, or writing any of the planes.
        let scope = OutOfMemoryScope::push(&self.device);
        let textures = ImageTextures::new(&self.device, layout, &self.ledger);
        match scope.pop() {
            Ok(None) => {
                self.install_image(textures);
                Poll::Ready(Ok(()))
            }
            Ok(Some(check)) => {
                self.pending_image = Some(Box::new((textures, check)));
                Poll::Pending
            }
            Err(why) => Poll::Ready(Err(why)),
        }
    }

    fn upload_channel_u8(&mut self, channel: usize, width: u32, height: u32, samples: &[u8]) {
        if channel >= MAX_CHANNELS {
            return;
        }
        write_channel(
            &self.queue,
            &self.channel_textures[channel],
            (width, height),
            1,
            samples,
        );
    }

    fn upload_channel_u16(&mut self, channel: usize, width: u32, height: u32, samples: &[u16]) {
        if channel >= MAX_CHANNELS {
            return;
        }
        write_channel(
            &self.queue,
            &self.channel_textures[channel],
            (width, height),
            2,
            bytemuck::cast_slice(samples),
        );
    }

    fn upload_channel_f32(&mut self, channel: usize, width: u32, height: u32, samples: &[f32]) {
        if channel >= MAX_CHANNELS {
            return;
        }
        write_channel(
            &self.queue,
            &self.channel_ftextures[channel],
            (width, height),
            4,
            bytemuck::cast_slice(samples),
        );
    }

    /// Into layer `channel` of the LUT texture array.
    fn upload_lut(&mut self, channel: usize, lut: &Lut) {
        if channel >= MAX_CHANNELS {
            return;
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.lut_texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: channel as u32,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &uniforms::lut_rgba(lut),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(LUT_WIDTH * 4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: LUT_WIDTH,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    }

    /// In one write of the uniform buffer.
    fn set_params(
        &mut self,
        channels: &[ChannelUniform],
        num_channels: u32,
        uv_offset: [f32; 2],
        uv_scale: [f32; 2],
    ) {
        let block = CompositeParams::new(channels, num_channels, uv_offset, uv_scale);
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&block));
    }

    /// Every texture the renderer makes but the 1x1 placeholders, by the
    /// bytes their formats pack (see `texture_bytes`), and a capture's
    /// readback buffer.
    fn gpu_ledger(&self) -> &Arc<GpuLedger> {
        &self.ledger
    }

    /// Asks `VK_EXT_memory_budget` on Vulkan and DXGI on DX12 (see
    /// [`crate::vram`]), through the adapter handed over with
    /// [`set_adapter`](ImageRenderResources::set_adapter): `None` without
    /// one, on Metal and in the browser, which have no way to ask, and for an
    /// integrated GPU. Waits on the GPU first: a texture dropped or given
    /// back ([`release_image`](ImageRenderer::release_image)) since the last
    /// frame's submit is still the driver's to count until then.
    fn gpu_headroom(&self) -> Option<u64> {
        let adapter = self.adapter.as_ref()?;
        self.wait_idle();
        Some(crate::vram::wgpu_budget(adapter)?.headroom())
    }
}

impl VolumeRenderer for ImageRenderResources {
    /// 8-bit as 8-bit; 16-bit as a 16-bit unorm when the device has
    /// `TEXTURE_FORMAT_16BIT_NORM` (see [`optional_features`]) and as a half
    /// float when it has not; float always as a half float; wide float as a
    /// full float when the device has `FLOAT32_FILTERABLE`, else as a half
    /// float.
    fn volume_caps(&self) -> VolumeCaps {
        self.caps
    }

    /// Textures whose size and format are unchanged (a 4D timepoint step) are
    /// refilled in place; the bind group is only rebuilt when one was
    /// recreated. Each texture is made inside an out-of-memory error scope of
    /// its own, checked before anything is written to it, and every 32 MB of
    /// a level is submitted before the next is written.
    fn upload_packed_volume(&mut self, volume: &PackedVolume) -> Result<(), VolumeUploadError> {
        self.check_volume(volume)?;
        self.upload = None;
        self.begin_volume(volume)?;
        let targets = self.volume_textures.clone();
        self.write_volume(&targets, volume, &mut UploadCursor::default(), u64::MAX);
        self.volume_written();
        Ok(())
    }

    /// The textures made, when they are new, as
    /// [`upload_packed_volume`](VolumeRenderer::upload_packed_volume) makes
    /// them, then written a share at a time: up to `max_bytes` a call, in
    /// slabs of at most 32 MB, each submitted as it is written. A refill of
    /// the textures there, holding a complete volume, is one call. Drawn
    /// meanwhile ([`Meanwhile::Previous`]), the complete volume keeps its
    /// textures, and the new ones are made beside them, each in an
    /// out-of-memory scope of its own as theirs were; the old go when the
    /// new are all written and the device has said there was room for them,
    /// which on WebGPU can be a call or more later (`More` until then).
    fn upload_packed_volume_sliced(
        &mut self,
        volume: &Arc<PackedVolume>,
        max_bytes: u64,
        meanwhile: Meanwhile,
    ) -> Result<UploadProgress, VolumeUploadError> {
        if self.upload.is_some() {
            // The device may have said by now that there was no room for the
            // textures being written (WebGPU). They are invalid then, and a
            // write to one is an error nothing catches, so nothing more is
            // written: the refusal is this call's answer.
            self.settle_volume_checks();
            if self.upload.is_none() {
                let (why, _) = self
                    .volume_lost
                    .take()
                    .expect("a refusal drops the upload and is kept");
                return Err(why);
            }
        }
        let going_on = self
            .upload
            .as_ref()
            .is_some_and(|up| Arc::ptr_eq(&up.volume, volume));
        if !going_on {
            // A volume refused here ends one part written as one taken does
            // (see `check_volume`).
            self.check_volume(volume)?;
            // Complete: recorded, all written, and the device has said there
            // was room for it.
            let complete = self.volume.layout.is_some()
                && self.drawn_whole()
                && self.volume_checks.iter().all(Option::is_none);
            let replaced = self.upload.take().is_some_and(|up| up.staged.is_none());
            let stale = self.texture_specs(&volume.layout).iter().any(|s| s.stale);
            let staged = if meanwhile == Meanwhile::Previous && complete && stale {
                Some(self.stage_volume(volume)?)
            } else {
                let made = self.begin_volume(volume)?;
                if !made && !replaced {
                    // The complete volume there, refilled whole: never two
                    // timepoints on screen at once.
                    let targets = self.volume_textures.clone();
                    self.write_volume(&targets, volume, &mut UploadCursor::default(), u64::MAX);
                    self.volume_written();
                    return Ok(UploadProgress::Done);
                }
                None
            };
            self.upload = Some(SlicedUpload {
                volume: Arc::clone(volume),
                cursor: UploadCursor::default(),
                staged,
            });
        }
        let mut up = self.upload.take().expect("under way");
        let targets = match &up.staged {
            Some(staged) => staged.textures.clone(),
            None => self.volume_textures.clone(),
        };
        self.write_volume(&targets, &up.volume, &mut up.cursor, max_bytes);
        if !up.cursor.done(&up.volume.layout) {
            self.upload = Some(up);
            return Ok(UploadProgress::More);
        }
        if let Some(staged) = up.staged.take() {
            if staged.checks.iter().any(Option::is_some) {
                // All written, but the device has yet to say there was room
                // for the new textures (WebGPU): the volume drawn stays until
                // it has, at a later call, rather than leave nothing to draw
                // meanwhile, or nothing at all if there was not.
                up.staged = Some(staged);
                self.upload = Some(up);
                return Ok(UploadProgress::More);
            }
            self.swap_in(staged, &up.volume);
        }
        self.volume_written();
        Ok(UploadProgress::Done)
    }

    fn release_volume(&mut self) {
        self.clear_volume();
    }

    fn take_late_upload_error(&mut self) -> Option<(VolumeUploadError, usize)> {
        self.settle_volume_checks();
        self.volume_lost.take()
    }

    fn volume_pending(&mut self) -> bool {
        !self.volume_ready()
    }

    /// A single linear sampler serves all three (nearest snaps to texel
    /// centres, cubic reconstructs in the shader), so no GPU state changes
    /// here.
    fn set_volume_interp(&mut self, interp: VolumeInterp) {
        self.volume.interp = interp;
    }

    fn set_volume_acceleration(&mut self, skip_empty: bool, mip_levels: bool) {
        self.volume.skip_empty = skip_empty;
        self.volume.mip_levels = mip_levels;
    }

    /// Set before [`prepare_volume`](ImageRenderResources::prepare_volume).
    /// Until it is set the size of a pixel is unknown, so the view renders
    /// full size and reads no coarser mip level than the finest.
    fn set_volume_target(&mut self, width: u32, height: u32, downscale: u32) {
        self.volume_target = (width, height);
        self.volume.downscale = downscale.max(1);
    }

    /// Stashed: they reach the GPU in
    /// [`prepare_volume`](ImageRenderResources::prepare_volume), which the
    /// host must call before
    /// [`paint_volume`](ImageRenderResources::paint_volume).
    fn set_volume_params(&mut self, params: VolumeParams) {
        self.volume.params = Some(params);
        self.refresh_occupancy();
    }

    /// The first tile starts here; [`take_volume_capture`] collects each as
    /// it lands and starts the next. A readback cannot be waited for in a
    /// browser, so a capture takes a frame or more a tile.
    ///
    /// [`take_volume_capture`]: VolumeRenderer::take_volume_capture
    fn capture_volume(&mut self, width: u32, height: u32) -> Result<(), String> {
        let params =
            self.volume
                .capture_params(width, height, self.max_2d, self.capture.is_some())?;
        // After the shared checks, where it was before the busy one: the
        // target format is fixed when the renderer is made, so no capture can
        // be under way when it does not read back, and the order of the two
        // never shows.
        if swizzle(self.target_format).is_none() {
            return Err(format!(
                "cannot read back a render in {:?}",
                self.target_format
            ));
        }
        if self.capture_target.is_none() {
            self.capture_target = Some(self.create_capture_target());
        }
        self.capture = Some(CaptureJob {
            width,
            height,
            params: VolumeParams {
                aspect: width as f32 / height as f32,
                ..params
            },
            tiles: capture_tiles(width, height),
            next: 0,
            rgba: vec![0; width as usize * height as usize * 4],
            mapped: Arc::new(Mutex::new(None)),
            started: false,
        });
        // Not before the device has said there was room for the volume, nor
        // while it is part written: `take_volume_capture` starts it then.
        if self.volume_ready() {
            self.submit_capture_tile();
        }
        Ok(())
    }

    /// Each call collects the tile that has landed and starts the next.
    fn take_volume_capture(&mut self) -> Option<Result<VolumeImage, String>> {
        if !self.capture.as_ref()?.started {
            if !self.volume_ready() {
                return None;
            }
            if self.volume.layout.is_none() {
                // Refused after its upload returned: gone, not black.
                self.capture = None;
                return Some(Err("the GPU had no room for the volume".into()));
            }
            self.submit_capture_tile();
            return None;
        }
        // Drives the map callback on native; in a browser the browser does.
        let _ = self.device.poll(wgpu::PollType::Poll);
        let job = self.capture.as_mut().expect("checked above");
        let result = job
            .mapped
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()?;
        if let Err(why) = result {
            self.capture = None;
            return Some(Err(format!("the render could not be read back: {why}")));
        }
        let target = self.capture_target.as_ref().expect("made with the job");
        let order = swizzle(self.target_format).expect("checked when captured");
        let (x, y, w, h) = job.tiles[job.next];
        let stride = job.width as usize * 4;
        {
            let data = target.buffer.slice(..).get_mapped_range();
            for (r, row) in data
                .chunks(target.padded_row as usize)
                .take(h as usize)
                .enumerate()
            {
                let at = (y as usize + r) * stride + x as usize * 4;
                let out = &mut job.rgba[at..at + w as usize * 4];
                for (o, px) in out
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(row.as_chunks::<4>().0)
                {
                    o.copy_from_slice(&[px[order[0]], px[order[1]], px[order[2]], 255]);
                }
            }
        }
        target.buffer.unmap();
        job.next += 1;
        if job.next < job.tiles.len() {
            self.submit_capture_tile();
            return None;
        }
        let job = self.capture.take().expect("checked above");
        Some(Ok(VolumeImage {
            width: job.width,
            height: job.height,
            rgba: job.rgba,
        }))
    }
}

impl ImageRenderResources {
    /// Whether `volume` can be uploaded here: its buffers the sizes its
    /// layout says, in a format and within the size this device holds. It
    /// ends a volume part written all the same: refused, that one's textures
    /// go back, as nothing more of it will be written.
    fn check_volume(&mut self, volume: &PackedVolume) -> Result<(), VolumeUploadError> {
        let checked = volume
            .check()
            .map_err(VolumeUploadError::Unsupported)
            .and_then(|()| self.caps.check(&volume.layout));
        if checked.is_err() {
            // Written into the volume's own textures, it leaves nothing
            // complete there; into textures of its own, the volume drawn
            // meanwhile stays.
            if self.upload.take().is_some_and(|up| up.staged.is_none()) {
                self.clear_volume();
            }
        }
        checked
    }

    /// Per volume texture, what a volume of `layout` needs of it, and
    /// whether the one there is not that.
    fn texture_specs(&self, layout: &crate::pack::VolumeLayout) -> [TextureSpec; 2] {
        std::array::from_fn(|t| {
            let (size, format, levels) = match layout.textures.get(t) {
                Some(tex) => (
                    layout.dims,
                    packed_format(layout.format, tex.components),
                    layout.levels,
                ),
                None => ((1, 1, 1), wgpu::TextureFormat::R8Unorm, 1),
            };
            let current = &self.volume_textures[t];
            let stale = current.size()
                != wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: size.2,
                }
                || current.format() != format
                || current.mip_level_count() != levels;
            TextureSpec {
                size,
                format,
                levels,
                stale,
            }
        })
    }

    /// Make the textures `volume` needs beside the volume's own, which go on
    /// being drawn, each inside an out-of-memory scope of its own, as
    /// [`begin_volume`](Self::begin_volume) makes them. On running out of
    /// memory these go, and so does the volume drawn: placeholders, and no
    /// volume, as there.
    fn stage_volume(&mut self, volume: &PackedVolume) -> Result<Staged, VolumeUploadError> {
        self.make_room();
        let layout = &volume.layout;
        let specs = self.texture_specs(layout);
        let mut textures = Vec::with_capacity(2);
        let mut checks = [None, None];
        for (
            t,
            &TextureSpec {
                size,
                format,
                levels,
                ..
            },
        ) in specs.iter().enumerate()
        {
            let scope = OutOfMemoryScope::push(&self.device);
            let texture = create_volume_texture(
                &self.device,
                size,
                format,
                levels,
                if t == 0 {
                    "FastTIFFvol a (next)"
                } else {
                    "FastTIFFvol b (next)"
                },
            );
            match scope.pop() {
                Ok(check) => checks[t] = check,
                Err(why) => {
                    drop(texture);
                    drop(textures);
                    self.clear_volume();
                    return Err(VolumeUploadError::OutOfMemory(why));
                }
            }
            if layout.textures.get(t).is_none() {
                write_volume_region(&self.queue, &texture, 0, (1, 1), 1, 0, 1, &[0]);
            }
            textures.push(texture);
        }
        let [a, b]: [wgpu::Texture; 2] = textures.try_into().expect("two made");
        Ok(Staged {
            textures: [a, b],
            checks,
            leases: std::array::from_fn(|t| {
                self.ledger.lease(Class::Volume, layout.texture_bytes(t))
            }),
        })
    }

    /// The volume written into `staged` takes the place of the one drawn,
    /// whose textures go, and is recorded as the volume, drawn once the
    /// device has said there was room for it (`volume_checks`).
    fn swap_in(&mut self, staged: Staged, volume: &PackedVolume) {
        let Staged {
            textures,
            checks,
            leases,
        } = staged;
        for old in std::mem::replace(&mut self.volume_textures, textures) {
            old.destroy();
        }
        // The old textures' leases go with them.
        self.volume_leases = leases;
        self.volume_checks = checks;
        self.volume.layout = Some(volume.layout.clone());
        self.volume.bricks = Some(volume.bricks.clone());
        self.volume.occupancy_for = None;
        self.rebuild_volume_bind_group();
    }

    /// Make the textures `volume` needs where the ones there are not that
    /// (another size, format or number of levels), and record it as the
    /// volume. Returns whether any was made: nothing of the volume is in
    /// them yet. On running out of memory every texture is a placeholder
    /// again, and there is no volume.
    fn begin_volume(&mut self, volume: &PackedVolume) -> Result<bool, VolumeUploadError> {
        let layout = &volume.layout;
        // Per texture, what it must be, and whether the one there is not that.
        let specs = self.texture_specs(layout);
        if specs.iter().any(|s| s.stale) {
            // Let go of the textures being replaced before asking for room for
            // their successors, and wait until the GPU has: the old volume and
            // the new are then never in memory together. A budget counts the
            // old one as free (`GpuLedger::grantable`), and holding both
            // would spend the margin it leaves.
            for (t, spec) in specs.iter().enumerate() {
                if spec.stale {
                    self.volume_textures[t].destroy();
                    self.volume_leases[t].resize(0);
                }
            }
            // Any 2D textures given back are freed with them.
            self.wait_idle();
            self.given_back = None;
        }

        let mut rebind = false;
        for (
            t,
            &TextureSpec {
                size,
                format,
                levels,
                stale,
            },
        ) in specs.iter().enumerate()
        {
            if stale {
                // Each texture made inside a scope of its own, and checked
                // before anything is written to it: a texture the device had
                // no room for comes back invalid, and writing to it would be a
                // validation error nothing catches, which wgpu treats as fatal.
                let scope = OutOfMemoryScope::push(&self.device);
                let texture = create_volume_texture(
                    &self.device,
                    size,
                    format,
                    levels,
                    if t == 0 {
                        "FastTIFFvol a"
                    } else {
                        "FastTIFFvol b"
                    },
                );
                match scope.pop() {
                    Ok(check) => self.volume_checks[t] = check,
                    Err(why) => {
                        drop(texture);
                        self.clear_volume();
                        return Err(VolumeUploadError::OutOfMemory(why));
                    }
                }
                self.volume_textures[t] = texture;
                self.volume_leases[t].resize(layout.texture_bytes(t));
                rebind = true;
                if layout.textures.get(t).is_none() {
                    write_volume_region(
                        &self.queue,
                        &self.volume_textures[t],
                        0,
                        (1, 1),
                        1,
                        0,
                        1,
                        &[0],
                    );
                }
            }
        }
        // Recorded now, though nothing of it may be written yet: the
        // textures hold its memory from here, as their leases say, and it is
        // what a refusal that comes late says was lost. It is not drawn until
        // it is all written.
        self.volume.layout = Some(layout.clone());
        self.volume.bricks = Some(volume.bricks.clone());
        self.volume.occupancy_for = None;
        if rebind {
            self.rebuild_volume_bind_group();
        }
        Ok(rebind)
    }

    /// Write the next share of `volume` from `cursor`, `budget` bytes of it
    /// at most (see [`UploadCursor::slabs`]), into `targets`, the textures
    /// [`begin_volume`](Self::begin_volume) or
    /// [`stage_volume`](Self::stage_volume) made for it: in z-slabs of at
    /// most [`UPLOAD_CHUNK_BYTES`], each submitted before the next is
    /// written (see [`write_volume_level`] for why).
    fn write_volume(
        &self,
        targets: &[wgpu::Texture; 2],
        volume: &PackedVolume,
        cursor: &mut UploadCursor,
        budget: u64,
    ) {
        let layout = &volume.layout;
        for slab in cursor.slabs(layout, budget, UPLOAD_CHUNK_BYTES as u64) {
            let (w, h, _) = layout.level_dims(slab.level);
            write_volume_region(
                &self.queue,
                &targets[slab.texture],
                slab.level,
                (w, h),
                layout.texel_bytes(slab.texture),
                slab.z,
                slab.depth,
                &volume.levels[slab.texture][slab.level as usize][slab.bytes],
            );
            self.queue.submit(std::iter::empty());
        }
    }

    /// The volume is all written: it may be drawn, once the device has said
    /// there was room for it, through the bricks the params let be seen.
    fn volume_written(&mut self) {
        self.upload = None;
        self.refresh_occupancy();
    }
}

/// Write a whole 2D channel texture: `width * height` samples of `bytes`
/// bytes each, row-major and tightly packed.
fn write_channel(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    (width, height): (u32, u32),
    bytes: u32,
    samples: &[u8],
) {
    let row = (width * bytes) as usize;
    let rows = (UPLOAD_CHUNK_BYTES / row.max(1)).max(1);
    for y in (0..height as usize).step_by(rows) {
        let end = (y + rows).min(height as usize);
        let count = (end - y) as u32;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: y as u32,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &samples[y * row..end * row],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * bytes),
                rows_per_image: Some(count),
            },
            wgpu::Extent3d {
                width,
                height: count,
                depth_or_array_layers: 1,
            },
        );
        if rows < height as usize {
            queue.submit(std::iter::empty());
        }
    }
}

fn int_texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn float_texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            // Read via textureLoad (no filtering), so `filterable: false` — this
            // keeps R32Float in core wgpu without the FLOAT32_FILTERABLE feature.
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn create_int_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn create_float_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    label: &str,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn create_lut_texture(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("FastTIFFlut array"),
        size: wgpu::Extent3d {
            width: LUT_WIDTH,
            height: 1,
            depth_or_array_layers: MAX_CHANNELS as u32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

/// What `texture` takes of the GPU's memory, every level of every layer, as
/// its format packs it: what it is leased for (see [`crate::budget`]).
fn texture_bytes(texture: &wgpu::Texture) -> u64 {
    let texel = u64::from(texture.format().block_copy_size(None).unwrap_or(4));
    let texels: u64 = (0..texture.mip_level_count())
        .map(|level| {
            let size = texture.size().mip_level_size(level, texture.dimension());
            u64::from(size.width) * u64::from(size.height) * u64::from(size.depth_or_array_layers)
        })
        .sum();
    texels * texel
}

fn build_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    channel_textures: &[wgpu::Texture; MAX_CHANNELS],
    channel_ftextures: &[wgpu::Texture; MAX_CHANNELS],
    lut_texture: &wgpu::Texture,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let channel_views: Vec<wgpu::TextureView> = channel_textures
        .iter()
        .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()))
        .collect();
    let fchannel_views: Vec<wgpu::TextureView> = channel_ftextures
        .iter()
        .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()))
        .collect();
    let lut_view = lut_texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });

    let mut entries = vec![
        wgpu::BindGroupEntry {
            binding: binding::PARAMS,
            resource: uniform_buffer.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: binding::LUT,
            resource: wgpu::BindingResource::TextureView(&lut_view),
        },
        wgpu::BindGroupEntry {
            binding: binding::SAMPLER,
            resource: wgpu::BindingResource::Sampler(sampler),
        },
    ];
    for (i, view) in channel_views.iter().enumerate() {
        entries.push(wgpu::BindGroupEntry {
            binding: binding::INT_TEXTURE + i as u32,
            resource: wgpu::BindingResource::TextureView(view),
        });
    }
    for (i, view) in fchannel_views.iter().enumerate() {
        entries.push(wgpu::BindGroupEntry {
            binding: binding::FLOAT_TEXTURE + i as u32,
            resource: wgpu::BindingResource::TextureView(view),
        });
    }

    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("FastTIFFbind group"),
        layout,
        entries: &entries,
    })
}

// --- 3D volume helpers -----------------------------------------------------

/// The texture format for a packed texture of `components` components stored
/// as `format`. One or two components keep their own; three or four are RGBA.
fn packed_format(format: TexelFormat, components: usize) -> wgpu::TextureFormat {
    use wgpu::TextureFormat as F;
    match (format, components) {
        (TexelFormat::Unorm8, 1) => F::R8Unorm,
        (TexelFormat::Unorm8, 2) => F::Rg8Unorm,
        (TexelFormat::Unorm8, _) => F::Rgba8Unorm,
        (TexelFormat::Unorm16, 1) => F::R16Unorm,
        (TexelFormat::Unorm16, 2) => F::Rg16Unorm,
        (TexelFormat::Unorm16, _) => F::Rgba16Unorm,
        (TexelFormat::Float16, 1) => F::R16Float,
        (TexelFormat::Float16, 2) => F::Rg16Float,
        (TexelFormat::Float16, _) => F::Rgba16Float,
        (TexelFormat::Float32, 1) => F::R32Float,
        (TexelFormat::Float32, 2) => F::Rg32Float,
        (TexelFormat::Float32, _) => F::Rgba32Float,
    }
}

/// What `create_volume_resources` makes.
struct VolumeResources {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    uniform_buffer: wgpu::Buffer,
    textures: [wgpu::Texture; 2],
    occupancy: wgpu::Texture,
}

/// Build the volume pipeline, its bind-group layout + initial (1x1x1 dummy)
/// bind group, and the uniform buffer. Reuses the 2D LUT texture + sampler.
fn create_volume_resources(
    device: &wgpu::Device,
    target_format: wgpu::TextureFormat,
    lut_texture: &wgpu::Texture,
    sampler: &wgpu::Sampler,
) -> VolumeResources {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("FastTIFFvolume shader"),
        source: wgpu::ShaderSource::Wgsl(shaders::volume_wgsl().into()),
    });

    let entries = [
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(std::mem::size_of::<VolParamsGpu>() as u64),
            },
            count: None,
        },
        volume_texture_entry(1),
        volume_texture_entry(2),
        volume_texture_entry(3),
        wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
    ];
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("FastTIFFvolume bind group layout"),
        entries: &entries,
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("FastTIFFvolume pipeline layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("FastTIFFvolume pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(target_format.into())],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("FastTIFFvolume params"),
        size: std::mem::size_of::<VolParamsGpu>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let placeholder = |label: &str| {
        create_volume_texture(device, (1, 1, 1), wgpu::TextureFormat::R8Unorm, 1, label)
    };
    let textures = [placeholder("FastTIFFvol a"), placeholder("FastTIFFvol b")];
    let occupancy = placeholder("FastTIFFvol occupancy");
    let bind_group = build_volume_bind_group(
        device,
        &layout,
        &uniform_buffer,
        &textures,
        &occupancy,
        lut_texture,
        sampler,
    );

    VolumeResources {
        pipeline,
        layout,
        bind_group,
        uniform_buffer,
        textures,
        occupancy,
    }
}

/// The pipeline that scales a reduced render of the view up into the host's
/// pass, and its bind-group layout (the render, a sampler).
fn create_blit_pipeline(
    device: &wgpu::Device,
    target_format: wgpu::TextureFormat,
) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("FastTIFFvolume blit shader"),
        source: wgpu::ShaderSource::Wgsl(shaders::blit_wgsl().into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("FastTIFFvolume blit bind group layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("FastTIFFvolume blit pipeline layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("FastTIFFvolume blit pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(target_format.into())],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    (pipeline, layout)
}

fn volume_texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            // Every volume format used here is filterable: the 8-bit unorms
            // and half floats in core, the 16-bit unorms under the
            // TEXTURE_FORMAT_16BIT_NORM feature they need anyway, and the
            // 32-bit floats of a wide float volume under FLOAT32_FILTERABLE,
            // which is what lets such a volume be one.
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

fn create_volume_texture(
    device: &wgpu::Device,
    (w, h, d): (u32, u32, u32),
    format: wgpu::TextureFormat,
    levels: u32,
    label: &str,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: d.max(1),
        },
        mip_level_count: levels.max(1),
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

/// Split large uploads into 2D row bands or 3D slabs to bound staging copies.
const UPLOAD_CHUNK_BYTES: usize = 32 << 20;

/// Write one whole mip `level` (`dims` texels of `texel` bytes, x fastest) of a
/// 3D texture, in z-slabs, each submitted before the next is written.
///
/// The submit is what bounds the staging memory: a write is copied into a
/// staging buffer that is only freed once a submit has carried it to the GPU,
/// so without one every slab of a large volume is staged at once — and a
/// staging buffer the device has no room for loses the device.
fn write_volume_level(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    level: u32,
    (w, h, d): (u32, u32, u32),
    texel: usize,
    data: &[u8],
) {
    let slice = w as usize * h as usize * texel;
    let per_chunk = (UPLOAD_CHUNK_BYTES / slice.max(1)).clamp(1, d.max(1) as usize);
    let mut z0 = 0usize;
    while z0 < d as usize {
        let zn = per_chunk.min(d as usize - z0);
        write_volume_region(
            queue,
            texture,
            level,
            (w, h),
            texel,
            z0 as u32,
            zn as u32,
            &data[z0 * slice..(z0 + zn) * slice],
        );
        queue.submit(std::iter::empty());
        z0 += zn;
    }
}

/// Write a z-slab of level `level` (`data` = `w*h*d` texels of `texel` bytes,
/// starting at `z0`) into a 3D texture.
#[allow(clippy::too_many_arguments)]
fn write_volume_region(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    level: u32,
    (w, h): (u32, u32),
    texel: usize,
    z0: u32,
    d: u32,
    data: &[u8],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: level,
            origin: wgpu::Origin3d { x: 0, y: 0, z: z0 },
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * texel as u32),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: d,
        },
    );
}

fn build_volume_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    textures: &[wgpu::Texture; 2],
    occupancy: &wgpu::Texture,
    lut_texture: &wgpu::Texture,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
    let (a, b, occ) = (view(&textures[0]), view(&textures[1]), view(occupancy));
    let lut_view = lut_texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("FastTIFFvolume bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&a),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&b),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&occ),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&lut_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// Where an out-of-memory answer that comes late is left: `None` until it
/// comes, then `Some(None)` for room and `Some(Some(why))` for none.
type LateCheck = std::sync::Arc<std::sync::Mutex<Option<Option<String>>>>;

/// Catches the device running out of memory while a texture is made, so the
/// upload can say so instead of the device being lost.
struct OutOfMemoryScope {
    guard: wgpu::ErrorScopeGuard,
}

impl OutOfMemoryScope {
    fn push(device: &wgpu::Device) -> Self {
        OutOfMemoryScope {
            guard: device.push_error_scope(wgpu::ErrorFilter::OutOfMemory),
        }
    }

    /// The device's answer: an error if there was no room. Natively it is
    /// there at once. WebGPU gives it through a promise, which resolves only
    /// once the page's code yields; then this returns where it will be left
    /// (see `volume_checks`).
    fn pop(self) -> Result<Option<LateCheck>, String> {
        use std::future::Future as _;
        let mut answer = Box::pin(self.guard.pop());
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        match answer.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(Some(e)) => Err(e.to_string()),
            std::task::Poll::Ready(None) => Ok(None),
            #[cfg(target_arch = "wasm32")]
            std::task::Poll::Pending => {
                let check = LateCheck::default();
                let slot = check.clone();
                wasm_bindgen_futures::spawn_local(async move {
                    let why = answer.await.map(|e| e.to_string());
                    if let Ok(mut slot) = slot.lock() {
                        *slot = Some(why);
                    }
                });
                Ok(Some(check))
            }
            // Never pending off the web: wgpu-core answers synchronously.
            #[cfg(not(target_arch = "wasm32"))]
            std::task::Poll::Pending => Ok(None),
        }
    }
}

/// Where red, green and blue sit in a pixel of `format`, for the formats a
/// render can be read back from. Both are 8-bit; an sRGB one holds the bytes
/// the screen shows, the same as a plain one does.
fn swizzle(format: wgpu::TextureFormat) -> Option<[usize; 3]> {
    use wgpu::TextureFormat as F;
    match format {
        F::Rgba8Unorm | F::Rgba8UnormSrgb => Some([0, 1, 2]),
        F::Bgra8Unorm | F::Bgra8UnormSrgb => Some([2, 1, 0]),
        _ => None,
    }
}

#[cfg(test)]
#[path = "wgpu_backend_tests.rs"]
mod tests;
