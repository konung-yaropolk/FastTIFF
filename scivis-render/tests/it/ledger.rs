//! What each backend leases from its GPU memory ledger: every texture it
//! makes but the 1x1 placeholders, as its format packs it, for as long as
//! it holds it, and nothing on a frame that keeps what it has; that a
//! ledger is one renderer's; and that what wgpu's gives back is free by the
//! time the driver is next asked.
//!
//! The ledger is what the host sizes the 2D view's textures and a volume
//! from, the free and used figures it shows, and what will size anything
//! else sharing the device. A backend that forgot a texture, or kept one it
//! dropped on the books, would size them all wrong with no picture showing
//! it. So each step here — a frame, a volume, another one written beside it
//! while it is drawn, a release, a reduced render, a capture — is held to the
//! bytes worked out from what the test asked for, and a run of frames that
//! change nothing to no change of the ledger.
//!
//! Skipped, with a message, without a GL context or a hardware wgpu adapter
//! (see `headless.rs`).

#![cfg(not(target_arch = "wasm32"))]

use crate::headless;
use crate::scene::{self, ALL, VIEWS};
use scivis_render::budget::{Class, GpuLedger, LedgerReport};
use scivis_render::pack::{BrickMaxima, PackedVolume, VolumeLayout};
use scivis_render::{
    ChannelKind, ImageRenderer as _, Meanwhile, UploadProgress, VolumeInterp, VolumeKind,
    VolumeRender, VolumeRenderer, MAX_CHANNELS,
};
use std::sync::Arc;

/// The LUT array: 256 RGBA8 texels a channel.
const LUTS: u64 = 256 * 4 * MAX_CHANNELS as u64;

/// What the 2D textures take for a `size` frame of `kinds`: each channel's
/// data texture the frame's size, at its kind's width. The other of its
/// pair, and both for a channel not there, are 1x1 placeholders, which are
/// not leased.
fn frame((w, h): (u32, u32), kinds: &[ChannelKind]) -> u64 {
    let n = w as u64 * h as u64;
    kinds
        .iter()
        .map(|kind| match kind {
            ChannelKind::Int8 => n,
            ChannelKind::Int16 => 2 * n,
            ChannelKind::Float => 4 * n,
        })
        .sum()
}

/// The occupancy texture of a volume of `dims`: a byte a brick.
fn occupancy(dims: (u32, u32, u32)) -> u64 {
    let (bx, by, bz) = BrickMaxima::grid(dims);
    bx as u64 * by as u64 * bz as u64
}

/// What [`scene::volume_as`]'s volume of `kind` takes on `r`: both packed
/// textures as `r` stores the kind, every level of them, and the occupancy
/// texture.
fn volume(r: &impl VolumeRenderer, kind: VolumeKind) -> u64 {
    let format = r.volume_caps().texel_format(kind);
    let layout = VolumeLayout::new(scene::DIMS, MAX_CHANNELS, format);
    layout.total_bytes() as u64 + occupancy(scene::DIMS)
}

/// That `ledger` holds `frame_2d` bytes of 2D textures, `volume` of volume
/// and `capture` of render targets, the LUTs, and nothing else.
#[track_caller]
fn holds(ledger: &GpuLedger, what: &str, frame_2d: u64, volume: u64, capture: u64) -> LedgerReport {
    let report = ledger.report();
    let want = [frame_2d, volume, 0, 0, capture, LUTS];
    let got = Class::ALL.map(|c| report.used(c));
    assert_eq!(got, want, "{what}: {report}");
    report
}

/// The scene's 8-bit volume a voxel in two each way, packed as `r` stores
/// it: a volume of another size, which needs textures of its own.
fn halved(r: &impl VolumeRenderer) -> Arc<PackedVolume> {
    let (w, h, d) = scene::DIMS;
    let half = (w / 2, h / 2, d / 2);
    let channels: Vec<(VolumeKind, Vec<u8>)> = scene::volume_as(VolumeKind::U8)
        .into_iter()
        .map(|(kind, voxels)| {
            let mut out = Vec::with_capacity((half.0 * half.1 * half.2) as usize);
            for z in 0..half.2 {
                for y in 0..half.1 {
                    for x in 0..half.0 {
                        out.push(voxels[((2 * z * h + 2 * y) * w + 2 * x) as usize]);
                    }
                }
            }
            (kind, out)
        })
        .collect();
    let format = r.volume_caps().texel_format(VolumeKind::U8);
    let borrowed: Vec<(VolumeKind, &[u8])> =
        channels.iter().map(|(k, b)| (*k, b.as_slice())).collect();
    Arc::new(PackedVolume::from_channels(half, &borrowed, format))
}

/// The steps both backends take alike, from a renderer just made: a frame,
/// frames that change nothing, a volume, frames of it, another volume, one
/// of another size written beside it while it is drawn, and a release.
/// `paint_2d` and `paint_3d` draw a frame as the host would.
fn a_frame_and_some_volumes<R: VolumeRenderer>(
    r: &mut R,
    paint_2d: impl Fn(&mut R),
    paint_3d: impl Fn(&mut R),
) {
    let ledger = Arc::clone(r.gpu_ledger());
    let made = holds(&ledger, "as made", 0, 0, 0);

    let channels = scene::image();
    let size = (scene::W, scene::H);
    let kinds: Vec<ChannelKind> = channels
        .iter()
        .map(|c| match c.samples {
            scene::Samples::U8(_) => ChannelKind::Int8,
            scene::Samples::U16(_) => ChannelKind::Int16,
            scene::Samples::F32(_) => ChannelKind::Float,
        })
        .collect();
    scene::show_image(r, &channels, &VIEWS[0]);
    let frame_2d = frame(size, &kinds);
    let shown = holds(&ledger, "a frame", frame_2d, 0, 0);
    // A lease resized (glow, which allocates the textures' storage again)
    // or one made for the new textures and the old one's given back (wgpu).
    assert!(shown.changes > made.changes, "the 2D lease moved");
    for view in VIEWS.iter().cycle().take(6) {
        scene::show_image(r, &channels, view);
        paint_2d(r);
    }
    assert_eq!(ledger.report(), shown, "frames that keep the textures");

    // Six channels of 16-bit samples: both packed textures, a mip chain.
    scene::show_volume_as(
        r,
        VolumeKind::U16,
        VolumeRender::Mip,
        VolumeInterp::Linear,
        1.5,
        ALL,
    );
    let sixteen = volume(r, VolumeKind::U16);
    let uploaded = holds(&ledger, "a 16-bit volume", frame_2d, sixteen, 0);
    for (i, mode) in [VolumeRender::Mip, VolumeRender::Alpha, VolumeRender::Mip]
        .into_iter()
        .enumerate()
    {
        r.set_volume_interp(VolumeInterp::Linear);
        r.set_volume_params(scene::volume_params(mode, 1.5 + i as f32 * 0.1, ALL));
        paint_3d(r);
    }
    let drawn = ledger.report();
    assert_eq!(
        (drawn.used, drawn.changes),
        (uploaded.used, uploaded.changes),
        "frames of the volume"
    );

    // The same stack as 8-bit: textures of another format, the occupancy
    // kept, as its brick grid is the same.
    scene::show_volume_as(
        r,
        VolumeKind::U8,
        VolumeRender::Mip,
        VolumeInterp::Linear,
        1.5,
        ALL,
    );
    let eight = volume(r, VolumeKind::U8);
    assert!(eight < sixteen);
    holds(&ledger, "an 8-bit volume", frame_2d, eight, 0);

    // A volume of another size written a share at a time beside the one
    // drawn: both on the books until it takes that one's place, then it
    // alone, and its occupancy once the view's params are set again.
    let coarse = halved(r);
    let both = eight + coarse.layout.total_bytes() as u64;
    let mut shares = 0;
    while r
        .upload_packed_volume_sliced(&coarse, 4 << 10, Meanwhile::Previous)
        .expect("it fits")
        == UploadProgress::More
    {
        shares += 1;
        holds(&ledger, "written beside the one drawn", frame_2d, both, 0);
    }
    assert!(shares > 1, "{shares} shares");
    r.set_volume_params(scene::volume_params(VolumeRender::Mip, 1.5, ALL));
    let alone = coarse.layout.total_bytes() as u64 + occupancy(coarse.layout.dims);
    holds(&ledger, "in its place", frame_2d, alone, 0);

    r.release_volume();
    holds(&ledger, "released", frame_2d, 0, 0);
    // And back, from nothing.
    scene::show_volume_as(
        r,
        VolumeKind::F32,
        VolumeRender::Mip,
        VolumeInterp::Linear,
        1.5,
        ALL,
    );
    let float = volume(r, VolumeKind::F32);
    holds(&ledger, "a float volume", frame_2d, float, 0);

    // The 2D textures given back, as a host does on entering 3D for a
    // volume the VRAM limit would reduce beside them.
    r.release_image();
    holds(&ledger, "the 2D textures given back", 0, float, 0);
    r.release_image();
    holds(&ledger, "given back again, with nothing there", 0, float, 0);
    scene::show_image(r, &channels, &VIEWS[0]);
    holds(&ledger, "the frame again", frame_2d, float, 0);
}

/// A renderer made with the host's ledger leases from it, beside whatever
/// else on the device does (here a registration's batch), and it keeps the
/// total the host gave it. A second renderer is refused it: the ledger's
/// grants are by class, and would take the first one's textures for its
/// own. Once the first is dropped, another may have it.
fn a_ledger_is_one_renderers<R: VolumeRenderer>(make: impl Fn(Arc<GpuLedger>) -> R) {
    const TOTAL: u64 = 1 << 30;
    let ledger = Arc::new(GpuLedger::new(TOTAL));
    let batch = ledger.lease(Class::Compute, 1 << 20);
    let one = make(Arc::clone(&ledger));
    assert!(Arc::ptr_eq(one.gpu_ledger(), &ledger));
    let report = ledger.report();
    assert_eq!(
        report.held(),
        LUTS + (1 << 20),
        "its LUTs and the batch: {report}"
    );
    assert_eq!(report.total, TOTAL);
    let second = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        make(Arc::clone(&ledger));
    }));
    assert!(second.is_err(), "a second renderer on the ledger");
    assert_eq!(ledger.held(), LUTS + (1 << 20), "nothing of the second");
    drop(one);
    drop(batch);
    assert_eq!(ledger.held(), 0);
    let again = make(Arc::clone(&ledger));
    assert_eq!(ledger.held(), LUTS);
    drop(again);
}

#[cfg(feature = "backend-glow")]
#[test]
fn a_glow_renderers_ledger_is_its_own() {
    use scivis_render::glow_backend::ImageRenderResources;
    let _gpu = headless::exclusive();
    let Some(gl) = headless::gl() else { return };
    a_ledger_is_one_renderers(|ledger| {
        ImageRenderResources::with_ledger(Arc::clone(&gl.gl), ledger)
    });
}

#[cfg(feature = "backend-wgpu")]
#[test]
fn a_wgpu_renderers_ledger_is_its_own() {
    use scivis_render::wgpu_backend::ImageRenderResources;
    let _gpu = headless::exclusive();
    let Some(gpu) = headless::wgpu() else { return };
    a_ledger_is_one_renderers(|ledger| {
        ImageRenderResources::with_ledger(
            gpu.device.clone(),
            gpu.queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
            ledger,
        )
    });
}

#[cfg(feature = "backend-glow")]
#[test]
fn the_glow_backend_leases_what_it_holds() {
    use scivis_render::glow_backend::ImageRenderResources;
    let _gpu = headless::exclusive();
    let Some(gl) = headless::gl() else { return };
    let mut r = ImageRenderResources::new(Arc::clone(&gl.gl));
    let size = (64, 48);
    a_frame_and_some_volumes(
        &mut r,
        |r| {
            headless::draw_offscreen(&gl.gl, size, || r.paint(&gl.gl));
        },
        |r| {
            headless::draw_offscreen(&gl.gl, size, || r.paint_volume(&gl.gl));
        },
    );
    headless::assert_no_error(&gl.gl, "the frames and volumes");
    let ledger = Arc::clone(r.gpu_ledger());
    let before = ledger.report();
    let (frame_2d, volume) = (before.used(Class::Frame2d), before.used(Class::Volume));

    // Moving: the view is rendered at half size into a target of its own,
    // the viewport's size halved, rounded up, RGBA8.
    r.set_volume_target(0, 0, 2);
    headless::draw_offscreen(&gl.gl, size, || r.paint_volume(&gl.gl));
    let reduced = 32 * 24 * 4;
    let moving = holds(&ledger, "a reduced render", frame_2d, volume, reduced);
    headless::draw_offscreen(&gl.gl, size, || r.paint_volume(&gl.gl));
    assert_eq!(ledger.report(), moving, "another reduced frame");

    // A capture's tile is made and dropped within the call.
    r.set_volume_target(0, 0, 1);
    r.capture_volume(100, 80).expect("a capture starts");
    r.take_volume_capture()
        .expect("GL renders at once")
        .expect("read back");
    let captured = holds(&ledger, "after a capture", frame_2d, volume, reduced);
    assert_eq!(
        captured.changes,
        moving.changes + 2,
        "its tile, made and dropped"
    );
    headless::assert_no_error(&gl.gl, "the reduced render and the capture");
}

#[cfg(feature = "backend-wgpu")]
#[test]
fn the_wgpu_backend_leases_what_it_holds() {
    use scivis_render::wgpu_backend::ImageRenderResources;
    let _gpu = headless::exclusive();
    let Some(gpu) = headless::wgpu() else { return };
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut r = ImageRenderResources::new(gpu.device.clone(), gpu.queue.clone(), format);
    let size = (64u32, 48u32);
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ledger test target"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    // A frame as egui_wgpu draws one: the volume's `prepare` into the
    // frame's encoder, then the pass.
    let paint = |r: &mut ImageRenderResources, volume: bool| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        if volume {
            r.prepare_volume(&mut encoder);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ledger test"),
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
            if volume {
                r.paint_volume(&mut pass);
            } else {
                r.paint(&mut pass);
            }
        }
        gpu.queue.submit([encoder.finish()]);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the GPU finished");
    };
    r.set_volume_target(size.0, size.1, 1);
    a_frame_and_some_volumes(&mut r, |r| paint(r, false), |r| paint(r, true));
    let ledger = Arc::clone(r.gpu_ledger());
    let before = ledger.report();
    let (frame_2d, volume) = (before.used(Class::Frame2d), before.used(Class::Volume));

    // Moving: the view is rendered at half size into a target of its own,
    // in the host's format, halved and rounded up.
    r.set_volume_target(size.0, size.1, 2);
    paint(&mut r, true);
    let reduced = 32 * 24 * 4;
    let moving = holds(&ledger, "a reduced render", frame_2d, volume, reduced);
    paint(&mut r, true);
    assert_eq!(ledger.report(), moving, "another reduced frame");

    // A capture renders through a tile, made on the first and kept, and
    // is read back through a buffer of the host's memory, not leased.
    r.set_volume_target(size.0, size.1, 1);
    let tile = scivis_render::CAPTURE_TILE as u64;
    let capture_bytes = tile * tile * 4;
    for _ in 0..2 {
        r.capture_volume(100, 80).expect("a capture starts");
        loop {
            if let Some(image) = r.take_volume_capture() {
                image.expect("read back");
                break;
            }
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("the GPU finished");
        }
        holds(
            &ledger,
            "after a capture",
            frame_2d,
            volume,
            reduced + capture_bytes,
        );
    }
    let after = ledger.report();
    assert_eq!(
        after.changes,
        moving.changes + 1,
        "the capture target, once"
    );

    // Dropped with the renderer, everything is given back.
    drop(r);
    assert_eq!(ledger.report().held(), 0);
}

/// What the wgpu backend gives back is free by the time the driver is next
/// asked, as the ledger says at once, and the 2D textures given back
/// (`release_image`) before textures are made in their place: given back
/// and asked, given back and made again, and dropped for a new size and
/// asked. wgpu frees a texture only once the submissions that drew it are
/// known to be done, which without a wait is at a later frame's submit: the
/// driver asked in between counted it still used, and the host, which goes
/// by what the ledger adds to what it says, counted it twice; and the
/// textures made in its place were on the GPU beside it. A frame of 256 MiB,
/// which wgpu gives an allocation of its own: a smaller one may be carved
/// out of memory it holds already, which the driver's figure does not show
/// either way.
///
/// A step catches a missing wait only while the work that drew the frame is
/// still running when the driver is asked or the textures are made: a
/// submit or poll meanwhile frees what the GPU is done with
/// (`release_image` submits, to mark the work textures made in their place
/// wait for). On the P620 (Vulkan), with the wait before textures are made
/// taken out, the second step failed 5 runs in 5; with `gpu_headroom`'s,
/// the last failed 6 in 6 (8 in 9 in another session) and the first never
/// did.
///
/// The driver's figure for the process alone, which no other process moves.
/// Skipped where the driver cannot say, where there is not room for the
/// frame, and where it did not move the figure.
#[cfg(feature = "backend-wgpu")]
#[test]
fn the_wgpu_backend_frees_what_it_gives_back_before_the_driver_is_asked() {
    use scivis_render::vram;
    use scivis_render::wgpu_backend::ImageRenderResources;
    const FRAME: u64 = 256 << 20;
    let _gpu = headless::exclusive();
    let Some(gpu) = headless::wgpu() else { return };
    let Some(budget) = vram::wgpu_budget(&gpu.adapter) else {
        headless::say(format_args!("the driver cannot say; skipping"));
        return;
    };
    if budget.headroom() < 3 * FRAME {
        headless::say(format_args!(
            "{} MiB left of the GPU; skipping",
            budget.headroom() >> 20
        ));
        return;
    }
    let usage = || {
        vram::wgpu_budget(&gpu.adapter)
            .expect("it said before")
            .usage
    };
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut r = ImageRenderResources::new(gpu.device.clone(), gpu.queue.clone(), format);
    r.set_adapter(gpu.adapter.clone());
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ledger test target"),
        size: wgpu::Extent3d {
            width: 64,
            height: 48,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let (w, h) = (8192u32, 8192u32);
    let kinds = [ChannelKind::Int16, ChannelKind::Int16];
    let plane = vec![1000u16; (w * h) as usize];
    // A frame drawn, as egui_wgpu draws one, and submitted, as the
    // previous frame is when the host next syncs: nothing has waited on the
    // GPU since, so the submission still holds the textures. The driver's
    // figure for the process with it.
    let drawn = |r: &mut ImageRenderResources| {
        r.ensure_size(w, h, &kinds);
        r.upload_channel_u16(0, w, h, &plane);
        r.upload_channel_u16(1, w, h, &plane);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ledger test"),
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
            r.paint(&mut pass);
        }
        gpu.queue.submit([encoder.finish()]);
        assert_eq!(r.gpu_ledger().used(Class::Frame2d), FRAME);
        usage()
    };
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    let base = usage();
    let with = drawn(&mut r);
    if with < base + FRAME / 2 {
        headless::say(format_args!(
            "a {} MiB frame moved the driver's figure {:+.1} MiB; skipping",
            FRAME >> 20,
            mib(with) - mib(base)
        ));
        return;
    }
    r.release_image();
    r.gpu_headroom().expect("it said before");
    let released = usage();
    assert!(
        released + FRAME / 2 <= with,
        "given back, then asked: the driver says {:.1} MiB, {:.1} with the frame",
        mib(released),
        mib(with)
    );

    let with = drawn(&mut r);
    r.release_image();
    r.ensure_size(w, h, &kinds);
    let remade = usage();
    assert!(
        remade < with + FRAME / 2,
        "given back, then made again: the driver says {:.1} MiB, {:.1} with the old ones",
        mib(remade),
        mib(with)
    );

    let with = drawn(&mut r);
    r.ensure_size(1024, 1024, &kinds);
    r.gpu_headroom().expect("it said before");
    let asked = usage();
    assert!(
        asked + FRAME / 2 <= with,
        "dropped for a smaller frame, then asked: the driver says {:.1} MiB, {:.1} with the \
         frame",
        mib(asked),
        mib(with)
    );
}

/// The ledger against the driver: what the ledger holds and what the driver
/// says this process uses of the GPU's memory, on a fresh device, with the
/// renderer made, with a two-channel 16-bit frame drawn (2048 x 2048, 16 MiB;
/// `LEDGER_FRAME=<side>` for another), after entering 3D as the viewer does
/// (the 2D textures given back, the driver asked at once, the total set to
/// the default VRAM limit, 95%, of what it says the process could have, as
/// `VramShare::budget` works it out, and a two-channel 16-bit volume of some
/// 460 MiB, in the 2D textures' place, uploaded and drawn at 1920 x 1080),
/// after its release and after the renderer is dropped. The driver's figure
/// is the process's own usage (DXGI's `CurrentUsage`, or
/// `VK_EXT_memory_budget`'s of the device-local heaps), what Task Manager
/// shows as its dedicated GPU memory: read once the GPU is done, but for
/// the ask on entering 3D, which is read as the viewer reads it.
///
/// A measurement, not a check: run it on its own, as it opens a device of
/// its own (Vulkan; `LEDGER_BACKEND=dx12` for DX12), with the output shown.
/// `LEDGER_PAUSE=<seconds>` holds it with the volume drawn, for a look from
/// outside (nvidia-smi, Windows' GPU process memory counters).
///
/// ```text
/// cargo test -p scivis-render --test it ledger_against_the_driver -- --ignored --nocapture
/// ```
#[cfg(feature = "backend-wgpu")]
#[test]
#[ignore = "a measurement, not a check: run it alone with --ignored --nocapture"]
fn ledger_against_the_driver() {
    use scivis_render::wgpu_backend::ImageRenderResources;
    use scivis_render::{vram, VolumeParams};
    const SCREEN: (u32, u32) = (1920, 1080);
    let _gpu = headless::exclusive();
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    let backends = match std::env::var("LEDGER_BACKEND").as_deref() {
        Ok("dx12") => wgpu::Backends::DX12,
        Ok("metal") => wgpu::Backends::METAL,
        _ => wgpu::Backends::VULKAN,
    };
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    })) else {
        headless::say(format_args!("no {backends:?} adapter; skipping"));
        return;
    };
    let info = adapter.get_info();
    let usage = || vram::wgpu_budget(&adapter).map(|b| b.usage);
    let Some(before) = usage() else {
        headless::say(format_args!(
            "{}: the driver cannot say; skipping",
            info.name
        ));
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("ledger measurement"),
        required_features: scivis_render::wgpu_backend::optional_features(&adapter),
        ..Default::default()
    }))
    .expect("a device");
    let wait = || {
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the GPU finished");
    };
    headless::say(format_args!(
        "ledger against the driver, {} ({:?}), pid {}; the driver said {:.1} MiB in use \
         before the device was made:",
        info.name,
        info.backend,
        std::process::id(),
        mib(before)
    ));
    let fresh = usage().unwrap_or(0);
    headless::say(format_args!("  device made: driver {:.1} MiB", mib(fresh)));
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ledger measurement target"),
        size: wgpu::Extent3d {
            width: SCREEN.0,
            height: SCREEN.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let mut r = ImageRenderResources::new(
        device.clone(),
        queue.clone(),
        wgpu::TextureFormat::Bgra8Unorm,
    );
    r.set_adapter(adapter.clone());
    let ledger = Arc::clone(r.gpu_ledger());
    let read = |stage: &str| {
        let report = ledger.report();
        let used = usage().unwrap_or(0);
        headless::say(format_args!(
            "  {stage}: driver {:.1} MiB ({:+.1} over the fresh device), ledger {:.1} MiB \
             ({:+.1} the difference); {report}",
            mib(used),
            mib(used) - mib(fresh),
            mib(report.held()),
            mib(used) - mib(fresh) - mib(report.held()),
        ));
    };
    let say = |stage: &str| {
        wait();
        read(stage);
    };
    // A frame as egui_wgpu draws one: the volume's `prepare` into the
    // frame's encoder, then the pass.
    let draw = |r: &mut ImageRenderResources, volume: bool| {
        let mut encoder = device.create_command_encoder(&Default::default());
        if volume {
            r.prepare_volume(&mut encoder);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ledger measurement"),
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
            if volume {
                r.paint_volume(&mut pass);
            } else {
                r.paint(&mut pass);
            }
        }
        queue.submit([encoder.finish()]);
    };
    say("renderer made, and a 1920 x 1080 target beside it (7.9 MiB, not the renderer's)");

    let side = std::env::var("LEDGER_FRAME")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2048u32);
    r.ensure_size(side, side, &[ChannelKind::Int16, ChannelKind::Int16]);
    let plane = vec![1000u16; (side * side) as usize];
    r.upload_channel_u16(0, side, side, &plane);
    r.upload_channel_u16(1, side, side, &plane);
    drop(plane);
    r.upload_lut(0, &scene::lut(|t| [t, t, t]));
    draw(&mut r, false);
    say(&format!("a {side} x {side} two-channel 16-bit frame drawn"));

    // As the viewer enters 3D: the 2D textures given back, the driver
    // asked at once, the total set to the default VRAM limit's share of
    // what it says the process could have, and the volume planned in the
    // 2D textures' place.
    r.release_image();
    let capacity = ledger.observe_driver(r.gpu_headroom());
    read("the 2D textures given back and the driver asked at once");
    ledger.set_total(capacity.map_or(GpuLedger::DEFAULT_TOTAL, |c| c * 95 / 100));
    let budget = ledger.grantable_in_place_of(Class::Volume, Class::Frame2d);
    let format = r.volume_caps().texel_format(VolumeKind::U16);
    let mut volume = PackedVolume::new(VolumeLayout::new((1024, 1024, 100), 2, format));
    for level in volume.level0_mut() {
        for (i, b) in level.iter_mut().enumerate() {
            *b = (i as u32).wrapping_mul(2_654_435_761).to_le_bytes()[3];
        }
    }
    volume.finish();
    headless::say(format_args!(
        "  entering 3D: the driver says this process could have {:.1} MiB, the total is \
         {:.1} MiB, a volume's budget {:.1} MiB; uploading {:.1} MiB ({format:?}, {} levels)",
        capacity.map_or(f64::NAN, mib),
        mib(ledger.total()),
        mib(budget),
        mib(volume.layout.total_bytes() as u64),
        volume.layout.levels,
    ));
    r.upload_packed_volume(&volume).expect("the volume fits");
    say("the volume uploaded");
    drop(volume);
    r.set_volume_interp(VolumeInterp::Linear);
    r.set_volume_target(SCREEN.0, SCREEN.1, 2);
    r.set_volume_params(VolumeParams {
        num_channels: 2,
        aspect: SCREEN.0 as f32 / SCREEN.1 as f32,
        box_he: [0.5, 0.5, 0.05],
        max_steps: scivis_render::max_steps((SCREEN.0 * SCREEN.1) as f64, 2, VolumeInterp::Linear),
        ..scene::volume_params(VolumeRender::Mip, 2.0, ALL)
    });
    draw(&mut r, true);
    say("the volume uploaded and drawn, reduced by 2");
    if let Some(secs) = std::env::var("LEDGER_PAUSE")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        headless::say(format_args!(
            "  paused for {secs} s, pid {}",
            std::process::id()
        ));
        std::thread::sleep(std::time::Duration::from_secs(secs));
    }

    r.release_volume();
    say("the volume released");
    drop(r);
    say("the renderer dropped");
}
