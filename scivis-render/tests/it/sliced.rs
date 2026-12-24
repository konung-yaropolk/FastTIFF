//! A volume handed to each backend a share at a time
//! (`upload_packed_volume_sliced`) is the volume handed over whole: drawn,
//! once its last share is in, pixel for pixel as the whole upload draws it,
//! and not drawn before, neither painted nor captured. A volume handed over
//! before the last one was all in replaces it, and one refused then ends it;
//! one that refills the complete volume there is one call, and draws what
//! it holds. Asked to draw the complete volume there meanwhile
//! (`Meanwhile::Previous`), a backend paints that one, as it was, until the
//! new one is all in, and captures neither meanwhile.
//!
//! The scene's six-channel volume is two textures, four channels and two,
//! of a slice of 5760 and 2880 bytes at level 0: a share of 4 KB is a slice
//! a call there, and several slices of each coarser level, so the shares
//! cross from level to level and from texture to texture. Drawn as a MIP of
//! the channels of each texture, and as an alpha blend of all of them.
//!
//! Skipped, with a message, without a GL context or a hardware wgpu adapter
//! (see `headless.rs`).

#![cfg(not(target_arch = "wasm32"))]

use crate::headless;
use crate::scene::{self, volume_luts, volume_params, DIMS};
use scivis_render::pack::{self, PackedVolume, VolumeLayout};
use scivis_render::{
    Meanwhile, UploadProgress, VolumeImage, VolumeInterp, VolumeKind, VolumeRender, VolumeRenderer,
    MAX_CHANNELS,
};
use std::sync::Arc;

/// The size of every capture here: small, for a software rasterizer.
const SIZE: (u32, u32) = (48, 36);

/// The most of the volume a call hands over.
const SHARE: u64 = 4 << 10;

/// The scene's volume, with samples as `kind`, packed as `r` stores it.
fn packed(r: &impl VolumeRenderer, kind: VolumeKind) -> Arc<PackedVolume> {
    packed_from(r, scene::volume_as(kind))
}

/// The scene's 8-bit volume turned through its centre, packed as `r`
/// stores it: of the shape and format of [`packed`]'s, and another picture.
fn turned(r: &impl VolumeRenderer) -> Arc<PackedVolume> {
    let channels = scene::volume_as(VolumeKind::U8)
        .into_iter()
        .map(|(kind, mut voxels)| {
            voxels.reverse();
            (kind, voxels)
        })
        .collect();
    packed_from(r, channels)
}

/// `channels`, packed as `r` stores them.
fn packed_from(r: &impl VolumeRenderer, channels: Vec<(VolumeKind, Vec<u8>)>) -> Arc<PackedVolume> {
    packed_at(r, DIMS, channels)
}

/// `channels` of `dims` voxels, packed as `r` stores them.
fn packed_at(
    r: &impl VolumeRenderer,
    dims: (u32, u32, u32),
    channels: Vec<(VolumeKind, Vec<u8>)>,
) -> Arc<PackedVolume> {
    let kinds: Vec<VolumeKind> = channels.iter().map(|(k, _)| *k).collect();
    let format = r.volume_caps().texel_format(pack::common_kind(&kinds));
    let borrowed: Vec<(VolumeKind, &[u8])> =
        channels.iter().map(|(k, b)| (*k, b.as_slice())).collect();
    Arc::new(PackedVolume::from_channels(dims, &borrowed, format))
}

/// The scene's 8-bit volume a voxel in two each way, packed as `r` stores
/// it: a coarse copy of [`packed`]'s, which needs textures of its own.
fn halved(r: &impl VolumeRenderer) -> Arc<PackedVolume> {
    let (w, h, d) = DIMS;
    let half = (w / 2, h / 2, d / 2);
    let channels = scene::volume_as(VolumeKind::U8)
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
    packed_at(r, half, channels)
}

/// The channels packed in texture `t`, on.
fn in_texture(t: usize) -> [bool; MAX_CHANNELS] {
    let layout = VolumeLayout::new((1, 1, 1), MAX_CHANNELS, pack::TexelFormat::Unorm8);
    std::array::from_fn(|c| layout.place(c).0 == t)
}

/// What is drawn of the volume: a MIP of each texture's channels, and every
/// channel blended.
fn views() -> [(VolumeRender, [bool; MAX_CHANNELS]); 3] {
    [
        (VolumeRender::Mip, in_texture(0)),
        (VolumeRender::Mip, in_texture(1)),
        (VolumeRender::Alpha, scene::ALL),
    ]
}

/// The LUTs, the sampling and the view of every capture, set on `r`.
fn set_up(r: &mut impl VolumeRenderer) {
    for (c, lut) in volume_luts().iter().enumerate() {
        r.upload_lut(c, lut);
    }
    r.set_volume_interp(VolumeInterp::Linear);
}

/// Hand `volume` to `r` a share at a time until it is all in, checking
/// before each call that nothing is drawn of it (`not_drawn`); how many
/// calls that took.
fn hand_over<R: VolumeRenderer>(
    r: &mut R,
    volume: &Arc<PackedVolume>,
    mut not_drawn: impl FnMut(&mut R),
) -> usize {
    let mut calls = 0;
    loop {
        calls += 1;
        match r
            .upload_packed_volume_sliced(volume, SHARE, Meanwhile::Nothing)
            .expect("it fits")
        {
            UploadProgress::Done => return calls,
            UploadProgress::More => {
                assert!(r.volume_pending(), "pending while part written");
                not_drawn(r);
            }
        }
        assert!(calls < 10_000, "never done");
    }
}

/// That a picture painted is all the colour it was cleared to, opaque
/// black: nothing was drawn over it.
fn assert_untouched(what: &str, rgba: &[u8]) {
    let touched = rgba.chunks(4).filter(|px| *px != [0, 0, 0, 255]).count();
    assert_eq!(touched, 0, "{what}: {touched} pixels drawn");
}

/// That the volume a share at a time drew what the whole one did.
fn assert_same(what: &str, whole: &VolumeImage, sliced: &VolumeImage) {
    assert_eq!((whole.width, whole.height), (sliced.width, sliced.height));
    assert!(scene::lit(&whole.rgba) > 0.02, "{what}: nothing was drawn");
    let differ = whole
        .rgba
        .iter()
        .zip(&sliced.rgba)
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(differ, 0, "{what}: {differ} components differ");
}

/// Upload each way, and how much of it, checked for a backend through
/// `capture`, which draws the volume `r` holds as each of [`views`], and
/// `nothing`, which checks that nothing of it is drawn, painted or captured.
/// Returns the pictures of the whole upload.
fn check<R: VolumeRenderer>(
    backend: &str,
    mut new: impl FnMut() -> R,
    mut capture: impl FnMut(&mut R) -> Vec<VolumeImage>,
    mut nothing: impl FnMut(&mut R),
) -> Vec<VolumeImage> {
    // Whole, the reference.
    let mut whole = new();
    set_up(&mut whole);
    let u8s = packed(&whole, VolumeKind::U8);
    let u16s = packed(&whole, VolumeKind::U16);
    whole.upload_packed_volume(&u8s).expect("it fits");
    let reference = capture(&mut whole);
    let turned = turned(&whole);
    let mut whole = new();
    set_up(&mut whole);
    whole.upload_packed_volume(&turned).expect("it fits");
    let turned_reference = capture(&mut whole);
    assert!(
        turned_reference.iter().zip(&reference).all(|(a, b)| a != b),
        "{backend}: turned, the volume draws another picture"
    );

    // A share at a time: the same pictures, nothing before.
    let mut r = new();
    set_up(&mut r);
    let calls = hand_over(&mut r, &u8s, &mut nothing);
    let level0 = DIMS.2 as usize * 2;
    assert!(
        calls > level0,
        "{backend}: {calls} calls, a slice a call at least"
    );
    assert!(!r.volume_pending(), "{backend}: all in");
    for (picture, (mine, view)) in capture(&mut r).iter().zip(reference.iter().zip(views())) {
        assert_same(&format!("{backend}, {view:?}"), mine, picture);
    }

    // The complete volume refilled with another of its shape: one call,
    // whatever the share, and all of it drawn.
    assert_eq!(
        r.upload_packed_volume_sliced(&turned, 1, Meanwhile::Nothing)
            .expect("it fits"),
        UploadProgress::Done,
        "{backend}: a refill is whole"
    );
    assert!(!r.volume_pending(), "{backend}: refilled");
    let pictures = capture(&mut r);
    for (picture, (mine, view)) in pictures.iter().zip(turned_reference.iter().zip(views())) {
        assert_same(&format!("{backend}, {view:?}, refilled"), mine, picture);
    }

    // Another volume before the last is all in replaces it, from its first
    // share, whatever its textures. 16-bit samples: new textures, unless
    // this device stores them as it does 8-bit ones.
    let mut r = new();
    set_up(&mut r);
    assert_eq!(
        r.upload_packed_volume_sliced(&u16s, SHARE, Meanwhile::Nothing)
            .expect("it fits"),
        UploadProgress::More
    );
    hand_over(&mut r, &u8s, &mut nothing);
    for (picture, (mine, view)) in capture(&mut r).iter().zip(reference.iter().zip(views())) {
        assert_same(&format!("{backend}, {view:?}, replacing"), mine, picture);
    }

    // One refused while another is part written (its buffers short of
    // what its layout says) ends that one all the same: nothing pending,
    // and the next starts afresh.
    let mut short = (*u8s).clone();
    short.levels[0][0].pop();
    let short = Arc::new(short);
    r.upload_packed_volume_sliced(&u16s, SHARE, Meanwhile::Nothing)
        .expect("it fits");
    assert!(
        r.upload_packed_volume_sliced(&short, SHARE, Meanwhile::Nothing)
            .is_err(),
        "{backend}: refused"
    );
    assert!(!r.volume_pending(), "{backend}: the one under way is over");
    hand_over(&mut r, &u8s, &mut nothing);
    for (picture, (mine, view)) in capture(&mut r).iter().zip(reference.iter().zip(views())) {
        assert_same(
            &format!("{backend}, {view:?}, after a refusal"),
            mine,
            picture,
        );
    }

    // And one given back part written is gone: nothing drawn, and the next
    // starts afresh.
    r.upload_packed_volume_sliced(&u16s, SHARE, Meanwhile::Nothing)
        .expect("it fits");
    r.release_volume();
    assert!(!r.volume_pending(), "{backend}: given back");
    hand_over(&mut r, &u8s, &mut nothing);
    for (picture, (mine, view)) in capture(&mut r).iter().zip(reference.iter().zip(views())) {
        assert_same(
            &format!("{backend}, {view:?}, after a release"),
            mine,
            picture,
        );
    }
    reference
}

/// A volume handed over while the complete one there is drawn meanwhile,
/// checked for a backend through `capture`, as in [`check`], `painted`,
/// what a frame paints of the volume, and `no_capture`, which checks that
/// no capture is to be had: the volume before, a coarse one, is painted as
/// it was after each share until the last, and the new one is drawn from
/// then on, as the whole upload draws it. One refused meanwhile leaves the
/// volume before drawn; a release leaves nothing.
fn check_held<R: VolumeRenderer>(
    backend: &str,
    mut new: impl FnMut() -> R,
    mut capture: impl FnMut(&mut R) -> Vec<VolumeImage>,
    mut painted: impl FnMut(&mut R) -> Vec<u8>,
    mut no_capture: impl FnMut(&mut R),
) {
    let mut whole = new();
    set_up(&mut whole);
    let full = packed(&whole, VolumeKind::U8);
    let coarse = halved(&whole);
    whole.upload_packed_volume(&full).expect("it fits");
    let reference = capture(&mut whole);

    // The coarse volume up, and the full one handed over beside it.
    let mut r = new();
    set_up(&mut r);
    hand_over(&mut r, &coarse, |_| {});
    let before = painted(&mut r);
    assert!(
        scene::lit(&before) > 0.02,
        "{backend}: the coarse volume drawn"
    );
    let mut calls = 0;
    loop {
        calls += 1;
        let progress = r
            .upload_packed_volume_sliced(&full, SHARE, Meanwhile::Previous)
            .expect("it fits");
        if progress == UploadProgress::Done {
            break;
        }
        assert!(r.volume_pending(), "{backend}: pending while part written");
        assert!(
            painted(&mut r) == before,
            "{backend}, share {calls}: the coarse volume drawn meanwhile, as it was"
        );
        no_capture(&mut r);
        assert!(calls < 10_000, "never done");
    }
    assert!(calls > DIMS.2 as usize, "{backend}: {calls} calls");
    assert!(!r.volume_pending(), "{backend}: all in");
    for (picture, (mine, view)) in capture(&mut r).iter().zip(reference.iter().zip(views())) {
        assert_same(&format!("{backend}, {view:?}, held"), mine, picture);
    }

    // Refused while written beside the coarse volume: that one is over,
    // and the coarse one is drawn still.
    let mut r = new();
    set_up(&mut r);
    hand_over(&mut r, &coarse, |_| {});
    let before = painted(&mut r);
    assert_eq!(
        r.upload_packed_volume_sliced(&full, SHARE, Meanwhile::Previous)
            .expect("it fits"),
        UploadProgress::More
    );
    let mut short = (*full).clone();
    short.levels[0][0].pop();
    assert!(
        r.upload_packed_volume_sliced(&Arc::new(short), SHARE, Meanwhile::Previous)
            .is_err(),
        "{backend}: refused"
    );
    assert!(!r.volume_pending(), "{backend}: the one under way is over");
    assert!(
        painted(&mut r) == before,
        "{backend}: the coarse volume drawn still"
    );

    // Given back meanwhile: neither is drawn.
    assert_eq!(
        r.upload_packed_volume_sliced(&full, SHARE, Meanwhile::Previous)
            .expect("it fits"),
        UploadProgress::More
    );
    r.release_volume();
    assert!(!r.volume_pending(), "{backend}: given back");
    assert_untouched(&format!("{backend}, released"), &painted(&mut r));
}

#[cfg(feature = "backend-wgpu")]
#[test]
fn wgpu_draws_a_volume_handed_over_in_shares_as_the_whole_one() {
    use scivis_render::wgpu_backend::ImageRenderResources;
    let _gpu = headless::exclusive();
    let Some(gpu) = headless::wgpu() else { return };
    let wait = || {
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the GPU finished");
    };
    let new = || {
        ImageRenderResources::new(
            gpu.device.clone(),
            gpu.queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
        )
    };
    let capture = |r: &mut ImageRenderResources| {
        views()
            .into_iter()
            .map(|(mode, on)| {
                r.set_volume_params(volume_params(mode, 2.2, on));
                r.capture_volume(SIZE.0, SIZE.1).expect("a capture starts");
                loop {
                    if let Some(image) = r.take_volume_capture() {
                        break image.expect("the capture is read back");
                    }
                    wait();
                }
            })
            .collect()
    };
    // Painted as a host paints a frame: the uniforms written (as a host
    // that never reduces the view writes them, whether or not the volume
    // may be drawn), the frame prepared, the volume painted into a pass.
    let nothing = |r: &mut ImageRenderResources| {
        r.set_volume_params(volume_params(VolumeRender::Mip, 2.2, scene::ALL));
        r.set_volume_target(SIZE.0, SIZE.1, 1);
        r.write_volume_uniform();
        let rgba = paint(gpu, r);
        assert_untouched("wgpu, painted part written", &rgba);
    };
    let reference = check("wgpu", new, capture, nothing);
    let painted = |r: &mut ImageRenderResources| {
        r.set_volume_params(volume_params(VolumeRender::Mip, 2.2, scene::ALL));
        r.set_volume_target(SIZE.0, SIZE.1, 1);
        r.write_volume_uniform();
        paint(gpu, r)
    };
    // A capture asked for meanwhile waits for the new volume (below).
    check_held("wgpu", new, capture, painted, |_| {});

    // A capture asked for while a volume is written beside the one drawn
    // waits for it: none comes back meanwhile, and what comes back is the
    // new volume's picture, not the one drawn meanwhile.
    let mut r = new();
    set_up(&mut r);
    let volume = packed(&r, VolumeKind::U8);
    let coarse = halved(&r);
    hand_over(&mut r, &coarse, |_| {});
    let (mode, on) = views()[2];
    r.set_volume_params(volume_params(mode, 2.2, on));
    let mut started = false;
    while r
        .upload_packed_volume_sliced(&volume, SHARE, Meanwhile::Previous)
        .expect("it fits")
        == UploadProgress::More
    {
        if !started {
            r.capture_volume(SIZE.0, SIZE.1).expect("a capture starts");
            started = true;
        }
        wait();
        assert!(
            r.take_volume_capture().is_none(),
            "nothing captured part written"
        );
    }
    let image = loop {
        if let Some(image) = r.take_volume_capture() {
            break image.expect("the capture is read back");
        }
        wait();
    };
    assert_same(
        "wgpu, a capture asked for beside the volume drawn",
        &reference[2],
        &image,
    );

    // A capture asked for while the volume is part written waits for the
    // rest: none comes back however long it is waited for, and what comes
    // back once it is all in is the whole volume's picture.
    let mut r = new();
    set_up(&mut r);
    let volume = packed(&r, VolumeKind::U8);
    let first = r
        .upload_packed_volume_sliced(&volume, SHARE, Meanwhile::Nothing)
        .expect("it fits");
    assert_eq!(first, UploadProgress::More);
    let (mode, on) = views()[2];
    r.set_volume_params(volume_params(mode, 2.2, on));
    r.capture_volume(SIZE.0, SIZE.1).expect("a capture starts");
    hand_over(&mut r, &volume, |r| {
        wait();
        assert!(
            r.take_volume_capture().is_none(),
            "nothing drawn part written"
        );
    });
    let image = loop {
        if let Some(image) = r.take_volume_capture() {
            break image.expect("the capture is read back");
        }
        wait();
    };
    assert_same(
        "wgpu, a capture asked for part written",
        &reference[2],
        &image,
    );
    wait();
}

/// What `r` paints of its volume into a [`SIZE`] picture cleared to opaque
/// black: the frame prepared, and painted into a pass, as egui_wgpu's
/// callback does.
#[cfg(feature = "backend-wgpu")]
fn paint(
    gpu: &headless::Wgpu,
    r: &mut scivis_render::wgpu_backend::ImageRenderResources,
) -> Vec<u8> {
    let (width, height) = SIZE;
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sliced paint target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let attachment = target.create_view(&Default::default());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    r.prepare_volume(&mut encoder);
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("sliced paint"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &attachment,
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
        r.paint_volume(&mut pass);
    }
    let row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sliced paint readback"),
        size: (row * height) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    gpu.queue.submit([encoder.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.expect("readback"));
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the GPU finished");
    let rgba = buffer
        .slice(..)
        .get_mapped_range()
        .chunks(row as usize)
        .flat_map(|r| r[..width as usize * 4].to_vec())
        .collect();
    rgba
}

#[test]
fn glow_draws_a_volume_handed_over_in_shares_as_the_whole_one() {
    use glow::HasContext as _;
    use scivis_render::glow_backend::ImageRenderResources;
    let _gpu = headless::exclusive();
    let Some(gl) = headless::gl() else { return };
    // SAFETY: the context is current on this thread.
    unsafe { gl.gl.disable(glow::DITHER) };
    let new = || ImageRenderResources::new(gl.gl.clone());
    let capture = |r: &mut ImageRenderResources| {
        views()
            .into_iter()
            .map(|(mode, on)| {
                r.set_volume_params(volume_params(mode, 2.2, on));
                r.capture_volume(SIZE.0, SIZE.1).expect("a capture starts");
                let image = r.take_volume_capture().expect("GL renders at once");
                headless::assert_no_error(&gl.gl, "the volume capture");
                image.expect("the capture is read back")
            })
            .collect()
    };
    let nothing = |r: &mut ImageRenderResources| {
        r.set_volume_params(volume_params(VolumeRender::Mip, 2.2, scene::ALL));
        assert!(
            r.capture_volume(SIZE.0, SIZE.1).is_err(),
            "nothing drawn part written"
        );
        r.set_volume_target(SIZE.0, SIZE.1, 1);
        let rgba = headless::draw_offscreen(&gl.gl, SIZE, || r.paint_volume(&gl.gl));
        assert_untouched("glow, painted part written", &rgba);
    };
    check("glow", new, capture, nothing);
    let painted = |r: &mut ImageRenderResources| {
        r.set_volume_params(volume_params(VolumeRender::Mip, 2.2, scene::ALL));
        r.set_volume_target(SIZE.0, SIZE.1, 1);
        headless::draw_offscreen(&gl.gl, SIZE, || r.paint_volume(&gl.gl))
    };
    let no_capture = |r: &mut ImageRenderResources| {
        assert!(
            r.capture_volume(SIZE.0, SIZE.1).is_err(),
            "no capture part written"
        );
    };
    check_held("glow", new, capture, painted, no_capture);
    headless::assert_no_error(&gl.gl, "the sliced uploads");
}
