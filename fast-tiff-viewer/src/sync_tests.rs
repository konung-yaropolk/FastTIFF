//! [`Viewer::sync`] against a [`Recorder`], with no GPU: what reaches the
//! renderer, when, and in what order.
//!
//! The sync used to take the one backend the crate was built with, so it
//! could only run with a GPU and had no tests. It is generic over
//! scivis-render's renderer traits now, and the recorder stands in for a
//! backend. These pin what it did then: they were written against the sync
//! as it was, made generic and nothing more.
//!
//! The stacks are made so that a plane's first sample says which plane of the
//! file it is (`plane * 1000 + 7` in a 16-bit one; [`value`] for the other
//! kinds), and so which frame and channel an upload, or a volume's first
//! slice, carried. Most are 16-bit, two channels by three timepoints; the
//! 8-bit, signed and float stacks, and one through Z and time, are for what
//! the sync does differently for them.

use super::*;
use crate::notice::NoticeKind;
use crate::recorder::{Call, Recorder};
use crate::roi::{Roi, VramShare};
use crate::units::Window;
use crate::{FrameInputs, Viewer};
use fast_tiff_lib::{Compression, SampleType, StackMetaWrite, TiffWriter, WriterOptions};
use scivis_render::budget::{Class, GpuLedger};
use scivis_render::pack::{PackedVolume, TexelFormat, VolumeLayout};
use scivis_render::uniforms::{ChannelParams, CompositeParams};
use scivis_render::{VolumeCaps, VolumeInterp, VolumeParams, VolumeUploadError};
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

const W: u32 = 32;
const H: u32 = 16;
const MB: usize = 1 << 20;

thread_local! {
    /// What the sync reads as the RAM free to build a volume in, on this
    /// test's thread: `Some` of the answer where a test sets one, the
    /// system's otherwise (see `available_ram`).
    pub(super) static RAM: std::cell::Cell<Option<Option<u64>>> = const {
        std::cell::Cell::new(None)
    };
}

/// The first sample of the file's plane `p` of a 16-bit stack, and every
/// other one of it.
fn sample(p: u32) -> f64 {
    value(SampleType::U16, p)
}

/// The first sample of plane `p` of a stack of `ty`, and of a plane of the
/// integer types every other one too: different for every plane, within the
/// type, and negative for the first few planes of a signed one.
fn value(ty: SampleType, p: u32) -> f64 {
    match ty {
        SampleType::U8 => (p * 20 + 7) as f64,
        SampleType::I16 => p as f64 * 1000.0 - 2993.0,
        SampleType::F32 => p as f64 * 1000.0 + 7.25,
        SampleType::U16 => (p * 1000 + 7) as f64,
        _ => unimplemented!("{ty:?}"),
    }
}

/// How much a float plane's last sample is above the rest of it. A float
/// channel's 3D volume is normalized over the range of the first plane of it
/// that has any contrast, so this gives the channel a span the tests know:
/// its first plane's value to that plus this.
const FLOAT_RISE: f64 = 1000.0;

/// `channels` channels by `slices` by `frames` of `ty` samples, `W` x `H`,
/// in file order as ImageJ writes them: channels fastest, then slices.
fn stack_of(ty: SampleType, channels: u32, slices: u32, frames: u32) -> Vec<u8> {
    compressed_stack_of(ty, channels, slices, frames, Compression::None)
}

/// [`stack_of`]'s stack, its planes stored with `compression`: an LZW one's
/// are decoded to be shown, where an uncompressed one's are borrowed from
/// the file.
fn compressed_stack_of(
    ty: SampleType,
    channels: u32,
    slices: u32,
    frames: u32,
    compression: Compression,
) -> Vec<u8> {
    let opts = WriterOptions::new(W, H, ty)
        .compression(compression)
        .metadata(StackMetaWrite::new(channels as usize, slices as usize));
    let mut w = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    let n = (W * H) as usize;
    for p in 0..channels * slices * frames {
        let v = value(ty, p);
        match ty {
            SampleType::U8 => w.write_frame_u8(&vec![v as u8; n]),
            SampleType::U16 => w.write_frame_u16(&vec![v as u16; n]),
            SampleType::I16 => {
                let bytes: Vec<u8> = (0..n).flat_map(|_| (v as i16).to_le_bytes()).collect();
                w.write_frame_bytes(&bytes)
            }
            SampleType::F32 => {
                let mut plane = vec![v as f32; n];
                plane[n - 1] = (v + FLOAT_RISE) as f32;
                w.write_frame_f32(&plane)
            }
            _ => unimplemented!("{ty:?}"),
        }
        .unwrap();
    }
    w.finish().unwrap().into_inner()
}

/// A viewer with a two-channel, three-timepoint 16-bit stack open.
fn opened() -> Viewer {
    opened_as(SampleType::U16, 2, 1, 3)
}

/// Exercise the allocation decision with a real display layout but no giant
/// pixel buffers. Each channel fits the budget alone, even at full resolution.
#[test]
fn a_frame_within_the_axis_limit_can_exceed_the_texture_budget() {
    let mut viewer = opened();
    let loaded = viewer.document.as_mut().unwrap();
    let frame = &mut std::sync::Arc::get_mut(&mut loaded.tiff).unwrap().frames[0];
    (frame.width, frame.height) = (16_384, 12_288);
    // The renderer allocates this channel's texture even while it is off.
    assert!(loaded.display.set_enabled(1, false));
    let current = Current {
        revision: loaded.display.revision(),
        masks: loaded.display.masks(),
        histograms: HistogramDemand {
            wanted: false,
            inline: false,
        },
    };
    let image = ImageInputs {
        viewport: crate::PhysicalPx::new(1920.0, 1080.0),
        ..Default::default()
    };
    for mode in [roi::LargeImageMode::Tiled, roi::LargeImageMode::Preload] {
        let mut residency = Residency::default();
        let view = plan_residency(loaded, &mut residency, 32_768, current, &image, mode).unwrap();
        assert!(
            residency.over_texture_limit,
            "{mode:?} planned {:?}",
            view.show
        );
        let (w, h) = view.show.texture_size();
        assert!(w as usize * h as usize * 4 <= roi::DEFAULT_IMAGE_BUDGET);
    }
}

#[test]
fn image_budget_tracks_the_device_once_per_document() {
    let mut viewer = opened();
    viewer.vram_share = VramShare::Percent50;
    let mut r = Recorder {
        memory: Some(1024),
        ..Default::default()
    };
    let mut inputs = FrameInputs::default();
    assert_eq!(viewer.image_texture_budget(), None);
    viewer.sync(&mut r, &inputs);
    assert_eq!(viewer.image_texture_budget(), Some(512));
    assert_eq!(
        viewer.resident_window().unwrap().texture_size(),
        (W / 2, H / 2)
    );
    assert!(viewer.over_texture_limit());

    r.memory = Some(4096);
    inputs.image.uv_scale = [0.5; 2];
    viewer.sync(&mut r, &inputs);
    assert_eq!(viewer.image_texture_budget(), Some(512));
    assert_eq!(r.driver_asks.get(), 1);

    viewer
        .load_bytes(stack_of(SampleType::U16, 2, 1, 3), "next.tif".into())
        .unwrap();
    viewer.sync(&mut r, &inputs);
    assert_eq!(r.driver_asks.get(), 2);
    // The first file's textures given back before the driver was asked:
    // half of all 4096 bytes.
    assert_eq!(r.frame_at_ask.get(), Some(0));
    assert_eq!(viewer.image_texture_budget(), Some(2048));
    assert!(!viewer.over_texture_limit());
    assert_eq!(viewer.resident_window().unwrap().texture_size(), (W, H));
}

#[test]
fn a_small_image_uses_only_its_own_pixels_at_every_vram_limit() {
    let mut viewer = opened();
    let mut r = Recorder {
        memory: Some(1 << 30),
        ..Default::default()
    };
    for (i, share) in VramShare::ALL.into_iter().enumerate() {
        viewer.vram_share = share;
        viewer.sync(&mut r, &FrameInputs::default());
        assert_eq!(
            viewer.image_texture_budget(),
            Some(share.image_budget(r.memory))
        );
        assert_eq!(viewer.resident_window(), Some(Roi::full(W, H)));
        assert_eq!(
            r.allocated.as_ref().map(|(w, h, k)| (*w, *h, k.len())),
            Some((W, H, 2))
        );
        assert_eq!(uploads(&r.take()).len(), if i == 0 { 2 } else { 0 });
    }
    assert_eq!(r.driver_asks.get(), 1);
}

#[test]
fn changing_the_limit_replans_the_open_frame_in_both_directions() {
    for mode in [roi::LargeImageMode::Tiled, roi::LargeImageMode::Preload] {
        let mut viewer = opened();
        viewer.large_image_mode = mode;
        let mut r = Recorder {
            memory: Some(2400),
            ..Default::default()
        };
        let inputs = FrameInputs::default();
        viewer.sync(&mut r, &inputs);
        assert_eq!(viewer.image_texture_budget(), Some(2280));
        assert!(!viewer.over_texture_limit());
        assert_eq!(viewer.resident_window(), Some(Roi::full(W, H)));

        // Another process takes most of the GPU: a change of the limit is
        // worked out of what the driver said when the frame was planned.
        r.memory = Some(352);
        viewer.vram_share = VramShare::Percent25;
        viewer.sync(&mut r, &inputs);
        assert_eq!(viewer.image_texture_budget(), Some(600));
        assert!(viewer.over_texture_limit());
        assert_eq!(viewer.resident_window().unwrap().texture_bytes(4), 512);
        viewer.vram_share = VramShare::Percent95;
        viewer.sync(&mut r, &inputs);
        assert_eq!(viewer.resident_window(), Some(Roi::full(W, H)));
        assert!(!viewer.over_texture_limit());
        assert_eq!(r.driver_asks.get(), 1);
    }
}

#[test]
fn a_lower_limit_cannot_reuse_an_oversized_preloaded_overview() {
    let mut viewer = opened();
    viewer.large_image_mode = roi::LargeImageMode::Preload;
    let mut r = Recorder {
        memory: Some(1600),
        ..Default::default()
    };
    let inputs = FrameInputs::default();
    viewer.sync(&mut r, &inputs);
    assert_eq!(viewer.residency.overview.as_ref().unwrap().bytes(), 512);
    viewer.vram_share = VramShare::Percent25;
    viewer.sync(&mut r, &inputs);
    assert_eq!(viewer.image_texture_budget(), Some(400));
    assert_eq!(viewer.resident_window().unwrap().texture_bytes(4), 128);
    assert_eq!(viewer.residency.overview.as_ref().unwrap().bytes(), 128);
}

#[test]
fn a_refused_texture_is_replanned_before_any_upload() {
    for mode in [roi::LargeImageMode::Tiled, roi::LargeImageMode::Preload] {
        let mut viewer = opened();
        viewer.large_image_mode = mode;
        let mut r = Recorder::default();
        r.image_results
            .extend([Poll::Pending, Poll::Ready(Err("out of memory".into()))]);
        let inputs = FrameInputs::default();
        assert!(viewer.sync(&mut r, &inputs).needs_repaint);
        assert_eq!(
            viewer.image_texture_budget(),
            Some(roi::DEFAULT_IMAGE_BUDGET)
        );
        assert!(uploads(&r.take()).is_empty());
        assert!(viewer.resident_window().is_none());
        viewer.sync(&mut r, &inputs);
        assert_eq!(viewer.image_texture_budget(), Some(1024));
        assert_eq!(r.driver_asks.get(), 1);
        assert_eq!(
            viewer.resident_window().unwrap().texture_size(),
            (W / 2, H / 2)
        );
        assert_eq!(uploads(&r.take()).len(), 2);
        assert!(viewer
            .notices()
            .all(|n| !matches!(n, Notice::DecodeFailed(_))));
    }
}

#[test]
fn a_failed_zoom_replans_the_crop_and_drops_oversized_work() {
    let mut viewer = opened();
    let mut r = Recorder {
        max_2d: W / 2,
        ..Default::default()
    };
    let mut inputs = FrameInputs::default();
    inputs.image.viewport = crate::PhysicalPx::new((W / 2) as f32, H as f32);
    viewer.sync(&mut r, &inputs);
    let coarse = viewer.resident_window().unwrap();
    assert_eq!(coarse.texture_size(), (W / 2, H / 2));
    r.take();

    // The 16x16 crop uses 1024 bytes. Its refusal should limit the
    // subsequent plan to 512 bytes, including any retained overview.
    r.image_results
        .push_back(Poll::Ready(Err("out of memory".into())));
    inputs.image.uv_scale = [0.5, 1.0];
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.image_texture_budget() == Some(512) && v.resident_window().is_some()
    });
    assert!(calls
        .iter()
        .all(|c| !matches!(c, Call::EnsureSize { width, height, .. } if width * height > 128)));
    assert!(viewer.residency.pending_window.is_none());
    assert_eq!(viewer.resident_window().unwrap().stride, 2);

    inputs.image.uv_scale = [0.125, 0.125];
    sync_until(&mut viewer, &mut r, &inputs, |v, _| v.gpu_stride() == 1);
    assert_eq!(viewer.image_texture_budget(), Some(512));
    assert_eq!(r.driver_asks.get(), 1);
}

#[test]
fn even_the_smallest_failed_image_is_not_retried_forever() {
    let mut viewer = opened();
    let mut r = Recorder {
        memory: Some(0),
        ..Default::default()
    };
    r.image_results
        .push_back(Poll::Ready(Err("out of memory".into())));
    let inputs = FrameInputs::default();
    for _ in 0..2 {
        assert!(!viewer.sync(&mut r, &inputs).needs_repaint);
        assert_eq!(viewer.image_texture_budget(), Some(0));
        assert!(r.allocated.is_none());
        assert!(viewer
            .notices()
            .any(|n| matches!(n, Notice::DecodeFailed(_))));
    }
}

/// A viewer with a stack of [`stack_of`] open.
fn opened_as(ty: SampleType, channels: u32, slices: u32, frames: u32) -> Viewer {
    let mut viewer = Viewer::new();
    viewer
        .load_bytes(stack_of(ty, channels, slices, frames), "stack.tif".into())
        .unwrap();
    let dims = viewer.document().unwrap().display.dims();
    assert_eq!(
        (dims.channels, dims.slices, dims.frames),
        (channels as usize, slices as usize, frames as usize)
    );
    viewer
}

/// What each call was, in order, for a test about the order.
fn kinds(calls: &[Call]) -> Vec<&'static str> {
    calls
        .iter()
        .map(|c| match c {
            Call::EnsureSize { .. } => "size",
            Call::Upload { .. } => "upload",
            Call::Lut { .. } => "lut",
            Call::Params(_) => "params",
            Call::ReleaseVolume => "release volume",
            Call::ReleaseImage => "release image",
            Call::UploadVolume { .. } => "upload volume",
            Call::VolumeShare { .. } => "volume share",
            Call::VolumeInterp(_) => "volume interp",
            Call::VolumeTarget { .. } => "volume target",
            Call::VolumeParams(_) => "volume params",
        })
        .collect()
}

/// The planes uploaded, as `(channel, first sample)`.
fn uploads(calls: &[Call]) -> Vec<(usize, f64)> {
    calls
        .iter()
        .filter_map(|c| match c {
            Call::Upload { channel, first, .. } => Some((*channel, *first)),
            _ => None,
        })
        .collect()
}

/// The last thing the composite's shader was given.
fn params(calls: &[Call]) -> CompositeParams {
    calls
        .iter()
        .rev()
        .find_map(|c| match c {
            Call::Params(p) => Some(*p),
            _ => None,
        })
        .expect("the shader was given its params")
}

/// The last thing the ray-march was given.
fn volume_params(calls: &[Call]) -> VolumeParams {
    calls
        .iter()
        .rev()
        .find_map(|c| match c {
            Call::VolumeParams(p) => Some(*p),
            _ => None,
        })
        .expect("the ray-march was given its params")
}

/// The volumes `viewer`'s document keeps, a timepoint each.
fn kept(viewer: &Viewer) -> &crate::volumecache::VolumeCache {
    &viewer.document.as_ref().expect("open").services.volumes
}

/// The shape, format and origin voxels of the one volume uploaded.
fn the_volume(calls: &[Call]) -> ((u32, u32, u32), usize, TexelFormat, Vec<f32>) {
    let mut volumes = calls.iter().filter_map(|c| match c {
        Call::UploadVolume {
            dims,
            channels,
            format,
            corner,
            ..
        } => Some((*dims, *channels, *format, corner.clone())),
        _ => None,
    });
    let volume = volumes.next().expect("a volume was uploaded");
    assert!(volumes.next().is_none(), "one volume, not more");
    volume
}

/// That `got` is `want` to within a unorm16's rounding.
fn assert_near(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {got:?} for {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-5, "{what}: {got:?} for {want:?}");
    }
}

fn channel(min: f32, max: f32, on: bool) -> ChannelParams {
    ChannelParams {
        min_max: [min, max],
        enabled: if on { 1.0 } else { 0.0 },
        is_float: 0.0,
    }
}

/// Sync until `done` says so, and every call made on the way: a volume is
/// built on a thread of its own where there are threads, and lands a few
/// frames later. Without them it is built a share a sync, and lands as many
/// syncs later as its share says.
fn sync_until(
    viewer: &mut Viewer,
    r: &mut Recorder,
    inputs: &FrameInputs,
    mut done: impl FnMut(&Viewer, &[Call]) -> bool,
) -> Vec<Call> {
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut calls = Vec::new();
    loop {
        viewer.sync(r, inputs);
        calls.extend(r.take());
        if done(viewer, &calls) {
            return calls;
        }
        assert!(Instant::now() < deadline, "never came: {:?}", kinds(&calls));
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn volume_uploads(calls: &[Call]) -> Vec<(usize, TexelFormat)> {
    calls
        .iter()
        .filter_map(|c| match c {
            Call::UploadVolume { bytes, format, .. } => Some((*bytes, *format)),
            _ => None,
        })
        .collect()
}

fn uploaded_a_volume(_: &Viewer, calls: &[Call]) -> bool {
    !volume_uploads(calls).is_empty()
}

/// The first sync of a document gives back whatever volume the renderer
/// held, sizes the textures to the frame, uploads every LUT and then the
/// frame's planes, and last gives the shader the windows and the view.
/// The double refuses a texture past the 2D limit it reports, as both
/// backends do, so a sync that sized one would fail every test here even with
/// no upload after it.
#[test]
#[should_panic(expected = "at most 64 x 64")]
fn the_recorder_refuses_a_texture_past_the_limit_it_reports() {
    use scivis_render::ImageRenderer as _;
    let mut gpu = Recorder {
        max_2d: 64,
        ..Recorder::default()
    };
    gpu.ensure_size(64, 64, &[ChannelKind::Int16]);
    gpu.ensure_size(65, 64, &[ChannelKind::Int16]);
}

#[test]
fn changing_depth_uploads_and_bins_the_selected_slice_at_each_timepoint() {
    let mut viewer = opened_as(SampleType::U16, 2, 3, 2);
    let mut recorder = Recorder::default();
    let inputs = FrameInputs {
        histograms: true,
        ..Default::default()
    };
    let mut version = 0;
    for (t, z, first_plane) in [(0, 0, 0), (0, 2, 4), (1, 2, 10), (1, 0, 6)] {
        let mut doc = viewer.document_mut().unwrap();
        doc.set_frame(t);
        doc.set_slice(z);
        viewer.sync(&mut recorder, &inputs);
        assert_eq!(
            uploads(&recorder.take()),
            [(0, sample(first_plane)), (1, sample(first_plane + 1))]
        );
        let new_version = viewer.document().unwrap().histograms().version();
        assert!(new_version > version);
        version = new_version;
    }
}

#[test]
fn a_first_sync_sizes_colours_and_fills_the_textures_then_sets_the_shader() {
    let mut viewer = opened();
    let mut r = Recorder::default();
    let outcome = viewer.sync(&mut r, &FrameInputs::default());
    let calls = r.take();
    assert_eq!(
        kinds(&calls),
        [
            "release volume",
            "release image",
            "size",
            "lut",
            "lut",
            "upload",
            "upload",
            "params"
        ]
    );
    let Call::EnsureSize {
        width,
        height,
        kinds: sized,
    } = &calls[2]
    else {
        unreachable!()
    };
    assert_eq!(
        (*width, *height, sized.as_slice()),
        (W, H, [ChannelKind::Int16, ChannelKind::Int16].as_slice())
    );
    for call in &calls {
        if let Call::Upload {
            kind,
            width,
            height,
            ..
        } = call
        {
            assert_eq!((*kind, *width, *height), (ChannelKind::Int16, W, H));
        }
    }
    assert_eq!(uploads(&calls), [(0, sample(0)), (1, sample(1))]);
    let p = params(&calls);
    assert_eq!(
        (p.num_channels, p.uv_offset, p.uv_scale),
        (2, [0.0, 0.0], [1.0, 1.0])
    );
    // Each window as the file's own: the stack's samples are one value a
    // plane, so the seeded windows are the ones the display chose.
    let display = &viewer.document().unwrap().display;
    for (c, s) in display.settings().iter().enumerate() {
        assert_eq!(
            p.channels[c],
            channel(s.window.lo, s.window.hi, true),
            "channel {c}"
        );
    }
    assert!(!outcome.needs_repaint);
    assert_eq!(viewer.gpu_stride(), 1);
    assert!(!viewer.over_texture_limit());
    assert_eq!(viewer.resident_window(), Some(Roi::full(W, H)));
}

/// With nothing changed the textures are left as they are: the size is
/// asked for again (a no-op in a backend) and the shader given its params,
/// and nothing is uploaded.
#[test]
fn a_sync_with_nothing_changed_uploads_nothing() {
    let mut viewer = opened();
    let mut r = Recorder::default();
    viewer.sync(&mut r, &FrameInputs::default());
    r.take();
    viewer.sync(&mut r, &FrameInputs::default());
    assert_eq!(kinds(&r.take()), ["size", "params"]);
}

/// Another frame is its planes and nothing else: the LUTs stay.
#[test]
fn another_frame_is_its_planes_alone() {
    let mut viewer = opened();
    let mut r = Recorder::default();
    viewer.sync(&mut r, &FrameInputs::default());
    r.take();
    viewer.document_mut().unwrap().set_frame(2);
    viewer.sync(&mut r, &FrameInputs::default());
    let calls = r.take();
    assert_eq!(kinds(&calls), ["size", "upload", "upload", "params"]);
    assert_eq!(uploads(&calls), [(0, sample(4)), (1, sample(5))]);
}

#[cfg(feature = "threads")]
#[test]
fn playing_a_windowed_stack_does_not_prefetch_whole_frames() {
    let mut viewer = opened();
    viewer.playback.play();
    let mut r = Recorder {
        max_2d: W / 2,
        ..Recorder::default()
    };
    viewer.sync(&mut r, &FrameInputs::default());
    assert!(viewer.over_texture_limit());
    assert!(viewer.document().unwrap().services.prefetch.is_none());
}

/// A channel switched off is not uploaded, and the shader is told it is
/// off; switched on again, it is uploaded with the rest of the frame, since
/// its texture holds nothing of it.
#[test]
fn a_channel_switched_off_is_left_out_until_it_is_on_again() {
    let mut viewer = opened();
    let mut r = Recorder::default();
    viewer.sync(&mut r, &FrameInputs::default());
    r.take();

    let mut doc = viewer.document_mut().unwrap();
    assert!(doc.display_mut().set_enabled(1, false));
    viewer.sync(&mut r, &FrameInputs::default());
    let calls = r.take();
    assert_eq!(uploads(&calls), [(0, sample(0))]);
    let p = params(&calls);
    assert_eq!((p.channels[0].enabled, p.channels[1].enabled), (1.0, 0.0));
    assert_eq!(p.num_channels, 2);

    // Another frame while it is off: still only channel 0.
    viewer.document_mut().unwrap().set_frame(1);
    viewer.sync(&mut r, &FrameInputs::default());
    assert_eq!(uploads(&r.take()), [(0, sample(2))]);

    let mut doc = viewer.document_mut().unwrap();
    assert!(doc.display_mut().set_enabled(1, true));
    viewer.sync(&mut r, &FrameInputs::default());
    let calls = r.take();
    assert_eq!(uploads(&calls), [(0, sample(2)), (1, sample(3))]);
    assert_eq!(params(&calls).channels[1].enabled, 1.0);
}

/// New LUTs are uploaded, every channel's, and nothing else is.
#[test]
fn new_luts_are_uploaded_without_the_frame() {
    let mut viewer = opened();
    let mut r = Recorder::default();
    viewer.sync(&mut r, &FrameInputs::default());
    let first: Vec<Call> = r.take();
    let tops = |calls: &[Call]| -> Vec<(usize, [u8; 3])> {
        calls
            .iter()
            .filter_map(|c| match c {
                Call::Lut { channel, top } => Some((*channel, *top)),
                _ => None,
            })
            .collect()
    };
    assert_eq!(tops(&first), [(0, [255; 3]), (1, [255; 3])], "grays");

    viewer.set_pseudocolor(true);
    viewer.sync(&mut r, &FrameInputs::default());
    let calls = r.take();
    assert_eq!(kinds(&calls), ["size", "lut", "lut", "params"]);
    assert_eq!(
        tops(&calls),
        [(0, [255, 0, 0]), (1, [0, 255, 0])],
        "the standard channel palette"
    );
}

/// A contrast window and the part of the image on screen reach the shader
/// on the next sync, with nothing uploaded for either: a 16-bit channel's
/// window in the file's own units, which its R16Uint texture holds, and the
/// view's UV window as it was asked for, the whole frame being resident.
#[test]
fn a_window_and_the_view_reach_the_shader_alone() {
    let mut viewer = opened();
    let mut r = Recorder::default();
    viewer.sync(&mut r, &FrameInputs::default());
    r.take();

    let mut doc = viewer.document_mut().unwrap();
    assert!(doc.display_mut().set_window(0, Window::new(100.0, 5000.0)));
    let mut inputs = FrameInputs::default();
    inputs.image.uv_offset = [0.25, 0.125];
    inputs.image.uv_scale = [0.5, 0.25];
    viewer.sync(&mut r, &inputs);
    let calls = r.take();
    assert_eq!(kinds(&calls), ["size", "params"]);
    let p = params(&calls);
    assert_eq!(p.channels[0], channel(100.0, 5000.0, true));
    assert_eq!((p.uv_offset, p.uv_scale), ([0.25, 0.125], [0.5, 0.25]));
}

/// A frame wider than the device's 2D textures is not sent whole: the
/// textures are sized to a window of it that fits, every plane uploaded is
/// that size, and the shader is told where the part of the image on screen
/// lies in that window. Zoomed in on the right half here, which fits at full
/// resolution once the window for it lands. On every sync the view is mapped
/// onto the window resident when it ends.
#[test]
fn a_frame_past_the_texture_limit_is_sent_as_a_window_that_fits() {
    let mut viewer = opened();
    let mut r = Recorder {
        max_2d: W / 2,
        ..Recorder::default()
    };
    let mut inputs = FrameInputs::default();
    inputs.image.uv_offset = [0.5, 0.0];
    inputs.image.uv_scale = [0.5, 1.0];
    inputs.image.viewport = crate::PhysicalPx::new((W / 2) as f32, H as f32);
    let (offset, scale) = (inputs.image.uv_offset, inputs.image.uv_scale);
    let mut syncs = 0;
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, calls| {
        syncs += 1;
        let resident = v.resident_window().expect("a window is resident");
        let p = params(calls);
        assert_eq!(
            (p.uv_offset, p.uv_scale),
            resident.map_uv(W, H, offset, scale),
            "sync {syncs}: the view on {resident:?}"
        );
        resident.stride == 1
    });
    assert!(viewer.over_texture_limit());
    let roi = viewer.resident_window().unwrap();
    assert!(!roi.covers_whole_frame(W, H), "{roi:?}");
    let (tw, th) = roi.texture_size();
    assert!(tw <= W / 2 && th <= W / 2, "{roi:?}");
    let sizes: Vec<(u32, u32)> = calls
        .iter()
        .filter_map(|c| match c {
            Call::EnsureSize { width, height, .. } => Some((*width, *height)),
            _ => None,
        })
        .collect();
    assert_eq!(sizes.last(), Some(&(tw, th)));
    for call in &calls {
        if let Call::Upload { width, height, .. } = call {
            assert!(*width <= W / 2 && *height <= W / 2);
        }
    }
    // Planes of frame 0, of both channels.
    let planes = uploads(&calls);
    assert!(planes.contains(&(0, sample(0))) && planes.contains(&(1, sample(1))));
    assert_eq!(viewer.gpu_stride(), 1);
    // The view asked for, mapped onto the window resident: not what was
    // asked, which is in the whole image's terms.
    let p = params(&calls);
    let mapped = roi.map_uv(W, H, inputs.image.uv_offset, inputs.image.uv_scale);
    assert_eq!((p.uv_offset, p.uv_scale), mapped);
    assert_ne!(mapped, (inputs.image.uv_offset, inputs.image.uv_scale));
}

/// A zoom into a frame past the texture limit keeps the coarse view of all of
/// it on screen while the window for the zoom is built, and on every sync the
/// shader is told where the view lies on the window resident as that sync
/// ends. The finer window lands during a sync that planned against the coarse
/// one (from the worker, or built inline where there are no threads), and
/// mapping from the window planned would draw that frame with the wrong part
/// of the image.
#[test]
fn a_zoom_past_the_texture_limit_maps_every_frame_onto_the_window_held() {
    let mut viewer = opened();
    let mut r = Recorder {
        max_2d: W / 2,
        ..Recorder::default()
    };
    // All of the frame first, at the stride that fits.
    let mut inputs = FrameInputs::default();
    inputs.image.viewport = crate::PhysicalPx::new((W / 2) as f32, (H / 2) as f32);
    sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.resident_window().is_some()
    });
    let coarse = viewer.resident_window().unwrap();
    assert!(
        coarse.spans_whole_frame(W, H) && coarse.stride > 1,
        "{coarse:?}"
    );

    // Then the right half, which fits at full resolution.
    inputs.image.uv_offset = [0.5, 0.0];
    inputs.image.uv_scale = [0.5, 1.0];
    inputs.image.viewport = crate::PhysicalPx::new((W / 2) as f32, H as f32);
    let (offset, scale) = (inputs.image.uv_offset, inputs.image.uv_scale);
    let mut held = Vec::new();
    sync_until(&mut viewer, &mut r, &inputs, |v, calls| {
        let resident = v.resident_window().expect("a window is resident");
        held.push(resident);
        let p = params(calls);
        assert_eq!(
            (p.uv_offset, p.uv_scale),
            resident.map_uv(W, H, offset, scale),
            "sync {} of the zoom: the view on {resident:?}",
            held.len()
        );
        resident.stride == 1
    });
    let fine = *held.last().unwrap();
    assert!(
        !fine.spans_whole_frame(W, H) && fine.x >= W / 2 - 1,
        "{fine:?}"
    );
    // Mapped onto the coarse window, the view would have been another.
    assert_ne!(
        coarse.map_uv(W, H, offset, scale),
        fine.map_uv(W, H, offset, scale)
    );
}

/// The memory a document's caches hold is the viewer's one budget, the window
/// worker's bands as well as the interface thread's: it is shared out between
/// them once they have something to keep, and goes back as the document does,
/// for the next one to have.
#[test]
fn the_caches_of_a_document_share_the_viewers_budget() {
    use crate::bandcache::{IDLE_CACHE_BYTES, MAX_CACHE_BYTES};
    const TOTAL: u64 = 16 << 20;
    let limits = |v: &Viewer| -> Vec<u64> {
        let report = v.memory_budget().report();
        report.iter().map(|a| a.limit).collect()
    };
    let used = |v: &Viewer| -> u64 { v.memory_budget().report().iter().map(|a| a.used).sum() };

    let mut viewer = opened();
    viewer.set_memory_budget(TOTAL);
    assert!(
        limits(&viewer).is_empty(),
        "nothing kept yet, so nothing asked for"
    );

    // All of the frame at the stride that fits, and then the right half at
    // full resolution, which the worker cuts from decoded bands.
    let mut r = Recorder {
        max_2d: W / 2,
        ..Recorder::default()
    };
    let mut inputs = FrameInputs::default();
    inputs.image.viewport = crate::PhysicalPx::new((W / 2) as f32, (H / 2) as f32);
    sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.resident_window().is_some()
    });
    inputs.image.uv_offset = [0.5, 0.0];
    inputs.image.uv_scale = [0.5, 1.0];
    inputs.image.viewport = crate::PhysicalPx::new((W / 2) as f32, H as f32);
    sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.resident_window().is_some_and(|w| w.stride == 1)
    });
    if cfg!(feature = "threads") {
        let asked = IDLE_CACHE_BYTES + MAX_CACHE_BYTES;
        let cut = |share: u64| TOTAL * share / asked;
        assert_eq!(
            limits(&viewer),
            [cut(IDLE_CACHE_BYTES), cut(MAX_CACHE_BYTES)],
            "this thread's bands and the worker's"
        );
    } else {
        assert_eq!(limits(&viewer), [TOTAL], "no worker, no second cache");
    }
    // Each holds the one band there is of frame 0, of both channels.
    let band = u64::from(W * H) * 2 * 2;
    assert_eq!(used(&viewer), band * limits(&viewer).len() as u64);

    // Another file: nothing of the last one is charged once its worker, which
    // is told to stop rather than waited for, has let go, and the next one
    // asks for nothing until it has a band to keep.
    viewer
        .load_bytes(stack_of(SampleType::U8, 1, 1, 2), "next.tif".into())
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !limits(&viewer).is_empty() {
        assert!(Instant::now() < deadline, "{:?}", viewer.memory_budget());
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(viewer.memory_budget().total(), TOTAL);
}

/// In the 3D view: no planes, the volume built within the selected ceiling
/// (the default budget when the renderer cannot say), uploaded once
/// as the device stores it, and the ray-march set every frame, at the
/// reduction the frontend asks for. The free memory is asked for once, for
/// the build: it can cost the driver a system call or two, so not on each of
/// the frames the build takes, nor after.
#[test]
fn the_volume_uses_the_selected_share_and_sets_the_shader_every_frame() {
    for free in [Some(1u64 << 30), None, Some(10 << 20)] {
        let mut viewer = opened();
        viewer.view_mode = ViewMode::Volume;
        let mut r = Recorder {
            memory: free,
            ..Recorder::default()
        };
        let mut inputs = FrameInputs::default();
        inputs.volume.downscale = 2;
        let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
        let budget = viewer.volume_texture_budget().unwrap();
        assert!(budget <= VramShare::Percent95.budget(free, crate::volume::DEFAULT_VOLUME_BUDGET));
        assert!(budget >= volume_uploads(&calls)[0].0);
        assert!(uploads(&calls).is_empty(), "no 2D planes in 3D");
        assert_eq!(
            calls
                .iter()
                .filter(|c| matches!(c, Call::ReleaseVolume))
                .count(),
            1
        );
        let Some(Call::UploadVolume {
            dims,
            channels,
            format,
            ..
        }) = calls
            .iter()
            .find(|c| matches!(c, Call::UploadVolume { .. }))
        else {
            unreachable!()
        };
        // Three frames deep, two channels, 16-bit as this device stores it.
        assert_eq!(
            (*dims, *channels, *format),
            ((W, H, 3), 2, TexelFormat::Unorm16)
        );
        assert!(viewer.volume_built());

        // Every frame after: the ray-march's settings, and no upload.
        let outcome = viewer.sync(&mut r, &inputs);
        let calls = r.take();
        assert!(!outcome.needs_repaint);
        assert_eq!(
            kinds(&calls),
            ["volume interp", "volume target", "volume params"]
        );
        let [vw, vh] = inputs.volume.viewport.whole();
        assert!(matches!(calls[0], Call::VolumeInterp(VolumeInterp::Linear)));
        assert!(matches!(
            calls[1],
            Call::VolumeTarget { width, height, downscale: 2 } if (width, height) == (vw, vh)
        ));
        let Call::VolumeParams(p) = &calls[2] else {
            unreachable!()
        };
        assert_eq!(p.num_channels, 2);
        assert_eq!(
            p.max_steps,
            inputs.volume.max_steps(2, VolumeInterp::Linear)
        );
        assert_eq!(
            r.driver_asks.get(),
            2,
            "the free memory, asked once for the 2D textures, once for the volume"
        );
        assert_eq!(p.enabled[..2], [1.0, 1.0]);
        // The windows in the volume's units: a 16-bit channel's divided by
        // 65535, as its unorm texels are.
        let s = &viewer.document().unwrap().display.settings()[0];
        for (got, want) in p.windows[..2].iter().zip([s.window.lo, s.window.hi]) {
            assert!((got - want / 65535.0).abs() < 1e-6, "{got} for {want}");
        }
    }
}

#[test]
fn a_small_volume_stays_uploaded_at_every_ceiling() {
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder {
        memory: Some(100_000),
        ..Default::default()
    };
    let inputs = FrameInputs::default();
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    let bytes = VolumeLayout::new((W, H, 3), 2, TexelFormat::Unorm16).total_bytes();
    assert_eq!(volume_uploads(&calls), [(bytes, TexelFormat::Unorm16)]);
    assert_eq!(viewer.volume_texture_budget(), Some(95_000));
    let generation = viewer.residency.volume.generation;
    for share in VramShare::ALL {
        viewer.vram_share = share;
        viewer.sync(&mut r, &inputs);
        assert_eq!(viewer.volume_texture_budget(), Some(share as usize * 1000));
        assert_eq!(generation, viewer.residency.volume.generation);
        assert!(!r
            .take()
            .iter()
            .any(|c| matches!(c, Call::UploadVolume { .. } | Call::ReleaseVolume)));
    }
    assert_eq!(
        r.driver_asks.get(),
        2,
        "once for the 2D textures, once for the volume"
    );
}

#[test]
fn live_volume_changes_replace_only_the_resolution_that_no_longer_fits() {
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    let inputs = FrameInputs::default();
    let mut r = Recorder {
        memory: Some(8_000),
        ..Default::default()
    };
    let full = VolumeLayout::new((W, H, 3), 2, TexelFormat::Unorm16).total_bytes();
    assert!(full < 7600 && full > 2000);
    let mut previous = None;
    for share in [
        VramShare::Percent95,
        VramShare::Percent25,
        VramShare::Percent95,
    ] {
        viewer.vram_share = share;
        let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
        let uploaded = volume_uploads(&calls);
        assert_eq!(uploaded.len(), 1);
        let bytes = uploaded[0].0;
        assert!(bytes <= viewer.volume_texture_budget().unwrap());
        assert_eq!(bytes == full, share == VramShare::Percent95);
        assert_ne!(previous, Some(bytes));
        previous = Some(bytes);
        // What the driver says is free falls as the volume is made (the
        // recorder's headroom is its memory less what it holds); the
        // baseline must not, nor must another process taking the rest.
        r.memory = Some(0);
    }
    assert_eq!(
        r.driver_asks.get(),
        2,
        "once for the 2D textures, once for the volume"
    );
    viewer.view_mode = ViewMode::Movie;
    viewer.vram_share = VramShare::Percent25;
    viewer.sync(&mut r, &inputs);
    assert!(!viewer.volume_built());
    assert!(r.take().iter().any(|c| matches!(c, Call::ReleaseVolume)));
}

#[test]
fn a_volume_with_no_budget_never_uploads_over_the_limit() {
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder {
        memory: Some(0),
        ..Default::default()
    };
    for _ in 0..2 {
        assert!(!viewer.sync(&mut r, &FrameInputs::default()).needs_repaint);
        assert_eq!(viewer.volume_texture_budget(), Some(0));
        assert!(volume_uploads(&r.take()).is_empty());
        assert!(!viewer.volume_building());
        assert!(matches!(
            viewer.notices.get(NoticeKind::Volume),
            Some(Notice::Volume(VolumeNote::NoRoom(_)))
        ));
    }
}

/// How the device stores a volume is the renderer's to say: a device that
/// filters no 16-bit unorm (wgpu without the feature) gets the same stack
/// as half floats.
#[test]
fn the_volume_is_packed_as_the_device_stores_it() {
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder {
        caps: VolumeCaps {
            max_3d_size: 2048,
            unorm16: false,
            float32: false,
            half_floats: true,
        },
        ..Recorder::default()
    };
    let calls = sync_until(
        &mut viewer,
        &mut r,
        &FrameInputs::default(),
        uploaded_a_volume,
    );
    assert_eq!(volume_uploads(&calls)[0].1, TexelFormat::Float16);
}

/// A volume the GPU refuses after its upload returned (WebGPU says so a
/// frame or more later) is rebuilt at no more than half its size: the
/// budget of the next build is capped there, and what is shown is said to
/// be reduced, also once the smaller one is up.
#[test]
fn a_volume_refused_late_is_rebuilt_at_half_its_size() {
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder {
        memory: Some(4 << 30),
        ..Recorder::default()
    };
    let inputs = FrameInputs::default();
    sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    let identity = viewer.volume_identity();
    let generation = viewer.residency.volume.generation;
    assert!(viewer.volume_texture_budget().unwrap() <= VramShare::Percent95.image_budget(r.memory));

    r.late = Some((VolumeUploadError::OutOfMemory("no room".into()), 512 * MB));
    let outcome = viewer.sync(&mut r, &inputs);
    assert!(outcome.needs_repaint, "a rebuild needs frames of its own");
    let res = &viewer.residency.volume;
    assert_ne!(res.generation, generation);
    assert_eq!(res.budget_cap, Some(256 * MB));
    assert_eq!(
        viewer.volume_identity(),
        identity,
        "the same volume, smaller"
    );
    assert_eq!(
        viewer.notices.get(NoticeKind::Volume),
        Some(&Notice::Volume(VolumeNote::Reduced))
    );

    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    assert!(viewer.volume_texture_budget().unwrap() <= 256 * MB);
    assert_eq!(r.driver_asks.get(), 3, "asked again for the rebuild, once");
    assert_eq!(volume_uploads(&calls).len(), 1);
    assert!(viewer.volume_built());
    assert_eq!(
        viewer.notices.get(NoticeKind::Volume),
        Some(&Notice::Volume(VolumeNote::Reduced)),
        "still a reduced copy"
    );
}

/// A late refusal of a volume no longer wanted — the residency moved on to
/// another build since — is the old volume's business, and changes nothing.
#[test]
fn a_late_refusal_of_a_volume_no_longer_wanted_is_ignored() {
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let inputs = FrameInputs::default();
    sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    viewer.residency.volume.rebuild();
    let generation = viewer.residency.volume.generation;
    r.late = Some((VolumeUploadError::OutOfMemory("no room".into()), 512 * MB));
    viewer.sync(&mut r, &inputs);
    assert_eq!(viewer.residency.volume.generation, generation);
    assert_eq!(viewer.residency.volume.budget_cap, None);
    assert_eq!(viewer.notices.get(NoticeKind::Volume), None);
}

/// The shares of volumes handed over, as `(bytes, last)`.
fn shares(calls: &[Call]) -> Vec<(u64, bool)> {
    calls
        .iter()
        .filter_map(|c| match c {
            Call::VolumeShare { bytes, done, .. } => Some((*bytes, *done)),
            _ => None,
        })
        .collect()
}

/// A new volume of 256 MB (224 slices of 1024 x 1024 bytes, and its
/// coarser levels: 255.9 MB) handed over 64 MB a sync is up in four syncs,
/// and built, to be drawn, only then.
#[test]
fn a_new_256_mb_volume_at_64_mb_a_sync_is_up_in_four() {
    const SHARE: u64 = 64 << 20;
    let volume = Arc::new(zeroed((1024, 1024, 224)));
    let bytes = volume.layout.total_bytes() as u64;
    assert!(bytes > 3 * SHARE && bytes <= 4 * SHARE, "{bytes}");
    let mut r = Recorder::default();
    let mut res = VolumeResidency::default();
    let mut notices = Notices::default();
    let key = (res.generation, 0, Level::Full);
    let mut more = upload_volume(&mut r, volume, key, &mut res, &mut notices, SHARE);
    let mut syncs = 1;
    while more {
        assert!(r.volume_pending(), "not drawn while part written");
        assert_eq!((res.built_frame, res.uploaded_generation), (None, None));
        more = continue_upload(&mut r, &mut res, &mut notices, SHARE);
        syncs += 1;
        assert!(syncs < 100, "never up");
    }
    assert_eq!(syncs, 4);
    let handed = shares(&r.take());
    assert_eq!(handed.len(), 4);
    assert!(handed.iter().all(|&(b, _)| b <= SHARE), "{handed:?}");
    assert_eq!(handed.iter().map(|s| s.0).sum::<u64>(), bytes);
    assert!(!r.volume_pending());
    assert_eq!(res.built_frame, Some(0));
    assert_eq!(res.uploaded_generation, Some(res.generation));
    assert!(res.uploading.is_none(), "let go of");
}

/// The 3D view of a stack of 112 16-bit planes of `W` x `H`, its volume
/// handed over `share` bytes a sync, synced until the sync it lands in.
/// 112 KB, and its coarser levels: 128 KB less 32 bytes, a 256 MB volume
/// scaled down 2048 times.
fn landing_a_volume(share: u64) -> (Viewer, Recorder, FrameInputs, Vec<Call>) {
    let mut viewer = opened_as(SampleType::U16, 1, 1, 112);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.upload_bytes = share;
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    (viewer, r, inputs, calls)
}

/// A volume that needs new textures is handed over the share of it a sync
/// says, and drawn, or said to be built, only once all of it is up: in the
/// meantime the frontend shows it loading, and is asked for every frame.
/// Handed over in one sync, as it was, entering 3D with a large volume froze
/// the view for as long as the whole upload took.
#[test]
fn a_new_volume_is_handed_over_a_share_a_sync_and_drawn_once_all_up() {
    // 64 MB a sync for 256 MB, scaled as the volume is.
    let share = 32 << 10;
    let (mut viewer, mut r, inputs, calls) = landing_a_volume(share);
    let (bytes, _) = volume_uploads(&calls)[0];
    assert!(
        bytes as u64 > 3 * share && bytes as u64 <= 4 * share,
        "{bytes}"
    );
    let mut handed = shares(&calls);
    let mut syncs = 1;
    while !viewer.volume_built() {
        assert!(viewer.volume_building(), "sync {syncs}");
        assert!(r.volume_pending(), "not drawn while part written");
        let outcome = viewer.sync(&mut r, &inputs);
        let calls = r.take();
        assert!(
            outcome.needs_repaint || viewer.volume_built(),
            "sync {syncs}"
        );
        assert!(
            volume_uploads(&calls).is_empty(),
            "the same volume, not again"
        );
        handed.extend(shares(&calls));
        syncs += 1;
        assert!(syncs < 100, "never up");
    }
    assert_eq!(syncs, 4);
    assert_eq!(handed.len(), 4);
    assert!(handed.iter().all(|&(b, _)| b <= share), "{handed:?}");
    assert_eq!(handed.iter().map(|s| s.0).sum::<u64>(), bytes as u64);
    assert_eq!(
        handed.iter().map(|s| s.1).collect::<Vec<_>>(),
        [false, false, false, true]
    );
    assert!(!viewer.volume_building());
    assert!(!r.volume_pending());
    assert_eq!(
        viewer.residency.volume.uploaded_generation,
        Some(viewer.residency.volume.generation)
    );
    // And then it is up: nothing more to hand over.
    assert!(!viewer.sync(&mut r, &inputs).needs_repaint);
    assert!(shares(&r.take()).is_empty());
}

/// A step through time refills the textures of the volume on show: in one
/// sync, however small the share, so the view never shows part of one
/// timepoint over another. The one before stays drawn until it is in.
#[test]
fn a_step_through_time_refills_the_volume_in_one_sync() {
    // One channel, four slices, three timepoints.
    let mut viewer = opened_as(SampleType::U16, 1, 4, 3);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.upload_bytes = 1;
    sync_until(&mut viewer, &mut r, &inputs, |v, _| v.volume_built());
    viewer.document_mut().unwrap().set_frame(2);
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, calls| {
        assert!(v.volume_built(), "the timepoint before stays up");
        uploaded_a_volume(v, calls)
    });
    let (bytes, _) = volume_uploads(&calls)[0];
    assert_eq!(shares(&calls), [(bytes as u64, true)]);
    assert!(!viewer.volume_building());
    let (dims, _, _, origin) = the_volume(&calls);
    assert_eq!(dims, (W, H, 4));
    assert_near(&origin, &[(sample(8) / 65535.0) as f32], "timepoint 2");
}

/// Time moving on while the first volume of a 4D stack is handed over, as
/// it does while a movie plays, leaves that volume to be finished: it is up
/// and drawn as many syncs later as it has shares, and only then is the
/// timepoint on show built, to refill it in one sync. Never more than a
/// share a sync. With threads, each newer timepoint's build used to land
/// mid-upload and start it again from its first share, so a movie whose
/// timepoints built sooner than a volume was handed over showed none.
#[test]
fn time_moving_on_mid_upload_lets_the_first_volume_finish() {
    // One channel, 64 slices, three timepoints: 64 KB at level 0, a slice
    // of it a sync.
    let mut viewer = opened_as(SampleType::U16, 1, 64, 3);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.upload_bytes = 1;
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    let (bytes, _) = volume_uploads(&calls)[0];
    let mut handed = shares(&calls);
    assert_eq!(handed.len(), 1);
    let mut syncs = 1;
    while !viewer.volume_built() {
        // On to the next timepoint every four syncs, and time for a build
        // of it to land in between.
        if syncs % 4 == 0 {
            viewer.document_mut().unwrap().set_frame(syncs / 4 % 3);
        }
        std::thread::sleep(Duration::from_millis(2));
        let outcome = viewer.sync(&mut r, &inputs);
        let calls = r.take();
        assert!(
            volume_uploads(&calls).is_empty(),
            "sync {syncs}: another volume begun mid-upload"
        );
        let now = shares(&calls);
        assert_eq!(now.len(), 1, "sync {syncs}: {now:?}");
        assert!(
            outcome.needs_repaint || viewer.volume_built(),
            "sync {syncs}"
        );
        handed.extend(now);
        syncs += 1;
        assert!(syncs < 1000, "never up");
    }
    assert_eq!(handed.iter().map(|s| s.0).sum::<u64>(), bytes as u64);
    let (before, last) = handed.split_at(handed.len() - 1);
    assert!(last[0].1 && before.iter().all(|s| !s.1), "one volume, once");
    assert_eq!(viewer.residency.volume.built_frame, Some(0), "the first");
    assert!(!r.volume_pending(), "drawn");

    // Then the timepoint on show, in one sync.
    viewer.document_mut().unwrap().set_frame(2);
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, calls| {
        assert!(v.volume_built(), "the first stays up");
        uploaded_a_volume(v, calls)
    });
    let (bytes, _) = volume_uploads(&calls)[0];
    assert_eq!(shares(&calls), [(bytes as u64, true)]);
    assert_eq!(viewer.residency.volume.built_frame, Some(2));
}

/// Reassigning the axes while a volume is being handed over gives back what
/// the renderer holds of it, as it would all of it, and the volume of the
/// new arrangement is built and handed over in its place.
#[test]
fn an_override_while_a_volume_is_handed_over_gives_it_back() {
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.upload_bytes = 1;
    sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    let up = viewer
        .residency
        .volume
        .uploading
        .as_ref()
        .expect("under way");
    let volume = Arc::downgrade(&up.volume);
    viewer.set_dimension_order(3, 1, 2);
    viewer.sync(&mut r, &inputs);
    let calls = r.take();
    assert!(
        matches!(calls[0], Call::ReleaseVolume),
        "{:?}",
        kinds(&calls)
    );
    assert!(r.sliced.is_none(), "given back");
    // And by the viewer, after the renderer: the last to let go of a large
    // volume frees it, which is not to be the renderer's call (see
    // `let_go`).
    assert!(viewer.residency.volume.given_up.is_empty());
    assert_eq!(volume.strong_count(), 0, "let go of");
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| v.volume_built());
    let (dims, _, _, _) = the_volume(&calls);
    assert_eq!(dims, (W, H, 2), "of the new arrangement");
}

/// Another document opened while a volume is being handed over: the
/// volume is held until the renderer has given back its part of it, at the
/// new document's first sync, and let go of then, the last to hold it.
#[test]
fn a_document_opened_mid_upload_lets_the_volume_go_once_the_renderer_has() {
    let (mut viewer, mut r, _, _) = landing_a_volume(1 << 10);
    let up = viewer
        .residency
        .volume
        .uploading
        .as_ref()
        .expect("under way");
    let volume = Arc::downgrade(&up.volume);
    let next = stack_of(SampleType::U16, 1, 1, 3);
    viewer.load_bytes(next, "next.tif".into()).unwrap();
    assert_eq!(
        volume.strong_count(),
        2,
        "the renderer's and the one given up"
    );
    viewer.sync(&mut r, &FrameInputs::default());
    let calls = r.take();
    assert!(
        matches!(calls[0], Call::ReleaseVolume),
        "{:?}",
        kinds(&calls)
    );
    assert_eq!(volume.strong_count(), 0, "let go of");
}

/// A lower VRAM limit while a volume is being handed over, under which it
/// would be built smaller, gives back what the renderer holds of it, and the
/// smaller one is handed over instead. One that leaves it as it was planned
/// leaves the upload be.
#[test]
fn a_lower_limit_while_a_volume_is_handed_over_replaces_it_if_it_no_longer_fits() {
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder {
        memory: Some(10_000),
        ..Default::default()
    };
    let mut inputs = FrameInputs::default();
    inputs.volume.upload_bytes = 1;
    let full = VolumeLayout::new((W, H, 3), 2, TexelFormat::Unorm16).total_bytes();
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    assert_eq!(volume_uploads(&calls)[0].0, full);
    let generation = viewer.residency.volume.generation;

    // 95% to 75% of 10000 bytes: room for it still.
    assert!(full < 7500);
    viewer.vram_share = VramShare::Percent75;
    viewer.sync(&mut r, &inputs);
    let calls = r.take();
    assert!(!calls
        .iter()
        .any(|c| matches!(c, Call::ReleaseVolume | Call::UploadVolume { .. })));
    assert_eq!(shares(&calls).len(), 1, "a share more of it");
    assert_eq!(viewer.residency.volume.generation, generation);

    // 25%: not.
    viewer.vram_share = VramShare::Percent25;
    viewer.sync(&mut r, &inputs);
    let calls = r.take();
    assert!(
        matches!(calls[0], Call::ReleaseVolume),
        "{:?}",
        kinds(&calls)
    );
    assert_ne!(viewer.residency.volume.generation, generation);
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| v.volume_built());
    let uploaded = volume_uploads(&calls);
    assert_eq!(uploaded.len(), 1);
    assert!(uploaded[0].0 < full && uploaded[0].0 <= 2500);
}

/// A volume the GPU says late it had no room for, while it is being handed
/// over (WebGPU), is rebuilt at no more than half its size, as one refused
/// once all of it is up: the renderer has let go of it, and nothing more of
/// it is handed over.
#[test]
fn a_volume_refused_late_while_handed_over_is_rebuilt_at_half_its_size() {
    let (mut viewer, mut r, inputs, _) = landing_a_volume(1 << 10);
    let generation = viewer.residency.volume.generation;
    assert!(viewer.residency.volume.uploading.is_some());
    r.late = Some((VolumeUploadError::OutOfMemory("no room".into()), 512 * MB));
    let outcome = viewer.sync(&mut r, &inputs);
    assert!(outcome.needs_repaint);
    let res = &viewer.residency.volume;
    assert_ne!(res.generation, generation);
    assert_eq!(res.budget_cap, Some(256 * MB));
    assert!(res.uploading.is_none());
    assert!(shares(&r.take()).is_empty(), "nothing more of it");
    assert_eq!(
        viewer.notices.get(NoticeKind::Volume),
        Some(&Notice::Volume(VolumeNote::Reduced))
    );
    sync_until(&mut viewer, &mut r, &inputs, |v, _| v.volume_built());
}

/// A volume too small to be built any smaller, refused late while it is
/// handed over, is not handed over again on every frame, as one refused
/// whole is not.
#[test]
fn a_small_volume_refused_late_while_handed_over_is_not_retried() {
    let (mut viewer, mut r, inputs, _) = landing_a_volume(1 << 10);
    r.late = Some((VolumeUploadError::OutOfMemory("no room".into()), 1000));
    viewer.sync(&mut r, &inputs);
    assert!(matches!(
        viewer.notices.get(NoticeKind::Volume),
        Some(Notice::Volume(VolumeNote::NoRoom(_)))
    ));
    for _ in 0..3 {
        viewer.sync(&mut r, &inputs);
        let calls = r.take();
        assert!(volume_uploads(&calls).is_empty() && shares(&calls).is_empty());
    }
    assert!(!viewer.volume_building());
}

/// A finished one-channel 8-bit volume of `dims` voxels, all zero, as
/// `PackedVolume::finish` would leave it: every level and brick maximum the
/// size its layout says, which is what an upload checks. Allocated zeroed
/// and never written, so even a large one costs no time and touches no
/// memory.
fn zeroed(dims: (u32, u32, u32)) -> PackedVolume {
    let layout = VolumeLayout::new(dims, 1, TexelFormat::Unorm8);
    let mut volume = PackedVolume::new(layout.clone());
    volume.levels = (0..layout.textures.len())
        .map(|t| {
            (0..layout.levels)
                .map(|level| vec![0; layout.level_bytes(t, level)])
                .collect()
        })
        .collect();
    let (bx, by, bz) = volume.bricks.dims;
    volume.bricks.max = vec![vec![0.0; (bx * by * bz) as usize]; layout.channels];
    volume.check().expect("as finish() leaves it");
    volume
}

/// An upload refused for want of memory: rebuilt at no more than half the
/// size that failed, unless that is below the smallest budget there is,
/// which is said instead, with nothing rebuilt. Another failure is said as
/// it is. A volume that fits clears what was said of one that did not.
#[test]
fn an_upload_out_of_memory_is_retried_at_half_or_given_up() {
    let oom = || Err(VolumeUploadError::OutOfMemory("no room".into()));
    // Big enough that half of it is a budget: 1024 x 1024 x 64 bytes and its
    // mip chain.
    let big = Arc::new(zeroed((1024, 1024, 64)));
    let small = Arc::new(zeroed((16, 16, 16)));
    let big_bytes = big.layout.total_bytes();
    assert!(big_bytes / 2 >= crate::volume::MIN_VOLUME_BUDGET);

    let mut r = Recorder::default();
    let mut res = VolumeResidency::default();
    res.built_frame = Some(0);
    res.planned = Some(crate::residency::Planned {
        budget: 1 << 30,
        reduction: crate::volume::choose_strides(
            (1024, 1024, 64),
            1,
            TexelFormat::Unorm8,
            1 << 30,
            [1.0; 3],
            2048,
            u32::MAX,
        ),
        preview: None,
        beside_2d: 0,
    });
    let generation = res.generation;
    let mut notices = Notices::default();
    r.upload_results.push_back(oom());
    let key = (res.generation, 0, Level::Full);
    upload_volume(&mut r, big, key, &mut res, &mut notices, u64::MAX);
    assert_ne!(res.generation, generation, "rebuilt");
    assert_eq!(
        (res.budget_cap, res.built_frame, res.planned),
        (Some(big_bytes / 2), None, None)
    );
    assert_eq!(
        notices.get(NoticeKind::Volume),
        Some(&Notice::Volume(VolumeNote::Reduced))
    );
    assert_eq!(res.uploaded_generation, None);

    let mut res = VolumeResidency::default();
    let generation = res.generation;
    let mut notices = Notices::default();
    r.upload_results.push_back(oom());
    upload_volume(
        &mut r,
        Arc::clone(&small),
        (res.generation, 0, Level::Full),
        &mut res,
        &mut notices,
        u64::MAX,
    );
    assert_eq!(res.generation, generation, "not rebuilt");
    assert_eq!(res.budget_cap, None);
    assert!(matches!(
        notices.get(NoticeKind::Volume),
        Some(Notice::Volume(VolumeNote::NoRoom(_)))
    ));

    r.upload_results
        .push_back(Err(VolumeUploadError::Unsupported("too odd".into())));
    upload_volume(
        &mut r,
        Arc::clone(&small),
        (res.generation, 0, Level::Full),
        &mut res,
        &mut notices,
        u64::MAX,
    );
    assert_eq!(
        notices.get(NoticeKind::Volume),
        Some(&Notice::Volume(VolumeNote::Failed("too odd".into())))
    );

    upload_volume(
        &mut r,
        Arc::clone(&small),
        (res.generation, 0, Level::Full),
        &mut res,
        &mut notices,
        u64::MAX,
    );
    assert_eq!(res.uploaded_generation, Some(res.generation));
    assert_eq!(notices.get(NoticeKind::Volume), None);
}

/// A volume the GPU had no room for even at the smallest budget is marked
/// built anyway, so it is not retried on every frame, and said so.
#[test]
fn a_volume_that_never_fits_is_not_retried_every_frame() {
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    r.upload_results
        .push_back(Err(VolumeUploadError::OutOfMemory("no room".into())));
    let inputs = FrameInputs::default();
    sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    assert!(matches!(
        viewer.notices.get(NoticeKind::Volume),
        Some(Notice::Volume(VolumeNote::NoRoom(_)))
    ));
    for _ in 0..3 {
        viewer.sync(&mut r, &inputs);
        assert!(volume_uploads(&r.take()).is_empty());
    }
}

/// A `W` x `H` 16-bit LZW stack of `slices` by `frames` planes, the strips
/// of its plane `garbled` made garbage: it opens (the contrast is found in
/// plane 0) and shows in 2D, but no volume through that plane can be built.
fn garbled_lzw(slices: u32, frames: u32, garbled: usize) -> Vec<u8> {
    let mut opts =
        WriterOptions::new(W, H, SampleType::U16).compression(fast_tiff_lib::Compression::Lzw);
    if slices > 1 {
        opts = opts.metadata(StackMetaWrite::new(1, slices as usize));
    }
    let mut w = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    for f in 0..slices * frames {
        let plane: Vec<u16> = (0..W * H).map(|i| (f * 1000 + i) as u16).collect();
        w.write_frame_u16(&plane).unwrap();
    }
    let mut bytes = w.finish().unwrap().into_inner();
    let clean = fast_tiff_lib::TiffStack::from_bytes(bytes.clone()).unwrap();
    let f = &clean.frames[garbled];
    for s in 0..f.strip_offsets.len() {
        let at = f.strip_offsets[s] as usize;
        bytes[at..at + f.strip_byte_counts[s] as usize].fill(0xFF);
    }
    bytes
}

/// A volume whose build fails is said to have failed, with the reason, and
/// is not taken for built: the 3D view shows no volume it does not have, and
/// it is not asked for again on every frame either. Marking it built after
/// any outcome, as the build without threads did, told the frontend there
/// was a volume to draw, and said nothing.
#[test]
fn a_volume_that_fails_to_build_is_said_and_not_taken_for_built() {
    let mut viewer = Viewer::new();
    viewer
        .load_bytes(garbled_lzw(1, 4, 2), "garbled.tif".into())
        .unwrap();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let inputs = FrameInputs::default();
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.residency.volume.requested.is_none()
    });
    assert!(volume_uploads(&calls).is_empty(), "nothing to upload");
    assert!(
        matches!(&volume_notes(&viewer)[..], [VolumeNote::Failed(why)] if why.contains("LZW")),
        "{:?}",
        volume_notes(&viewer)
    );
    assert!(!viewer.volume_built());
    assert!(!viewer.volume_building());
    for _ in 0..3 {
        let outcome = viewer.sync(&mut r, &inputs);
        assert!(!outcome.needs_repaint, "nothing more to wait for");
        assert!(volume_uploads(&r.take()).is_empty());
        assert!(!viewer.volume_building(), "not asked for again");
    }
}

/// A failure is of the timepoint it was on show for. A timepoint of a 4D
/// stack whose planes do not decode is said to have failed, in place of the
/// note that the volume is subsampled, and is not asked for again while it
/// is on show; the next timepoint is built and lands as usual, and the note
/// that it is subsampled is said again with it, rather than lost to the
/// failure the upload cleared; and the failed timepoint, back on show, is
/// tried again, as any timepoint come back to is built again, and is said to
/// have failed again.
#[test]
fn a_timepoint_that_fails_leaves_the_others_and_their_note_as_they_were() {
    // One channel, four slices, three timepoints; timepoint 1's second
    // slice garbled.
    let mut viewer = Viewer::new();
    viewer
        .load_bytes(garbled_lzw(4, 3, 4 + 1), "garbled.tif".into())
        .unwrap();
    viewer.view_mode = ViewMode::Volume;
    // 32 x 16 x 4 at 16 bits: some 4.6 KB with the mips, against the VRAM
    // limit's 95% of 4 KB.
    let mut r = Recorder {
        memory: Some(4096),
        ..Recorder::default()
    };
    let inputs = FrameInputs::default();
    sync_until(&mut viewer, &mut r, &inputs, |v, calls| {
        v.volume_built() && uploaded_a_volume(v, calls)
    });
    let reduction = viewer.volume_reduction().expect("planned");
    assert_eq!(reduction.cause, crate::ReductionCause::Budget);
    let subsampled = [VolumeNote::Subsampled(reduction)];
    assert_eq!(volume_notes(&viewer), subsampled);
    let failed = |v: &Viewer| matches!(&volume_notes(v)[..], [VolumeNote::Failed(why)] if why.contains("LZW"));

    viewer.document_mut().unwrap().set_frame(1);
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| v.volume_failed());
    assert!(volume_uploads(&calls).is_empty());
    assert!(failed(&viewer), "{:?}", volume_notes(&viewer));
    for _ in 0..3 {
        viewer.sync(&mut r, &inputs);
        assert!(!viewer.volume_building(), "not asked for again");
        assert!(viewer.volume_failed());
    }

    viewer.document_mut().unwrap().set_frame(2);
    assert!(!viewer.volume_failed(), "of timepoint 1 alone");
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    let (dims, ..) = the_volume(&calls);
    assert_eq!(dims, reduction.dims);
    assert_eq!(volume_notes(&viewer), subsampled, "said again");

    viewer.document_mut().unwrap().set_frame(1);
    viewer.sync(&mut r, &inputs);
    assert!(
        viewer.volume_building() || viewer.volume_failed(),
        "tried again"
    );
    sync_until(&mut viewer, &mut r, &inputs, |v, _| v.volume_failed());
    assert!(failed(&viewer), "{:?}", volume_notes(&viewer));
}

/// Without threads the volume is built on the frontend's own thread, and a
/// sync builds only a share of it, so that entering 3D is a run of short
/// frames rather than one that holds the page until the volume is done: no
/// sync reads more planes than its work units pay for, every one before the
/// volume lands asks for another frame and uploads nothing, and the volume
/// lands, once, as soon as the units of all its planes and of its mip chain
/// are spent. Built in the first sync, as it was, entering 3D in a browser
/// froze the page for as long as the whole build took.
#[cfg(not(feature = "threads"))]
#[test]
fn without_threads_a_volume_is_built_a_share_a_sync() {
    // 200 planes of 32 x 16, a unit each; at full size four levels, so three
    // slabs of mip chain, a level each at this size.
    const PLANES: u64 = 200;
    const MIPS: u64 = 3;
    for units in [1u32, 7, crate::BUILD_UNITS_PER_SYNC] {
        let mut viewer = opened_as(SampleType::U16, 1, 1, PLANES as u32);
        viewer.view_mode = ViewMode::Volume;
        let mut r = Recorder::default();
        let mut inputs = FrameInputs::default();
        inputs.volume.build_units = units;
        let reads = |v: &Viewer| {
            v.residency
                .volume
                .inline
                .as_ref()
                .map_or(0, |b| b.build.stats().ifd_reads)
        };
        let mut syncs = 0u64;
        let mut read = Vec::new();
        loop {
            let before = reads(&viewer);
            let outcome = viewer.sync(&mut r, &inputs);
            syncs += 1;
            let uploads = volume_uploads(&r.take());
            if viewer.volume_built() {
                assert_eq!(uploads.len(), 1, "{units} units: landed once");
                read.push(PLANES - before);
                break;
            }
            assert!(uploads.is_empty(), "{units} units: sync {syncs}");
            assert!(outcome.needs_repaint, "{units} units: sync {syncs}");
            assert!(viewer.volume_building());
            read.push(reads(&viewer) - before);
            assert!(syncs < 10_000, "never landed");
        }
        assert!(
            read.iter().all(|&n| n <= units as u64),
            "{units} units: {read:?}"
        );
        assert_eq!(read.iter().sum::<u64>(), PLANES);
        assert_eq!(
            syncs,
            (PLANES + MIPS).div_ceil(units as u64),
            "{units} units"
        );
        assert!(!viewer.volume_building());
        assert!(viewer.residency.volume.inline.is_none(), "let go of");
        // And then it is up: nothing more to build.
        assert!(!viewer.sync(&mut r, &inputs).needs_repaint);
    }
}

/// Without threads, a step through time while a timepoint's volume is being
/// built leaves it, half built, for the new one, as the background builder
/// does: the volume that lands is the timepoint on screen's.
#[cfg(not(feature = "threads"))]
#[test]
fn without_threads_a_step_through_time_builds_the_new_timepoint() {
    // One channel, four slices, three timepoints.
    let mut viewer = opened_as(SampleType::U16, 1, 4, 3);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.build_units = 1;
    viewer.sync(&mut r, &inputs);
    let key = |v: &Viewer| v.residency.volume.inline.as_ref().map(|b| b.key.1);
    assert_eq!(key(&viewer), Some(0));
    viewer.document_mut().unwrap().set_frame(2);
    viewer.sync(&mut r, &inputs);
    assert_eq!(key(&viewer), Some(2), "the new timepoint's");
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    let (dims, _, _, origin) = the_volume(&calls);
    assert_eq!(dims, (W, H, 4));
    assert_near(&origin, &[(sample(8) / 65535.0) as f32], "timepoint 2");
}

/// Without threads, a 4D movie playing in the 3D view moves the volume
/// through time, though a timepoint takes more syncs to build than the clock
/// leaves it on show: the build under way is finished, and lands as the
/// timepoint it is of, before the one then on show is started. Replaced at
/// every step of the clock, as when the frame is moved by hand, no build
/// finished: the view stayed on the timepoint up when the movie started,
/// or on "Loading 3D..." if there was none, while the frame counter ran on.
#[cfg(not(feature = "threads"))]
#[test]
fn without_threads_playback_moves_the_volume_through_time() {
    // One channel, four slices, three timepoints. At a unit a sync a build
    // is seven syncs (four planes and three slabs of mip chain), and the
    // clock moves on every third.
    let mut viewer = opened_as(SampleType::U16, 1, 4, 3);
    viewer.view_mode = ViewMode::Volume;
    viewer.playback.play();
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.build_units = 1;
    let mut landed = Vec::new();
    for sync in 1..=120 {
        if sync % 3 == 0 {
            let mut doc = viewer.document_mut().unwrap();
            let next = (doc.frame() + 1) % 3;
            doc.set_frame(next);
        }
        let outcome = viewer.sync(&mut r, &inputs);
        let calls = r.take();
        if !volume_uploads(&calls).is_empty() {
            let (dims, _, _, origin) = the_volume(&calls);
            assert_eq!(dims, (W, H, 4));
            let t = viewer.residency.volume.built_frame.expect("marked built");
            let first = (sample(4 * t as u32) / 65535.0) as f32;
            assert_near(&origin, &[first], "the timepoint it is marked as");
            landed.push(t);
        }
        let shown = viewer.document().unwrap().frame();
        if viewer.residency.volume.built_frame != Some(shown) {
            assert!(outcome.needs_repaint, "sync {sync}: still to build");
        }
    }
    // Ten in fact: seven syncs a build, and a build paused while the clock
    // is on the timepoint already up. Replaced at every tick, none.
    assert!(landed.len() >= 8, "{landed:?}");
    assert!((0..3).all(|t| landed.contains(&t)), "{landed:?}");
}

/// Back on the timepoint that is up before the build of the one left for it
/// lands, no build is waited for: the view has its volume, and a frontend
/// waiting for builds to end (an animation) goes on. The request for the
/// timepoint left used to stay, so the viewer said it was building for ever,
/// and without threads the half-built volume was kept with it. While the
/// movie plays, the half-built volume is kept, and goes on from where it
/// stopped once the clock has moved off the timepoint that is up, or
/// playing through three timepoints would throw away every build that the
/// clock came back round on.
#[test]
fn back_on_the_timepoint_up_no_build_is_waited_for() {
    let mut viewer = opened_as(SampleType::U16, 1, 4, 3);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.build_units = 1;
    sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built() && !v.volume_building()
    });
    r.take();
    viewer.document_mut().unwrap().set_frame(1);
    viewer.sync(&mut r, &inputs);
    assert!(viewer.volume_building(), "timepoint 1 asked for");
    viewer.document_mut().unwrap().set_frame(0);
    for _ in 0..3 {
        let outcome = viewer.sync(&mut r, &inputs);
        assert!(!viewer.volume_building());
        assert!(!outcome.needs_repaint, "nothing to wait for");
        assert!(viewer.residency.volume.inline.is_none(), "let go of");
        assert!(volume_uploads(&r.take()).is_empty(), "timepoint 0 is up");
    }

    #[cfg(not(feature = "threads"))]
    {
        let reads = |v: &Viewer| {
            let inline = v.residency.volume.inline.as_ref();
            inline.map(|b| (b.key.1, b.build.stats().ifd_reads))
        };
        viewer.playback.play();
        viewer.document_mut().unwrap().set_frame(1);
        viewer.sync(&mut r, &inputs);
        viewer.sync(&mut r, &inputs);
        assert_eq!(reads(&viewer), Some((1, 2)));
        viewer.document_mut().unwrap().set_frame(0);
        for _ in 0..3 {
            viewer.sync(&mut r, &inputs);
            assert!(!viewer.volume_building());
            assert_eq!(reads(&viewer), Some((1, 2)), "kept, and not built on");
        }
        viewer.document_mut().unwrap().set_frame(2);
        viewer.sync(&mut r, &inputs);
        assert!(viewer.volume_building());
        assert_eq!(reads(&viewer), Some((1, 3)), "timepoint 1's, gone on");
    }
}

/// A change of the VRAM limit that plans the volume being built keeps the
/// build under way: without threads that is every sync it has had, some
/// seconds of them in a browser, and it was thrown away and started again
/// for the same volume. A limit that plans a smaller volume still starts
/// it again, at the smaller size.
#[test]
fn a_vram_limit_that_plans_the_same_volume_keeps_the_build_under_way() {
    // 40 planes of 32 x 16 at 16 bits, some 47 KB with the mips: within
    // half of 100 KB, not a quarter.
    let mut viewer = opened_as(SampleType::U16, 1, 1, 40);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder {
        memory: Some(100_000),
        ..Recorder::default()
    };
    let mut inputs = FrameInputs::default();
    inputs.volume.build_units = 1;
    let reads = |v: &Viewer| {
        let inline = v.residency.volume.inline.as_ref();
        inline.map(|b| b.build.stats().ifd_reads)
    };
    let threads = cfg!(feature = "threads");
    // On the thread, asked for and not yet taken; here, half read.
    for _ in 0..if threads { 1 } else { 20 } {
        viewer.sync(&mut r, &inputs);
    }
    assert!(viewer.volume_building() && !viewer.volume_built());
    let generation = viewer.residency.volume.generation;

    viewer.vram_share = VramShare::Percent50;
    viewer.sync(&mut r, &inputs);
    assert_eq!(viewer.residency.volume.generation, generation, "kept");
    assert_eq!(reads(&viewer), (!threads).then_some(21), "gone on");
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    assert_eq!(the_volume(&calls).0, (W, H, 40));

    // Up, and then not wanted at that size: the next is built afresh.
    viewer.vram_share = VramShare::Percent25;
    viewer.sync(&mut r, &inputs);
    assert_ne!(viewer.residency.volume.generation, generation);
    assert_eq!(reads(&viewer), (!threads).then_some(1), "started again");
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    let dims = the_volume(&calls).0;
    assert_eq!(Some(dims), viewer.volume_reduction().map(|r| r.dims));
    assert_ne!(dims, (W, H, 40));
}

/// While the renderer has not heard whether there was room for the volume,
/// the frontend is asked for frame after frame: nothing else would ask for
/// the one that draws it.
#[test]
fn a_volume_waiting_to_hear_keeps_the_frames_coming() {
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let inputs = FrameInputs::default();
    sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    assert!(!viewer.sync(&mut r, &inputs).needs_repaint);
    r.pending = true;
    assert!(viewer.sync(&mut r, &inputs).needs_repaint);
    r.pending = false;
    assert!(!viewer.sync(&mut r, &inputs).needs_repaint);
}

/// Reassigning the axes makes the volume another one: the renderer gives the
/// old one's memory back before anything else, and a new one is built.
#[test]
fn an_override_gives_the_volume_back_first() {
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let inputs = FrameInputs::default();
    sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    viewer.set_dimension_order(3, 1, 2);
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    assert!(matches!(calls[0], Call::ReleaseVolume));
    let (_, format) = volume_uploads(&calls)[0];
    assert_eq!(format, TexelFormat::Unorm16);
    let Some(Call::UploadVolume { dims, channels, .. }) = calls
        .iter()
        .find(|c| matches!(c, Call::UploadVolume { .. }))
    else {
        unreachable!()
    };
    assert_eq!((*dims, *channels), ((W, H, 2), 3));
}

/// With no document there is nothing to send.
#[test]
fn with_no_document_nothing_is_sent() {
    let mut r = Recorder::default();
    let outcome = Viewer::new().sync(&mut r, &FrameInputs::default());
    assert!(r.take().is_empty());
    assert!(!outcome.needs_repaint);
}

/// What the GPU memory ledger grants a volume under the VRAM limit `share`
/// on a device whose driver says `free` is free, with nothing leased.
fn vram(share: VramShare, free: Option<u64>) -> usize {
    let ledger = GpuLedger::default();
    ledger.observe_driver(free);
    set_gpu_total(&ledger, share);
    volume_grant(&ledger)
}

#[test]
fn volume_budget_respects_the_share_host_ram_and_recovery_cap() {
    use VramShare::*;
    assert_eq!(volume_budget(vram(Percent95, None), None, None), 768 * MB);
    assert_eq!(
        volume_budget(vram(Percent25, None), None, None),
        (768u64 * MB as u64 * 25 / 95) as usize
    );
    for share in VramShare::ALL {
        let vram = vram(share, Some(1000 << 20));
        assert_eq!(volume_budget(vram, None, None), share as usize * 10 * MB);
        assert_eq!(volume_budget(vram, Some(400 << 20), None), 200 * MB);
        assert_eq!(
            volume_budget(vram, Some(400 << 20), Some(100 * MB)),
            100 * MB
        );
        assert_eq!(volume_budget(self::vram(share, Some(0)), None, None), 0);
        assert_eq!(volume_budget(vram, Some(0), None), 0);
    }
    #[cfg(target_pointer_width = "64")]
    assert_eq!(
        volume_budget(vram(Percent75, Some(16 << 30)), Some(32 << 30), None),
        12 << 30
    );
}

/// The ledger's budgets against the VRAM limit's figures before it kept the
/// books, `share` of what the driver said: the 2D view's, of the headroom
/// asked once a layout, with what the process held counted as used; a
/// volume's, of that headroom with the volume there added back, as a new
/// one takes its place. Equal where those are what is held: nothing, for
/// the 2D view, whose textures the sync gives back before it asks (see
/// `a_new_layout_gives_the_old_textures_back_before_the_driver_is_asked`);
/// nothing or a volume, for a volume, which the 3D view sizes in the 2D
/// textures' place once it has given them back. Each view's fallback where
/// the driver cannot say. What else is held (the LUTs, a reduced render,
/// another user of the device) is a change: it comes off both views'
/// budgets at all of its size, where it came off the old figures at the
/// limit's share of it, as part of what the driver said was used, and where
/// the driver cannot say it used to cost nothing.
#[test]
fn the_ledgers_budgets_against_the_vram_limits_figures() {
    use crate::volume::DEFAULT_VOLUME_BUDGET;
    let heads: &[Option<u64>] = &[None, Some(0), Some(1000 << 20), Some(3 << 30), Some(12_345)];
    for share in VramShare::ALL {
        for &head in heads {
            for volume in [0, 300 << 20, 1 << 20] {
                let ledger = Arc::new(GpuLedger::new(0));
                let _volume = ledger.lease(Class::Volume, volume);
                ledger.observe_driver(head);
                set_gpu_total(&ledger, share);
                let what = format!("{share:?}, {head:?} free, a {volume}-byte volume held");
                assert_eq!(
                    volume_grant(&ledger),
                    share.budget(head.map(|h| h + volume), DEFAULT_VOLUME_BUDGET),
                    "the volume's, {what}"
                );
                if volume == 0 {
                    assert_eq!(
                        image_grant(&ledger, share),
                        share.image_budget(head),
                        "the 2D view's, {what}"
                    );
                }

                // The LUTs and a reduced render, which the driver counted
                // as used when it was asked.
                let other = (6 << 10) + (3 << 20);
                let _other = ledger.lease(Class::Capture, other);
                ledger.observe_driver(head);
                set_gpu_total(&ledger, share);
                let other = other as usize;
                // Where the driver said, it costs all of itself, not the
                // limit's share of it: more by the rest of it, give or take
                // a byte of rounding, or all that was left.
                let more = other - other * share as usize / 100;
                let changed = |new: usize, old: usize, what: &str| {
                    assert!(new <= old, "{what}: {old} -> {new}");
                    if new > 0 {
                        assert!(
                            (more - 1..=more).contains(&(old - new)),
                            "{what}: {old} -> {new}"
                        );
                    } else {
                        assert!(old <= more, "{what}: {old} -> {new}");
                    }
                };
                let what = format!("{what}, and {other} besides");
                let volume_was = share.budget(head.map(|h| h + volume), DEFAULT_VOLUME_BUDGET);
                match head {
                    // All of it, where it cost nothing.
                    None => assert_eq!(
                        volume_grant(&ledger),
                        volume_was - other,
                        "the volume's, {what}"
                    ),
                    Some(_) => changed(volume_grant(&ledger), volume_was, &what),
                }
                if volume == 0 {
                    let image_was = share.image_budget(head);
                    match head {
                        // Only past what the fallback total leaves beside
                        // the 2D view's own fallback, which is lower.
                        None => assert_eq!(
                            image_grant(&ledger, share),
                            image_was.min(volume_was - other),
                            "the 2D view's, {what}"
                        ),
                        Some(_) => changed(image_grant(&ledger, share), image_was, &what),
                    }
                }
            }
        }
    }
}

/// Where the driver cannot say how much memory there is, a volume's budget
/// is the VRAM limit's share of 768 MiB less what else the ledger holds: a
/// registration's 512 MiB batch on the same device leaves it 256 MiB, where
/// it was 768 MiB whatever else was resident before one ledger kept the
/// books. Given back, the next plan has it all again.
#[test]
fn without_the_drivers_word_what_else_is_leased_shrinks_the_volume() {
    let ram = crate::volume::ram_limit(crate::available_memory());
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    assert_eq!(r.memory, None);
    let batch = r.ledger.lease(Class::Compute, 512 << 20);
    let inputs = FrameInputs::default();
    sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    assert_eq!(viewer.volume_texture_budget(), Some((256 * MB).min(ram)));
    drop(batch);
    viewer.vram_share = VramShare::Percent50;
    viewer.sync(&mut r, &inputs);
    let half = (768u64 * MB as u64 * 50 / 95) as usize;
    assert_eq!(viewer.volume_texture_budget(), Some(half.min(ram)));
}

/// The 2D textures leased as the sync sizes them, and the volume's: what
/// anything else on the device may have shrinks by them, and what else is
/// leased (a registration's batch on the shared device) comes off both
/// views' budgets the next time they are worked out, a change of the VRAM
/// limit included. No view's own textures count against its own budget,
/// nor the volume kept in the 2D view against the 2D view's, which goes
/// with the layout it was built for. A volume that fits beside the 2D
/// textures is planned beside them, and they count against it: the 3D view
/// keeps them, for the way back to the 2D view.
#[test]
fn budgets_shrink_as_the_ledger_fills() {
    const MEMORY: u64 = 1 << 20;
    let mut viewer = opened();
    let mut r = Recorder {
        memory: Some(MEMORY),
        ..Default::default()
    };
    let inputs = FrameInputs::default();
    viewer.sync(&mut r, &inputs);
    let ledger = Arc::clone(&r.ledger);
    let total = MEMORY * 95 / 100;
    assert_eq!(ledger.total(), total);
    assert_eq!(viewer.image_texture_budget(), Some(total as usize));
    let frame = ledger.used(Class::Frame2d);
    assert_eq!(frame, W as u64 * H as u64 * 4, "two 16-bit channels");
    assert_eq!(ledger.grantable(Class::Compute), total - frame);

    // A registration on the same device takes 100 KiB of it.
    let batch = ledger
        .try_lease(Class::Compute, 100 << 10)
        .expect("there is room");
    assert_eq!(ledger.grantable(Class::Compute), total - frame);
    viewer.vram_share = VramShare::Percent75;
    viewer.sync(&mut r, &inputs);
    let total = MEMORY * 75 / 100;
    assert_eq!(ledger.total(), total);
    assert_eq!(
        viewer.image_texture_budget(),
        Some((total - (100 << 10)) as usize),
        "the 2D view's, less the batch, not less its own textures"
    );

    // The 3D view: a volume this small fits beside the 2D textures, which
    // stay.
    viewer.view_mode = ViewMode::Volume;
    sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    assert_eq!(ledger.used(Class::Frame2d), frame);
    let volume = ledger.used(Class::Volume);
    assert!(volume > 0);
    assert_eq!(r.driver_asks.get(), 2);
    assert_eq!(
        viewer.volume_texture_budget(),
        Some((total - (100 << 10) - frame) as usize),
        "the volume's, less the batch and the 2D textures beside it"
    );
    // Its own textures do not count against it at another limit.
    viewer.vram_share = VramShare::Percent50;
    viewer.sync(&mut r, &inputs);
    let total = MEMORY / 2;
    assert_eq!(
        viewer.volume_texture_budget(),
        Some((total - (100 << 10) - frame) as usize)
    );
    assert_eq!(ledger.used(Class::Frame2d), frame);
    drop(batch);
    assert_eq!(ledger.grantable(Class::Compute), total - volume - frame);
    assert_eq!(r.driver_asks.get(), 2, "a change of the limit asks nothing");
}

/// A new layout (here another file) gives the old one's 2D textures back
/// before the driver is asked, and they are freed by then: so what it says
/// is free counts them, the new file's budget is what it would have been
/// had it been opened first, and its textures are never on the GPU beside
/// the old ones. Before one ledger kept the books, the driver was asked with
/// them still there, and the new file had the limit's share of what they
/// left: here 95% of 952 bytes, 904, too few for its 1024-byte frame.
#[test]
fn a_new_layout_gives_the_old_textures_back_before_the_driver_is_asked() {
    const MEMORY: u64 = 3000;
    let mut viewer = opened();
    let mut r = Recorder {
        memory: Some(MEMORY),
        ..Default::default()
    };
    let inputs = FrameInputs::default();
    viewer.sync(&mut r, &inputs);
    let first = r.ledger.used(Class::Frame2d);
    assert_eq!(first, 2048);
    let budget = VramShare::Percent95.image_budget(Some(MEMORY));
    assert_eq!(viewer.image_texture_budget(), Some(budget));

    viewer
        .load_bytes(stack_of(SampleType::U8, 2, 1, 3), "next.tif".into())
        .unwrap();
    viewer.sync(&mut r, &inputs);
    assert_eq!(r.driver_asks.get(), 2);
    assert_eq!(r.frame_at_ask.get(), Some(0), "given back before the ask");
    assert_eq!(viewer.image_texture_budget(), Some(budget));
    let next = r.ledger.used(Class::Frame2d);
    assert_eq!(next, 1024);
    assert_eq!(viewer.resident_window(), Some(Roi::full(W, H)));
    assert!(!viewer.over_texture_limit());
    assert_eq!(
        r.peak.get(),
        first,
        "never both on the GPU: {first} + {next}"
    );
    let then = VramShare::Percent95.image_budget(Some(MEMORY - first));
    assert!(then == 904 && (then as u64) < next);
}

/// A change of the VRAM limit after a visit to the 3D view works the 2D
/// budget out of what the driver said when the volume was planned, after
/// the 2D textures were given back on entering 3D and freed (beside them the
/// volume would have had 870 bytes, a fraction of its 6.8 KB): so it counts
/// them free, and the limit put back where it was gives the 2D view what it
/// had. (Had the driver been asked before wgpu freed them, it would have
/// counted them used while the ledger did not, and the 2D view would have
/// had 95% of 3072 bytes less its own 2048, 972, and a frame cut in two.)
#[test]
fn a_change_of_the_limit_after_a_visit_to_3d_keeps_the_2d_budget() {
    const MEMORY: u64 = 3072;
    let mut viewer = opened();
    let mut r = Recorder {
        memory: Some(MEMORY),
        ..Default::default()
    };
    let inputs = FrameInputs::default();
    viewer.sync(&mut r, &inputs);
    let at_open = VramShare::Percent95.image_budget(Some(MEMORY));
    assert_eq!(viewer.image_texture_budget(), Some(at_open));
    assert_eq!(viewer.resident_window(), Some(Roi::full(W, H)));

    viewer.view_mode = ViewMode::Volume;
    sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    assert_eq!(r.frame_at_ask.get(), Some(0), "given back before the ask");
    assert_eq!(r.ledger.capacity(), Some(MEMORY), "and freed");

    viewer.view_mode = ViewMode::Movie;
    viewer.sync(&mut r, &inputs);
    for share in [VramShare::Percent75, VramShare::Percent95] {
        viewer.vram_share = share;
        viewer.sync(&mut r, &inputs);
        assert_eq!(
            viewer.image_texture_budget(),
            Some(share.image_budget(Some(MEMORY))),
            "{share:?}"
        );
        assert_eq!(viewer.resident_window(), Some(Roi::full(W, H)), "{share:?}");
        assert!(!viewer.over_texture_limit(), "{share:?}");
    }
    assert_eq!(viewer.image_texture_budget(), Some(at_open));
    assert_eq!(
        r.driver_asks.get(),
        3,
        "once for the 2D textures, and for the volume beside them, then in their place"
    );
}

/// The memory the tests that enter the 3D view from the 2D view give the
/// recorder: room at the default limit, 95%, for [`opened`]'s volume whole
/// in the place of its 2D textures, and not beside them.
const NO_ROOM_BESIDE: u64 = 8000;

/// [`opened`]'s volume, whole, as the recorder stores it.
fn whole_volume() -> u64 {
    VolumeLayout::new((W, H, 3), 2, TexelFormat::Unorm16).total_bytes() as u64
}

/// [`opened`]'s 2D textures: two 16-bit channels.
const FRAME: u64 = W as u64 * H as u64 * 4;

/// A viewer showing [`opened`]'s first frame in the 2D view on a recorder
/// with `memory` of it, and the recorder, its calls taken.
fn shown_in_2d(memory: u64) -> (Viewer, Recorder) {
    let mut viewer = opened();
    let mut r = Recorder {
        memory: Some(memory),
        ..Default::default()
    };
    viewer.sync(&mut r, &FrameInputs::default());
    assert_eq!(r.ledger.used(Class::Frame2d), FRAME);
    assert_eq!(viewer.resident_window(), Some(Roi::full(W, H)));
    r.take();
    (viewer, r)
}

/// Sync until the volume is built and no build is under way, and every call
/// made on the way.
fn sync_until_built(viewer: &mut Viewer, r: &mut Recorder, inputs: &FrameInputs) -> Vec<Call> {
    sync_until(viewer, r, inputs, |v, _| {
        v.volume_built() && !v.volume_building()
    })
}

/// Entering the 3D view with a volume the 2D textures would reduce, beside
/// which the VRAM limit leaves too little, gives them back before the
/// generation is planned: the first plan, which every build of it is built
/// to, already counts their bytes free, the driver asked again once they
/// are given back, so the volume is built and uploaded once, whole. Never
/// both on the GPU together.
#[test]
fn a_volume_the_2d_textures_would_reduce_has_them_given_back_before_it_is_planned() {
    let (mut viewer, mut r) = shown_in_2d(NO_ROOM_BESIDE);
    let total = NO_ROOM_BESIDE * 95 / 100;
    let whole = whole_volume();
    assert!(
        total - FRAME < whole && whole <= total,
        "{whole} of {total}"
    );
    let inputs = FrameInputs::default();
    viewer.view_mode = ViewMode::Volume;
    viewer.sync(&mut r, &inputs);
    let generation = viewer.residency.volume.generation;
    let mut calls = r.take();
    assert!(
        matches!(calls.first(), Some(Call::ReleaseImage)),
        "{:?}",
        kinds(&calls)
    );
    assert_eq!(r.ledger.used(Class::Frame2d), 0);
    assert_eq!(r.frame_at_ask.get(), Some(0), "asked again once given back");
    assert_eq!(
        r.driver_asks.get(),
        3,
        "once for the 2D textures, and for the volume beside them, then in their place"
    );
    assert_eq!(viewer.volume_texture_budget(), Some(total as usize));
    assert_eq!(viewer.resident_window(), None);
    calls.extend(sync_until_built(&mut viewer, &mut r, &inputs));
    assert_eq!(
        viewer.residency.volume.generation, generation,
        "planned once"
    );
    assert_eq!(
        volume_uploads(&calls),
        [(whole as usize, TexelFormat::Unorm16)]
    );
    assert_eq!(viewer.volume_reduction().map(|v| v.dims), Some((W, H, 3)));
    assert_eq!(r.peak.get(), FRAME.max(whole), "never both on the GPU");
    assert_eq!(r.driver_asks.get(), 3);
}

/// Entering the 3D view with a volume that fits beside the 2D textures
/// leaves them as they are, planned beside them, so the 2D view comes back
/// at once: the frame still in them, nothing sized or uploaded again, and
/// the driver asked once for the volume. On the ledger, both are held.
#[test]
fn a_volume_that_fits_beside_the_2d_textures_leaves_them() {
    let memory = 1 << 20;
    let (mut viewer, mut r) = shown_in_2d(memory);
    let inputs = FrameInputs::default();
    viewer.view_mode = ViewMode::Volume;
    let calls = sync_until_built(&mut viewer, &mut r, &inputs);
    assert!(
        !calls.iter().any(|c| matches!(c, Call::ReleaseImage)),
        "{:?}",
        kinds(&calls)
    );
    assert_eq!(r.ledger.used(Class::Frame2d), FRAME);
    assert_eq!(r.ledger.used(Class::Volume), whole_volume());
    assert_eq!(r.frame_at_ask.get(), Some(FRAME), "asked with them there");
    assert_eq!(r.driver_asks.get(), 2);
    let total = memory * 95 / 100;
    assert_eq!(
        viewer.volume_texture_budget(),
        Some((total - FRAME) as usize)
    );
    assert_eq!(viewer.volume_reduction().map(|v| v.dims), Some((W, H, 3)));

    viewer.view_mode = ViewMode::Movie;
    viewer.sync(&mut r, &inputs);
    assert_eq!(kinds(&r.take()), ["size", "params"], "nothing to upload");
    assert_eq!(viewer.resident_window(), Some(Roi::full(W, H)));
    assert_eq!(r.driver_asks.get(), 2);
}

/// Back in the 2D view after the 3D view gave its textures back: they are
/// sized once, and each channel's plane of the frame on show uploaded once,
/// with nothing asked of the driver; the sync after uploads nothing.
#[test]
fn back_in_2d_after_a_give_back_the_frame_is_sized_and_uploaded_once() {
    let (mut viewer, mut r) = shown_in_2d(NO_ROOM_BESIDE);
    let inputs = FrameInputs::default();
    viewer.view_mode = ViewMode::Volume;
    sync_until_built(&mut viewer, &mut r, &inputs);
    assert_eq!(r.ledger.used(Class::Frame2d), 0, "given back");
    let asks = r.driver_asks.get();

    viewer.view_mode = ViewMode::Movie;
    viewer.sync(&mut r, &inputs);
    let calls = r.take();
    assert_eq!(kinds(&calls), ["size", "upload", "upload", "params"]);
    let Call::EnsureSize {
        width,
        height,
        kinds: sized,
    } = &calls[0]
    else {
        unreachable!()
    };
    assert_eq!(
        (*width, *height, sized.as_slice()),
        (W, H, [ChannelKind::Int16, ChannelKind::Int16].as_slice())
    );
    assert_eq!(uploads(&calls), [(0, sample(0)), (1, sample(1))]);
    assert_eq!(r.ledger.used(Class::Frame2d), FRAME);
    assert_eq!(viewer.resident_window(), Some(Roi::full(W, H)));
    viewer.sync(&mut r, &inputs);
    assert_eq!(kinds(&r.take()), ["size", "params"]);
    assert_eq!(r.driver_asks.get(), asks, "nothing asked of the driver");
}

/// A volume the VRAM limit does not reduce is no larger without the 2D
/// textures: here one the cap an out-of-memory retry left holds smaller
/// than the limit beside them would. They stay, and the volume is planned
/// beside them.
#[test]
fn a_volume_reduced_for_another_reason_leaves_the_2d_textures() {
    let (mut viewer, mut r) = shown_in_2d(NO_ROOM_BESIDE);
    viewer.residency.volume.budget_cap = Some(1000);
    let inputs = FrameInputs::default();
    viewer.view_mode = ViewMode::Volume;
    let calls = sync_until_built(&mut viewer, &mut r, &inputs);
    assert!(
        !calls.iter().any(|c| matches!(c, Call::ReleaseImage)),
        "{:?}",
        kinds(&calls)
    );
    assert_eq!(r.ledger.used(Class::Frame2d), FRAME);
    assert_eq!(viewer.volume_texture_budget(), Some(1000));
    assert_eq!(
        viewer.volume_reduction().map(|v| v.cause),
        Some(ReductionCause::OutOfMemory)
    );
    assert_eq!(r.driver_asks.get(), 2);
}

/// 2D textures the device is still to say there was room for (WebGPU's, for
/// a frame or two after they are made) count as textures shown in do,
/// though nothing was shown in them and nothing else says they are there:
/// a volume that fits beside them is planned beside them, and one they
/// would reduce has them given back before it is planned.
#[test]
fn textures_still_waiting_on_the_device_count_as_the_2d_textures() {
    for memory in [1 << 20, NO_ROOM_BESIDE] {
        let mut viewer = opened();
        let mut r = Recorder {
            memory: Some(memory),
            ..Default::default()
        };
        r.image_results.push_back(Poll::Pending);
        let inputs = FrameInputs::default();
        assert!(viewer.sync(&mut r, &inputs).needs_repaint);
        assert!(viewer.resident_window().is_none());
        assert_eq!(r.ledger.used(Class::Frame2d), FRAME, "held meanwhile");
        r.take();

        viewer.view_mode = ViewMode::Volume;
        let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
        let total = memory * 95 / 100;
        let volume = r.ledger.used(Class::Volume);
        assert!(volume > 0);
        if memory == NO_ROOM_BESIDE {
            // After the LUTs, which the textures' first sync, waiting on
            // the device, did not get to.
            let at = |kind| kinds(&calls).iter().position(|&c| c == kind);
            let given_back = at("release image");
            assert!(
                given_back.is_some() && given_back < at("upload volume"),
                "{:?}",
                kinds(&calls)
            );
            assert_eq!(r.frame_at_ask.get(), Some(0), "given back before the ask");
            assert_eq!(r.ledger.used(Class::Frame2d), 0);
            assert_eq!(viewer.volume_texture_budget(), Some(total as usize));
            assert_eq!(r.peak.get(), FRAME.max(volume), "never both on the GPU");
        } else {
            assert!(!calls.iter().any(|c| matches!(c, Call::ReleaseImage)));
            assert_eq!(r.ledger.used(Class::Frame2d), FRAME);
            assert_eq!(
                viewer.volume_texture_budget(),
                Some((total - FRAME) as usize)
            );
        }
    }
}

/// Back in the 3D view with the volume kept from the last visit, planned in
/// the 2D textures' place, the 2D textures are given back again, without a
/// wait on the GPU: nothing is asked of the driver and nothing made in
/// their place, and a wait would hold the UI thread up for whatever else is
/// in flight on the device, a registration's batch included. wgpu frees
/// them at a later frame's submit. Planned beside them, they stay, and the
/// renderer is sent nothing but the ray-march's settings.
#[test]
fn returning_to_3d_with_its_volume_kept_waits_on_nothing() {
    for memory in [NO_ROOM_BESIDE, 1 << 20] {
        let (mut viewer, mut r) = shown_in_2d(memory);
        let inputs = FrameInputs::default();
        viewer.view_mode = ViewMode::Volume;
        sync_until_built(&mut viewer, &mut r, &inputs);
        viewer.view_mode = ViewMode::Movie;
        viewer.sync(&mut r, &inputs);
        assert_eq!(
            r.ledger.used(Class::Frame2d),
            FRAME,
            "the frame shown again"
        );
        r.take();
        let (asks, waits) = (r.driver_asks.get(), r.waits.get());

        viewer.view_mode = ViewMode::Volume;
        viewer.sync(&mut r, &inputs);
        let calls = r.take();
        assert!(volume_uploads(&calls).is_empty(), "the volume kept");
        if memory == NO_ROOM_BESIDE {
            assert!(
                matches!(calls.first(), Some(Call::ReleaseImage)),
                "{:?}",
                kinds(&calls)
            );
            assert_eq!(r.ledger.used(Class::Frame2d), 0);
        } else {
            assert_eq!(
                kinds(&calls),
                ["volume interp", "volume target", "volume params"]
            );
            assert_eq!(r.ledger.used(Class::Frame2d), FRAME);
        }
        assert_eq!(
            (r.driver_asks.get(), r.waits.get()),
            (asks, waits),
            "nothing asked of the driver, nor waited on"
        );
    }
}

/// A lower VRAM limit in the 3D view that leaves a volume planned beside
/// the 2D textures smaller there than in their place gives them back, and
/// plans it in their place, of what the driver said last: a change of the
/// limit asks nothing. They go with the volume that no longer fits, before
/// the new one is uploaded.
#[test]
fn a_lower_limit_in_3d_gives_the_2d_textures_back_once_they_cost_detail() {
    const MEMORY: u64 = 20_000;
    let (mut viewer, mut r) = shown_in_2d(MEMORY);
    let inputs = FrameInputs::default();
    viewer.view_mode = ViewMode::Volume;
    sync_until_built(&mut viewer, &mut r, &inputs);
    assert_eq!(
        r.ledger.used(Class::Frame2d),
        FRAME,
        "fits beside them at 95%"
    );
    let asks = r.driver_asks.get();
    r.take();

    viewer.vram_share = VramShare::Percent25;
    viewer.sync(&mut r, &inputs);
    let calls = r.take();
    assert_eq!(
        kinds(&calls)[..2],
        ["release volume", "release image"],
        "{:?}",
        kinds(&calls)
    );
    assert_eq!(r.ledger.used(Class::Frame2d), 0);
    let total = (MEMORY / 4) as usize;
    assert_eq!(viewer.volume_texture_budget(), Some(total));
    let doc = viewer.document().unwrap();
    let caps = r.volume_caps();
    let beside = plan_reduction(
        doc,
        caps,
        total - FRAME as usize,
        &viewer.volume,
        &inputs.volume,
    );
    let in_place = viewer.volume_reduction().unwrap();
    assert_eq!(in_place.cause, ReductionCause::Budget);
    let voxels = |(w, h, d): (u32, u32, u32)| w * h * d;
    assert!(
        voxels(in_place.dims) > voxels(beside.dims),
        "{in_place:?}, {beside:?}"
    );
    assert_eq!(
        r.driver_asks.get(),
        asks,
        "a change of the limit asks nothing"
    );
    sync_until_built(&mut viewer, &mut r, &inputs);
    assert_eq!(viewer.volume_reduction(), Some(in_place));
}

/// The 2D textures cost the volume planned detail where the VRAM limit
/// would leave it fewer voxels beside them than it was planned with, and
/// only there: not with none held, not for a volume planned no larger than
/// it would be beside them, and not where the cap an out-of-memory retry
/// left, rather than they, would leave it less. So textures that grew since
/// the plan are given back only where the volume no longer keeps its detail
/// beside them, whatever they held when it was planned.
#[test]
fn the_2d_textures_cost_the_volume_detail_only_where_the_limit_leaves_it_less_beside_them() {
    const TOTAL: usize = 7600;
    let viewer = opened();
    let doc = viewer.document().unwrap();
    let caps = Recorder::default().volume_caps();
    let inputs = FrameInputs::default();
    let (view, wanted) = (&viewer.volume, &inputs.volume);
    let ledger = Arc::new(GpuLedger::new(TOTAL as u64));
    let whole = plan_generation(doc, caps, TOTAL, None, view, wanted);
    assert_eq!(whole.reduction.dims, (W, H, 3));
    let costs =
        |planned: &Planned, cap| costs_detail(doc, caps, &ledger, cap, view, wanted, planned);
    assert!(!costs(&whole, None), "none held");
    let frame = ledger.lease(Class::Frame2d, FRAME);
    assert!(whole_volume() > TOTAL as u64 - FRAME);
    assert!(costs(&whole, None), "whole only in their place");
    let smaller = plan_generation(doc, caps, 3000, None, view, wanted);
    assert!(smaller.reduction.dims < whole.reduction.dims);
    assert!(!costs(&smaller, None), "planned no larger than beside them");
    assert!(!costs(&whole, Some(1000)), "the cap leaves it less");
    drop(frame);
    let _frame = ledger.lease(Class::Frame2d, 500);
    assert!(!costs(&whole, None), "whole beside them");
}

/// A volume planned with no 2D textures held (here the document opened in
/// the 3D view) keeps those the 2D view makes later where it keeps its
/// detail beside them: from the first visit back, the way between the views
/// is instant, nothing given back, sized or uploaded again, and nothing
/// asked of the driver. Where it would not keep its detail beside them,
/// they are given back each time the 3D view comes back.
#[test]
fn a_volume_planned_with_no_2d_textures_keeps_those_made_later_where_it_fits_beside_them() {
    for (memory, kept) in [(1 << 20, true), (NO_ROOM_BESIDE, false)] {
        let mut viewer = opened();
        let mut r = Recorder {
            memory: Some(memory),
            ..Default::default()
        };
        let inputs = FrameInputs::default();
        viewer.view_mode = ViewMode::Volume;
        sync_until_built(&mut viewer, &mut r, &inputs);
        assert_eq!(r.ledger.used(Class::Frame2d), 0);
        let beside = |v: &Viewer| v.residency.volume.planned.map(|p| p.beside_2d);
        assert_eq!(beside(&viewer), Some(0), "planned with none held");
        r.take();
        let asks = r.driver_asks.get();
        let (mut given_back, mut planes) = (0, 0);
        for _ in 0..3 {
            viewer.view_mode = ViewMode::Movie;
            viewer.sync(&mut r, &inputs);
            planes += uploads(&r.take()).len();
            viewer.view_mode = ViewMode::Volume;
            viewer.sync(&mut r, &inputs);
            let calls = r.take();
            assert!(volume_uploads(&calls).is_empty(), "the volume kept");
            given_back += calls
                .iter()
                .filter(|c| matches!(c, Call::ReleaseImage))
                .count();
        }
        let what = format!("{memory} bytes");
        if kept {
            assert_eq!((given_back, planes), (0, 2), "{what}: shown once");
            assert_eq!(r.ledger.used(Class::Frame2d), FRAME, "{what}");
            assert_eq!(beside(&viewer), Some(FRAME), "{what}");
        } else {
            assert_eq!((given_back, planes), (3, 6), "{what}: each time");
            assert_eq!(r.ledger.used(Class::Frame2d), 0, "{what}");
        }
        assert_eq!(r.driver_asks.get(), asks, "{what}: nothing asked");
    }
}

/// A channel layout changed in the 3D view gives the 2D textures back, as
/// any new layout does, and plans its volume with none held. Where it fits
/// beside those the 2D view then makes for the new layout, they stay, and
/// the way between the views is instant again.
#[test]
fn a_layout_changed_in_3d_keeps_the_way_between_the_views_instant() {
    let (mut viewer, mut r) = shown_in_2d(1 << 20);
    let inputs = FrameInputs::default();
    viewer.view_mode = ViewMode::Volume;
    sync_until_built(&mut viewer, &mut r, &inputs);
    assert_eq!(r.ledger.used(Class::Frame2d), FRAME, "kept");
    viewer.set_dimension_order(2, 3, 1);
    sync_until_built(&mut viewer, &mut r, &inputs);
    assert_eq!(
        r.ledger.used(Class::Frame2d),
        0,
        "the old layout's given back"
    );
    r.take();
    let mut given_back = 0;
    for toggle in 0..3 {
        viewer.view_mode = ViewMode::Movie;
        viewer.sync(&mut r, &inputs);
        let shown = uploads(&r.take()).len();
        assert_eq!(shown, if toggle == 0 { 2 } else { 0 }, "toggle {toggle}");
        viewer.view_mode = ViewMode::Volume;
        viewer.sync(&mut r, &inputs);
        given_back += r
            .take()
            .iter()
            .filter(|c| matches!(c, Call::ReleaseImage))
            .count();
    }
    assert_eq!(given_back, 0);
    assert_eq!(r.ledger.used(Class::Frame2d), FRAME);
}

/// A volume the VRAM limit reduces beside the 2D textures, but that would
/// be no larger in their place (the reductions come in steps), leaves them:
/// giving them back would cost the way back to the 2D view and buy nothing.
/// The driver is asked once for the volume, not again after a give-back.
#[test]
fn a_volume_no_larger_in_the_2d_textures_place_leaves_them_though_the_limit_reduces_it() {
    const MEMORY: u64 = 6400;
    let (mut viewer, mut r) = shown_in_2d(MEMORY);
    let total = (MEMORY * 95 / 100) as usize;
    let inputs = FrameInputs::default();
    let doc = viewer.document().unwrap();
    let caps = r.volume_caps();
    let at = |budget| plan_reduction(doc, caps, budget, &viewer.volume, &inputs.volume);
    let (beside, in_place) = (at(total - FRAME as usize), at(total));
    assert_eq!(beside.cause, ReductionCause::Budget);
    assert_eq!((beside.dims, in_place.dims), ((16, 16, 3), (16, 16, 3)));

    viewer.view_mode = ViewMode::Volume;
    let calls = sync_until_built(&mut viewer, &mut r, &inputs);
    assert!(
        !calls.iter().any(|c| matches!(c, Call::ReleaseImage)),
        "{:?}",
        kinds(&calls)
    );
    assert_eq!(r.ledger.used(Class::Frame2d), FRAME);
    assert_eq!(viewer.volume_reduction(), Some(beside));
    assert_eq!(
        r.driver_asks.get(),
        2,
        "once for the 2D textures, once for it"
    );

    viewer.view_mode = ViewMode::Movie;
    viewer.sync(&mut r, &inputs);
    assert_eq!(kinds(&r.take()), ["size", "params"], "nothing to upload");
}

/// A volume the GPU refuses beside the 2D textures the 3D view kept has them
/// given back, and is planned again in their place, the driver asked once
/// they are gone, with no cap: not halved for the rest of the document for
/// what they held. Here one a browser's GPU refuses after its upload
/// returned, as WebGPU does, big enough that half of it would be a budget,
/// and the opened stack's small one, refused as it is uploaded, half of
/// which would be none. Refused again with no textures held, the small one
/// has no room, and is not tried again.
#[test]
fn a_volume_refused_beside_the_2d_textures_has_them_given_back_not_halved() {
    let given_back_between = |calls: &[Call]| {
        let at = |i: usize, c: &Call| matches!(c, Call::UploadVolume { .. }).then_some(i);
        let ups: Vec<usize> = calls
            .iter()
            .enumerate()
            .filter_map(|(i, c)| at(i, c))
            .collect();
        let released = calls.iter().position(|c| matches!(c, Call::ReleaseImage));
        ups.len() == 2 && released.is_some_and(|at| ups[0] < at && at < ups[1])
    };
    let whole = (whole_volume() as usize, TexelFormat::Unorm16);

    // Refused late, as a browser's GPU does.
    let (mut viewer, mut r) = shown_in_2d(1 << 20);
    let inputs = FrameInputs::default();
    viewer.view_mode = ViewMode::Volume;
    let mut calls = sync_until_built(&mut viewer, &mut r, &inputs);
    assert_eq!(r.ledger.used(Class::Frame2d), FRAME, "planned beside them");
    let claimed = 4 * crate::volume::MIN_VOLUME_BUDGET;
    r.late = Some((no_room(), claimed));
    let generation = viewer.residency.volume.generation;
    viewer.sync(&mut r, &inputs);
    assert_ne!(viewer.residency.volume.generation, generation, "rebuilt");
    calls.extend(sync_until_built(&mut viewer, &mut r, &inputs));
    assert!(given_back_between(&calls), "{:?}", kinds(&calls));
    assert_eq!(volume_uploads(&calls), [whole, whole]);
    assert_eq!(viewer.residency.volume.budget_cap, None, "not halved");
    assert_eq!(r.ledger.used(Class::Frame2d), 0);
    assert_eq!(
        r.frame_at_ask.get(),
        Some(0),
        "asked once they were given back"
    );
    assert_eq!(viewer.volume_reduction().map(|v| v.dims), Some((W, H, 3)));

    // Refused as it is uploaded: once, then again with none held.
    for refusals in [1, 2] {
        let (mut viewer, mut r) = shown_in_2d(1 << 20);
        for _ in 0..refusals {
            r.upload_results.push_back(Err(no_room()));
        }
        viewer.view_mode = ViewMode::Volume;
        let calls = sync_until_built(&mut viewer, &mut r, &inputs);
        assert!(given_back_between(&calls), "{:?}", kinds(&calls));
        assert_eq!(volume_uploads(&calls), [whole, whole], "{refusals}");
        assert_eq!(viewer.residency.volume.budget_cap, None, "{refusals}");
        let no_room = matches!(volume_notes(&viewer).as_slice(), [VolumeNote::NoRoom(_)]);
        assert_eq!(no_room, refusals == 2, "{:?}", volume_notes(&viewer));
        let held = r.ledger.used(Class::Volume);
        assert_eq!(held > 0, refusals == 1, "{refusals}: {held} bytes");
    }
}

/// Back in the 2D view after the 3D view gave its textures back, a driver
/// that refuses the frame beside the volume kept for the way back (Vulkan's
/// on a 2 GB card did) gets the volume back, and is asked for the same
/// textures again: the 2D view keeps its budget and the whole frame, rather
/// than half of them for the rest of the layout. The 3D view builds the
/// volume again, to the same plan, when it comes back, and the 2D view after
/// that has its frame sized and uploaded once.
#[test]
fn a_frame_refused_beside_the_volume_kept_gets_the_volume_back_not_half_its_budget() {
    let (mut viewer, mut r) = shown_in_2d(NO_ROOM_BESIDE);
    let inputs = FrameInputs::default();
    viewer.view_mode = ViewMode::Volume;
    sync_until_built(&mut viewer, &mut r, &inputs);
    assert_eq!(r.ledger.used(Class::Frame2d), 0, "given back");
    let budget = viewer.image_texture_budget();
    let volume = &viewer.residency.volume;
    let (generation, planned) = (volume.generation, volume.planned);
    r.take();

    r.image_results
        .push_back(Poll::Ready(Err("out of memory".into())));
    viewer.view_mode = ViewMode::Movie;
    viewer.sync(&mut r, &inputs);
    let calls = r.take();
    assert_eq!(
        kinds(&calls),
        ["release volume", "size", "upload", "upload", "params"]
    );
    assert!(matches!(
        calls[1],
        Call::EnsureSize {
            width: W,
            height: H,
            ..
        }
    ));
    assert_eq!(viewer.image_texture_budget(), budget, "not halved");
    assert_eq!(viewer.resident_window(), Some(Roi::full(W, H)));
    assert_eq!(r.ledger.used(Class::Volume), 0);
    assert!(!viewer.volume_built());

    viewer.view_mode = ViewMode::Volume;
    let calls = sync_until_built(&mut viewer, &mut r, &inputs);
    assert!(matches!(calls.first(), Some(Call::ReleaseImage)));
    let whole = (whole_volume() as usize, TexelFormat::Unorm16);
    assert_eq!(volume_uploads(&calls), [whole], "up again");
    assert_eq!(kept(&viewer).stats().hits, 1, "kept, not built again");
    let volume = &viewer.residency.volume;
    assert_eq!((volume.generation, volume.planned), (generation, planned));

    viewer.view_mode = ViewMode::Movie;
    viewer.sync(&mut r, &inputs);
    assert_eq!(kinds(&r.take()), ["size", "upload", "upload", "params"]);
    assert_eq!(viewer.image_texture_budget(), budget);
}

/// A two-channel 16-bit stack of [`opened`]'s shape, LZW-compressed: its
/// frames are decoded into the 2D view's buffers, not read where they lie.
fn opened_lzw() -> Viewer {
    let opts = WriterOptions::new(W, H, SampleType::U16)
        .metadata(StackMetaWrite::new(2, 1))
        .compression(fast_tiff_lib::Compression::Lzw);
    let mut w = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    for p in 0..6u32 {
        let plane: Vec<u16> = (0..W * H).map(|i| (i * 7 + p * 100) as u16).collect();
        w.write_frame_u16(&plane).unwrap();
    }
    let mut viewer = Viewer::new();
    viewer
        .load_bytes(w.finish().unwrap().into_inner(), "lzw.tif".into())
        .unwrap();
    viewer
}

/// A volume the RAM it is built in reduces leaves the 2D textures, and the
/// frame in them, where it keeps its detail beside them, but not what the
/// 2D view holds on this side: the buffers the frame was decoded into, the
/// read-ahead's, and the planes of the frames left that the plane cache
/// kept, go before it is planned again, so the RAM they held counts free.
/// They are dropped, not handed to the plane cache, which holds nothing
/// after. The way back to the 2D view uploads nothing.
#[test]
fn a_volume_reduced_for_ram_has_the_2d_views_buffers_given_back_not_its_textures() {
    let mut viewer = opened_lzw();
    let mut r = Recorder {
        memory: Some(1 << 20),
        ..Default::default()
    };
    let inputs = FrameInputs::default();
    // Frames left keep their planes; the one shown is in the buffers.
    for t in [1, 2, 0] {
        viewer.document_mut().unwrap().set_frame(t);
        viewer.sync(&mut r, &inputs);
    }
    assert_eq!(r.ledger.used(Class::Frame2d), FRAME);
    assert!(viewer.residency.decode.held_bytes() >= FRAME as usize);
    let kept = plane_cache(&viewer).used();
    assert_eq!(kept, 2 * FRAME, "frames 1 and 2 kept");
    // Half of what is free is what a volume may be built in.
    RAM.set(Some(Some(2 * 3000)));
    r.take();

    viewer.view_mode = ViewMode::Volume;
    let calls = sync_until_built(&mut viewer, &mut r, &inputs);
    assert!(
        !calls.iter().any(|c| matches!(c, Call::ReleaseImage)),
        "{:?}",
        kinds(&calls)
    );
    let reduction = viewer.volume_reduction().unwrap();
    assert_eq!(reduction.cause, ReductionCause::HostMemory);
    assert_eq!(viewer.residency.decode.held_bytes(), 0);
    assert!(viewer.document().unwrap().services.prefetch.is_none());
    assert_eq!(r.ledger.used(Class::Frame2d), FRAME);
    assert_eq!(plane_cache(&viewer).used(), 0, "neither kept nor held");
    let planes = viewer.memory_budget().report();
    let planes = planes.iter().find(|a| a.name == "decoded planes");
    assert_eq!(planes.map(|a| a.used), Some(0));

    viewer.view_mode = ViewMode::Movie;
    viewer.sync(&mut r, &inputs);
    assert_eq!(kinds(&r.take()), ["size", "params"], "nothing to upload");
    RAM.set(None);
}

/// The plan takes from the renderer only how it stores a volume and its 3D
/// limit; the rest is the document's, the view's and the screen's. The
/// strides are the generation's, planned once ([`plan_reduction`]).
#[test]
fn the_plan_takes_the_format_and_the_limit_from_the_caps() {
    let viewer = opened();
    let doc = viewer.document().unwrap();
    let view = crate::VolumeSettings::default();
    let inputs = crate::VolumeInputs::default();
    let glow = VolumeCaps {
        max_3d_size: 2048,
        unorm16: true,
        float32: true,
        half_floats: false,
    };
    let plan = plan_volume(doc, glow, 1, (2, 1, 3), crate::volume::Level::Full);
    assert_eq!(
        (plan.format, plan.strides, plan.time),
        (TexelFormat::Unorm16, (2, 1, 3), 1)
    );
    assert_eq!(
        (plan.channels, plan.slices, plan.frames, plan.rgb),
        (2, 1, 3, false)
    );
    let small = VolumeCaps {
        max_3d_size: 256,
        unorm16: false,
        float32: false,
        half_floats: true,
    };
    let plan = plan_volume(doc, small, 0, (1, 1, 1), crate::volume::Level::Full);
    assert_eq!(plan.format, TexelFormat::Float16);
    // The reduction: of the frame's width and height, the volume's depth,
    // and every channel, as the device stores them, within its limit.
    let reduction = plan_reduction(doc, glow, 64 * MB, &view, &inputs);
    assert_eq!(
        reduction,
        crate::volume::choose_strides(
            (W, H, 3),
            2,
            TexelFormat::Unorm16,
            64 * MB,
            view.scale,
            2048,
            u32::MAX
        )
    );
    assert_eq!(
        (reduction.dims, reduction.cause),
        ((W, H, 3), crate::ReductionCause::None)
    );
    let tiny = plan_reduction(doc, glow, 1024, &view, &inputs);
    assert_eq!(tiny.cause, crate::ReductionCause::Budget);
}

/// Each kind of sample goes to its own texture, in that texture's units: an
/// 8-bit stack raw into an R8Uint, a signed 16-bit one moved onto the
/// unsigned scale of the R16Uint the decoder fills (`+ 32768`), and a float
/// one raw into an R32F, which the shader is told to sample instead of the
/// integer texture. The window, held in the file's units, reaches the shader
/// in the texture's. (The recorder holds every plane to the kind and size its
/// channel was given.)
#[test]
fn each_kind_of_sample_reaches_its_own_texture_in_its_units() {
    use ChannelKind::{Float, Int16, Int8};
    // The type, its texture, what the texture holds of a file value (the
    // value plus this), the shader's float flag, and a window in file units.
    for (ty, kind, offset, is_float, window) in [
        (SampleType::U8, Int8, 0.0, 0.0, Window::new(10.0, 200.0)),
        (
            SampleType::I16,
            Int16,
            32768.0,
            0.0,
            Window::new(-1500.0, 2500.0),
        ),
        (SampleType::F32, Float, 0.0, 1.0, Window::new(-0.5, 4000.25)),
    ] {
        let what = format!("{ty:?}");
        let texture = |p| value(ty, p) + offset as f64;
        let mut viewer = opened_as(ty, 2, 1, 3);
        let mut r = Recorder::default();
        viewer.sync(&mut r, &FrameInputs::default());
        let calls = r.take();
        let sized: Vec<&[ChannelKind]> = calls
            .iter()
            .filter_map(|c| match c {
                Call::EnsureSize { kinds, .. } => Some(kinds.as_slice()),
                _ => None,
            })
            .collect();
        assert_eq!(sized, [[kind, kind].as_slice()], "{what}");
        assert_eq!(
            uploads(&calls),
            [(0, texture(0)), (1, texture(1))],
            "{what}"
        );
        let p = params(&calls);
        assert_eq!(
            [p.channels[0].is_float, p.channels[1].is_float],
            [is_float; 2],
            "{what}"
        );

        let mut doc = viewer.document_mut().unwrap();
        assert!(doc.display_mut().set_window(0, window), "{what}");
        doc.set_frame(1);
        viewer.sync(&mut r, &FrameInputs::default());
        let calls = r.take();
        assert_eq!(
            uploads(&calls),
            [(0, texture(2)), (1, texture(3))],
            "{what}"
        );
        let p = params(&calls).channels[0];
        assert_eq!(
            (p.min_max, p.is_float),
            ([window.lo + offset, window.hi + offset], is_float),
            "{what}"
        );
    }
}

/// In the 3D view each kind is stored, flagged and windowed as the volume
/// builder normalizes it: an integer channel as a unorm of its texture's
/// scale (an 8-bit one over 255, a signed 16-bit one moved onto the
/// unsigned scale and over 65535), a float one over the span of its first
/// plane with contrast, which the shader is told to read as a float. Each
/// window below is 0.2 to 0.8 of the voxels' scale.
#[test]
fn each_kind_of_volume_is_stored_flagged_and_windowed_as_it_is_normalized() {
    let float_lo = value(SampleType::F32, 0);
    for (ty, format, is_float, window, corner) in [
        (
            SampleType::U8,
            TexelFormat::Unorm8,
            0.0,
            Window::new(51.0, 204.0),
            [0, 1].map(|p| value(SampleType::U8, p) / 255.0),
        ),
        (
            SampleType::I16,
            TexelFormat::Unorm16,
            0.0,
            Window::new(-19661.0, 19660.0),
            [0, 1].map(|p| (value(SampleType::I16, p) + 32768.0) / 65535.0),
        ),
        (
            // Channel 0's span is plane 0's value to that plus FLOAT_RISE.
            SampleType::F32,
            TexelFormat::Float32,
            1.0,
            Window::new(
                (float_lo + 0.2 * FLOAT_RISE) as f32,
                (float_lo + 0.8 * FLOAT_RISE) as f32,
            ),
            // Each channel's first plane is the bottom of its span.
            [0.0, 0.0],
        ),
    ] {
        let what = format!("{ty:?}");
        let mut viewer = opened_as(ty, 2, 1, 3);
        viewer.view_mode = ViewMode::Volume;
        let mut doc = viewer.document_mut().unwrap();
        assert!(doc.display_mut().set_window(0, window), "{what}");
        let mut r = Recorder::default();
        let inputs = FrameInputs::default();
        let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
        let (dims, channels, stored, origin) = the_volume(&calls);
        assert_eq!((dims, channels, stored), ((W, H, 3), 2, format), "{what}");
        assert_near(&origin, &corner.map(|v| v as f32), &what);

        viewer.sync(&mut r, &inputs);
        let p = volume_params(&r.take());
        assert_eq!(p.is_float[..2], [is_float; 2], "{what}");
        assert_near(&p.windows[..2], &[0.2, 0.8], &what);
    }
}

/// A stack through time in 3D: the volume is the slices of the timepoint on
/// screen, and a step to another timepoint rebuilds it from that one's
/// planes, once, in place of the last (nothing is given back first, as it is
/// for another volume: the textures are refilled).
#[test]
fn a_volume_through_time_is_rebuilt_from_each_timepoint() {
    // Two channels, three slices, two timepoints: the planes of timepoint
    // `t` start at `t * 6`.
    let mut viewer = opened_as(SampleType::U16, 2, 3, 2);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let inputs = FrameInputs::default();
    let unorm = |p| (sample(p) / 65535.0) as f32;
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    let (dims, channels, _, origin) = the_volume(&calls);
    assert_eq!((dims, channels), ((W, H, 3), 2), "the slices are the depth");
    assert_near(&origin, &[unorm(0), unorm(1)], "timepoint 0");

    viewer.document_mut().unwrap().set_frame(1);
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    assert!(!calls.iter().any(|c| matches!(c, Call::ReleaseVolume)));
    let (dims, _, _, origin) = the_volume(&calls);
    assert_eq!(dims, (W, H, 3));
    assert_near(&origin, &[unorm(6), unorm(7)], "timepoint 1");
    for _ in 0..3 {
        viewer.sync(&mut r, &inputs);
        assert!(volume_uploads(&r.take()).is_empty(), "built once");
    }
}

/// Every timepoint of a 4D stack is built at the reduction planned for the
/// first: the strides are planned once a generation, not once a build, so a
/// scrub through five timepoints refills textures of one shape however the
/// view's voxel scale (which decides the axis given up first) moves
/// meanwhile. Planned once a build, the second timepoint came back another
/// shape, and its upload replaced the textures instead of refilling them.
#[test]
fn a_scrub_through_time_keeps_the_reduction_planned_for_the_first_timepoint() {
    // One channel, four slices, five timepoints, 32 x 16: some 4.7 KB with
    // its mips, against a budget of 2 KB.
    let mut viewer = opened_as(SampleType::U16, 1, 4, 5);
    viewer.view_mode = ViewMode::Volume;
    viewer.residency.volume.budget_cap = Some(2048);
    let mut r = Recorder::default();
    let inputs = FrameInputs::default();
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    let (first, ..) = the_volume(&calls);
    assert!(first != (W, H, 4), "reduced: {first:?}");
    for t in 1..5 {
        // Finest in z, then in x and y: a fresh plan would give up the other
        // axis first.
        viewer.volume.scale = if t % 2 == 1 {
            [10.0, 10.0, 1.0]
        } else {
            [1.0, 1.0, 10.0]
        };
        viewer.document_mut().unwrap().set_frame(t);
        let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
        let (dims, ..) = the_volume(&calls);
        assert_eq!(dims, first, "timepoint {t}");
        assert_eq!(viewer.volume_reduction().map(|r| r.dims), Some(first));
    }
    assert_eq!(
        r.driver_asks.get(),
        2,
        "the free memory, asked once for the 2D textures, once for the volumes"
    );
}

/// A `w` x `h` 8-bit stack of `frames` frames, open in the 3D view.
fn opened_in_3d(w: u32, h: u32, frames: u32) -> Viewer {
    let opts = WriterOptions::new(w, h, SampleType::U8);
    let mut writer = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    for f in 0..frames {
        writer
            .write_frame_u8(&vec![f as u8 * 50 + 7; (w * h) as usize])
            .unwrap();
    }
    let mut viewer = Viewer::new();
    let bytes = writer.finish().unwrap().into_inner();
    viewer.load_bytes(bytes, "wide.tif".into()).unwrap();
    viewer.view_mode = ViewMode::Volume;
    viewer
}

/// The 3D view's notes, as a frontend lists them.
fn volume_notes(viewer: &Viewer) -> Vec<VolumeNote> {
    viewer
        .notices()
        .filter_map(|n| match n {
            Notice::Volume(v) => Some(v.clone()),
            _ => None,
        })
        .collect()
}

/// A volume over its budget is said to be subsampled as soon as the sync has
/// planned it, before its build lands: how large it will be, how many of
/// the stack's voxels each of its voxels averages, and that the budget is
/// why. The volume that lands is that size, and is still said to be.
#[test]
fn a_volume_over_budget_is_said_to_be_subsampled_before_it_lands() {
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    // Two channels of 32 x 16 x 3 at 16 bits: some 7 KB with the mips,
    // against the VRAM limit's 95% of 4 KB.
    let mut r = Recorder {
        memory: Some(4096),
        ..Recorder::default()
    };
    let inputs = FrameInputs::default();
    assert_eq!(viewer.volume_reduction(), None, "not planned before 3D");
    viewer.sync(&mut r, &inputs);
    let reduction = viewer.volume_reduction().expect("planned");
    assert_eq!(reduction.cause, crate::ReductionCause::Budget);
    assert_ne!(reduction.strides, (1, 1, 1));
    assert_eq!(volume_notes(&viewer), [VolumeNote::Subsampled(reduction)]);

    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, calls| {
        v.volume_built() && uploaded_a_volume(v, calls)
    });
    let (dims, ..) = the_volume(&calls);
    assert_eq!(dims, reduction.dims);
    assert_eq!(volume_notes(&viewer), [VolumeNote::Subsampled(reduction)]);
    // Said of the 3D view alone.
    viewer.view_mode = ViewMode::Movie;
    assert!(volume_notes(&viewer).is_empty());
}

/// The VRAM limit is a budget like any other: lowered below what a volume on
/// show needs, the volume is planned again and said to be subsampled, as a
/// first plan over budget is, before the smaller one lands; raised again, it
/// is planned at full size, and the note goes. Planned again in the sync's
/// own pass over the limit, which used to rebuild the volume and say
/// nothing: the line told of a full-size volume while a reduced one was up.
#[test]
fn a_lower_vram_limit_is_said_to_subsample_the_volume_and_a_higher_one_not() {
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    // Some 7 KB with the mips (see above): within 95% of 8 KB, not 50%.
    let mut r = Recorder {
        memory: Some(8192),
        ..Recorder::default()
    };
    let inputs = FrameInputs::default();
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    assert_eq!(the_volume(&calls).0, (W, H, 3));
    assert!(volume_notes(&viewer).is_empty());

    viewer.vram_share = VramShare::Percent50;
    viewer.sync(&mut r, &inputs);
    let reduction = viewer.volume_reduction().expect("planned again");
    assert_eq!(reduction.cause, crate::ReductionCause::Budget);
    assert_eq!(volume_notes(&viewer), [VolumeNote::Subsampled(reduction)]);
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    assert_eq!(the_volume(&calls).0, reduction.dims);
    assert_ne!(reduction.dims, (W, H, 3));
    assert_eq!(volume_notes(&viewer), [VolumeNote::Subsampled(reduction)]);

    viewer.vram_share = VramShare::Percent95;
    viewer.sync(&mut r, &inputs);
    assert!(
        volume_notes(&viewer).is_empty(),
        "{:?}",
        volume_notes(&viewer)
    );
    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    assert_eq!(the_volume(&calls).0, (W, H, 3));
    assert_eq!(
        viewer.volume_reduction().map(|r| r.cause),
        Some(crate::ReductionCause::None)
    );
}

/// A volume planned again after an upload ran out of GPU memory says what it
/// came to, in place of the note that it did not fit: the size it was cut
/// to, which is the size of the volume then built and uploaded, and why.
/// The note that it did not fit used to stay, saying nothing of the size.
#[test]
fn a_volume_planned_again_after_running_out_of_memory_says_its_size() {
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder {
        memory: Some(1 << 30),
        ..Recorder::default()
    };
    let inputs = FrameInputs::default();
    sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    assert!(volume_notes(&viewer).is_empty());
    // What an upload that ran out of memory leaves (see `out_of_memory`), at
    // a cap this small stack is cut by: the real floor is 32 MiB.
    viewer.residency.volume.budget_cap = Some(4096);
    viewer.notices.set(Notice::Volume(VolumeNote::Reduced));
    viewer.residency.volume.rebuild();

    let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    let reduction = viewer.volume_reduction().expect("planned again");
    assert_eq!(reduction.cause, crate::ReductionCause::OutOfMemory);
    assert_eq!(the_volume(&calls).0, reduction.dims);
    assert_ne!(reduction.dims, (W, H, 3));
    assert_eq!(viewer.volume_texture_budget(), Some(4096));
    assert_eq!(volume_notes(&viewer), [VolumeNote::Subsampled(reduction)]);
}

/// Which of the budget's limits a reduction is put down to: the tightest of
/// the cap an upload that ran out of memory left, the RAM the volume is built
/// in (half of what is free), and the VRAM limit's share of the GPU. A
/// volume the RAM limited was said to fit the GPU memory set aside for it.
#[test]
fn a_reduction_is_put_down_to_the_tightest_of_the_budgets_limits() {
    const MIB: u64 = 1 << 20;
    let free = Some(1024 * MIB);
    let cause = |ram: Option<u64>, cap: Option<u64>| {
        budget_cause(
            vram(VramShare::Percent95, free),
            ram,
            cap.map(|c| c as usize),
        )
    };
    use crate::ReductionCause::{Budget, HostMemory, OutOfMemory};
    assert_eq!(cause(Some(64 * 1024 * MIB), None), Budget);
    assert_eq!(cause(None, None), Budget, "the system does not say");
    assert_eq!(cause(Some(1024 * MIB), None), HostMemory, "512 MiB of RAM");
    assert_eq!(cause(Some(1024 * MIB), Some(256 * MIB)), OutOfMemory);
    assert_eq!(cause(Some(1024 * MIB), Some(768 * MIB)), HostMemory);
    assert_eq!(cause(None, Some(512 * MIB)), OutOfMemory);
    assert_eq!(cause(None, Some(2048 * MIB)), Budget);
    // At 25% the VRAM limit is the tighter of the two again.
    assert_eq!(
        budget_cause(vram(VramShare::Percent25, free), Some(1024 * MIB), None),
        Budget
    );
}

/// Reduced to what the screen can show, a volume is as it is meant to be,
/// and nothing is said; reduced further because the device's 3D textures are
/// smaller, it is said, and why.
#[test]
fn a_volume_reduced_for_the_screen_alone_is_not_remarked_on() {
    // 2100 voxels across, on a screen of 800 x 600: twice that is 1600, and
    // the floor of 2048 halves it.
    let mut inputs = FrameInputs::default();
    inputs.volume.screen = crate::PhysicalPx::new(800.0, 600.0);
    for (max_3d_size, cause, strides) in [
        (16384, crate::ReductionCause::Screen, (2, 1, 1)),
        (1024, crate::ReductionCause::TextureLimit, (3, 1, 1)),
    ] {
        let mut viewer = opened_in_3d(2100, 2, 2);
        let mut r = Recorder {
            caps: VolumeCaps {
                max_3d_size,
                unorm16: true,
                float32: true,
                half_floats: false,
            },
            ..Recorder::default()
        };
        let calls = sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
        let reduction = viewer.volume_reduction().expect("planned");
        assert_eq!((reduction.cause, reduction.strides), (cause, strides));
        assert_eq!(the_volume(&calls).0, reduction.dims);
        let notes = volume_notes(&viewer);
        if cause.worth_a_notice() {
            assert_eq!(notes, [VolumeNote::Subsampled(reduction)]);
        } else {
            assert!(notes.is_empty(), "{notes:?}");
        }
    }
}

/// What the ray-march is given that the sync works out from the display and
/// the view, every frame: each channel's isosurface colour, from the
/// brightest point of its LUT rather than its top entry (a stretched palette
/// ends black there), and the gain the mode takes: the MIP's own, the alpha
/// blend's own or its autolevel, and none for the surface, which shades.
#[test]
fn the_ray_march_takes_its_colours_from_the_luts_and_its_gain_from_the_mode() {
    use scivis_render::VolumeRender::{Alpha, Mip, Surface};
    let mut viewer = opened();
    viewer.view_mode = ViewMode::Volume;
    // Channel 0 brightest halfway along, channel 1 a gray ramp.
    let peaked: scivis_render::Lut = std::array::from_fn(|i| {
        let from_middle = (i as i32 - 128).unsigned_abs();
        [255u32.saturating_sub(2 * from_middle) as u8; 3]
    });
    let ramp: scivis_render::Lut = std::array::from_fn(|i| [i as u8; 3]);
    let doc = viewer.document.as_mut().unwrap();
    doc.display.set_luts(vec![peaked, ramp]);
    let mut r = Recorder::default();
    let inputs = FrameInputs::default();
    sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    let autolevel = crate::brightness::autolevel(viewer.volume.density);
    for (render, auto, gain) in [
        (Mip, false, 2.5),
        (Alpha, false, 1.75),
        (Alpha, true, autolevel),
        (Surface, false, 1.0),
    ] {
        viewer.volume.render = render;
        viewer.volume.mip_brightness = 2.5;
        viewer.volume.volume_brightness = 1.75;
        viewer.volume.volume_autolevel = auto;
        viewer.sync(&mut r, &inputs);
        let p = volume_params(&r.take());
        assert_eq!(p.brightness, gain, "{render:?}, autolevel {auto}");
        assert_eq!(p.albedo_t[..2], [128.0 / 255.0, 1.0], "{render:?}");
    }
}

// ------------------------------------------------------------- previews

/// The volumes uploaded, in order, as `(dims, the first channel's voxel at
/// the origin)`: which plane the first slice was built from.
fn volumes(calls: &[Call]) -> Vec<((u32, u32, u32), f32)> {
    calls
        .iter()
        .filter_map(|c| match c {
            Call::UploadVolume { dims, corner, .. } => Some((*dims, corner[0])),
            _ => None,
        })
        .collect()
}

/// Whether the shares handed over drew the volume before meanwhile.
fn held(calls: &[Call]) -> Vec<bool> {
    calls
        .iter()
        .filter_map(|c| match c {
            Call::VolumeShare { held, .. } => Some(*held),
            _ => None,
        })
        .collect()
}

/// Plane `p` of a [`stack_of`] 16-bit stack, as a unorm16 volume holds it.
fn unorm(p: u32) -> f32 {
    (sample(p) / 65535.0) as f32
}

/// A stack whose planes take more than `preview_from` bytes is shown as a
/// preview first: a volume one plane in eight deep, of the middle plane of
/// each eight, drawn and said to be a preview, and building still. Then the
/// full volume, handed over a share a sync while the preview is drawn, the
/// view never without a volume between the two. Without a preview, the
/// view showed nothing until the whole of the full pass was built.
#[test]
fn a_stack_slow_to_read_shows_a_preview_and_then_the_full_volume() {
    let mut viewer = opened_as(SampleType::U16, 1, 1, 112);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.preview_from = 0;
    inputs.volume.upload_bytes = 32 << 10;
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| v.volume_built());
    assert_eq!(volumes(&calls), [((W, H, 14), unorm(3))], "the preview");
    assert!(viewer.volume_preview());
    assert!(viewer.volume_building(), "the full volume is still to come");
    assert_eq!(held(&calls), [false], "nothing up to draw meanwhile");

    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        assert!(v.volume_built(), "a volume to draw all the way");
        !v.volume_building()
    });
    assert_eq!(
        volumes(&calls),
        [((W, H, 112), unorm(0))],
        "the full volume"
    );
    let held = held(&calls);
    assert!(held.len() > 1 && held.iter().all(|&h| h), "{held:?}");
    assert!(!viewer.volume_preview());
    assert_eq!(r.held, None, "the preview's memory is back");
    assert!(!r.volume_pending());
    assert!(!viewer.sync(&mut r, &inputs).needs_repaint, "settled");
}

/// A stack whose planes take no more than `preview_from` bytes is built as
/// it always was: one volume, the full one, and never a preview. The limit
/// is what the file holds of the planes: 32 x 16 16-bit samples of 112.
#[test]
fn a_stack_quick_to_read_has_no_preview() {
    let source = (W * H * 2 * 112) as u64;
    for (preview_from, previewed) in [
        (crate::PREVIEW_THRESHOLD, false),
        (source, false),
        (source - 1, true),
    ] {
        let mut viewer = opened_as(SampleType::U16, 1, 1, 112);
        viewer.view_mode = ViewMode::Volume;
        let mut r = Recorder::default();
        let mut inputs = FrameInputs::default();
        inputs.volume.preview_from = preview_from;
        let mut shown_preview = false;
        let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| {
            shown_preview |= v.volume_preview();
            v.volume_built() && !v.volume_building()
        });
        let got = volumes(&calls);
        if previewed {
            assert_eq!(got.len(), 2, "{preview_from}: {got:?}");
            assert!(shown_preview);
        } else {
            assert_eq!(got, [((W, H, 112), unorm(0))], "{preview_from}");
            assert!(!shown_preview, "{preview_from}");
        }
    }
}

/// A scrub through the timepoints of a 4D stack slow to read shows every
/// timepoint it stops on long enough as a preview, latest wins, and builds
/// whole only the one it rests on: the full build of a timepoint left,
/// asked for once its preview is up, goes with it, cancelled at its next
/// plane. Previews of one size refill one another in place.
#[test]
fn a_scrub_through_time_previews_every_timepoint_and_builds_the_last_whole() {
    // One channel, sixteen slices, four timepoints: previews two slices deep.
    let mut viewer = opened_as(SampleType::U16, 1, 16, 4);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.preview_from = 0;
    // A full volume many syncs long without threads, so that the one
    // asked for below is still being built when the scrub moves on.
    inputs.volume.build_units = 1;
    let mut all = Vec::new();
    for t in 0..4u32 {
        viewer.document_mut().unwrap().set_frame(t as usize);
        let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| {
            v.residency.volume.built_frame == Some(t as usize)
        });
        assert!(viewer.volume_preview(), "timepoint {t}");
        all.extend(calls);
        // On to the next once this one's full volume is asked for.
        viewer.sync(&mut r, &inputs);
        all.extend(r.take());
        let generation = viewer.residency.volume.generation;
        assert_eq!(
            viewer.residency.volume.requested,
            Some((generation, t as usize, Level::Full)),
            "timepoint {t}"
        );
    }
    all.extend(sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        !v.volume_building()
    }));
    let preview = |t: u32| ((W, H, 2), unorm(t * 16 + 3));
    let full = ((W, H, 16), unorm(3 * 16));
    assert_eq!(
        volumes(&all),
        [preview(0), preview(1), preview(2), preview(3), full]
    );
    assert_eq!(
        shares(&all).len(),
        5,
        "a preview a sync, and a full volume beside the last"
    );
    assert!(!viewer.volume_preview());
}

/// A preview that cannot be built is not said: the full volume is built in
/// its place, and says why it cannot be, as a stack without a preview does.
#[test]
fn a_preview_that_fails_gives_way_to_the_full_volume() {
    // Twelve planes, the fourth, the first preview slice's, garbled.
    let mut viewer = Viewer::new();
    viewer
        .load_bytes(garbled_lzw(1, 12, 3), "garbled.tif".into())
        .unwrap();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.preview_from = 0;
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| v.volume_failed());
    assert!(volume_uploads(&calls).is_empty(), "nothing to upload");
    assert!(
        matches!(&volume_notes(&viewer)[..], [VolumeNote::Failed(why)] if why.contains("LZW")),
        "{:?}",
        volume_notes(&viewer)
    );
    assert_eq!(viewer.residency.volume.planned.unwrap().preview, None);
    assert!(!viewer.volume_building());
}

/// A plan of a generation of [`zeroed`] volumes 64 voxels a side whose
/// volumes may take `budget` bytes, with previews.
fn planned_at(budget: usize) -> Planned {
    Planned {
        budget,
        reduction: crate::volume::choose_strides(
            (64, 64, 64),
            1,
            TexelFormat::Unorm8,
            budget,
            [1.0; 3],
            2048,
            u32::MAX,
        ),
        preview: Some((1, 1, crate::volume::PREVIEW_DEPTH_STEP)),
        beside_2d: 0,
    }
}

/// Two volumes of a generation of different sizes — the full one after its
/// preview — are drawn one while the other is handed over when the two fit
/// in the generation's budget, the VRAM limit's; the preview up is given
/// back first when they do not, and nothing is said to be up meanwhile.
#[test]
fn the_volume_up_is_drawn_while_the_next_is_handed_over_if_both_fit() {
    let preview = Arc::new(zeroed((64, 64, 8)));
    let full = Arc::new(zeroed((64, 64, 64)));
    let both = preview.layout.total_bytes() + full.layout.total_bytes();
    for (free, kept) in [(both, true), (both - 1, false)] {
        let mut r = Recorder::default();
        let mut res = VolumeResidency::default();
        res.planned = Some(planned_at(free));
        let mut notices = Notices::default();
        let key = (res.generation, 0, Level::Preview);
        upload_volume(
            &mut r,
            Arc::clone(&preview),
            key,
            &mut res,
            &mut notices,
            4 << 10,
        );
        while continue_upload(&mut r, &mut res, &mut notices, 4 << 10) {}
        assert_eq!((res.built_frame, res.preview_up), (Some(0), true));
        r.take();

        let key = (res.generation, 0, Level::Full);
        let mut more = upload_volume(
            &mut r,
            Arc::clone(&full),
            key,
            &mut res,
            &mut notices,
            4 << 10,
        );
        let calls = r.take();
        let released = calls.iter().any(|c| matches!(c, Call::ReleaseVolume));
        assert_eq!(released, !kept, "free {free}");
        while more {
            assert_eq!(r.held.is_some(), kept, "free {free}");
            let up = if kept { Some(0) } else { None };
            assert_eq!(res.built_frame, up, "free {free}");
            more = continue_upload(&mut r, &mut res, &mut notices, 4 << 10);
        }
        assert_eq!((res.built_frame, res.preview_up), (Some(0), false));
        assert_eq!(r.held, None);
    }
}

/// A preview with no room beside the full volume up, of another timepoint
/// (a step through time), is not shown: the full volume stays drawn, given
/// back for nothing, previews go for the generation, each timepoint's as
/// large, and the full volume asked for next refills its textures in
/// place. Given back for the preview, the view went blank for the
/// preview's handover, and again for the full volume's into new textures.
#[test]
fn a_preview_with_no_room_beside_the_full_volume_up_is_not_shown() {
    let preview = Arc::new(zeroed((64, 64, 8)));
    let full = Arc::new(zeroed((64, 64, 64)));
    let mut r = Recorder::default();
    let mut res = VolumeResidency::default();
    res.planned = Some(planned_at(full.layout.total_bytes()));
    let mut notices = Notices::default();
    let key = (res.generation, 0, Level::Full);
    upload_volume(&mut r, full, key, &mut res, &mut notices, u64::MAX);
    assert_eq!((res.built_frame, res.preview_up), (Some(0), false));
    r.take();

    let key = (res.generation, 1, Level::Preview);
    let more = upload_volume(&mut r, preview, key, &mut res, &mut notices, u64::MAX);
    assert!(!more);
    assert!(r.take().is_empty(), "neither given back nor handed over");
    assert_eq!((res.built_frame, res.preview_up), (Some(0), false));
    assert!(r.textures.is_some(), "the full volume drawn still");
    assert_eq!(res.planned.unwrap().preview, None, "no previews after it");
}

/// So a step through time on a card with no room for a preview beside the
/// full volume never leaves the view without a volume: the new timepoint's
/// full volume refills the textures there in one call. The budget is cut
/// to the full volume's own size to stand for such a card; planned, a
/// preview always fits beside its full volume (see `plan_levels`).
#[test]
fn a_step_through_time_with_no_room_for_a_preview_keeps_a_volume_drawn() {
    let mut viewer = opened_as(SampleType::U16, 1, 16, 4);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.preview_from = 0;
    sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built() && !v.volume_building()
    });
    r.take();
    let volume = &mut viewer.residency.volume;
    volume.planned.as_mut().unwrap().budget = volume.uploaded_bytes;
    for t in [1u32, 2] {
        viewer.document_mut().unwrap().set_frame(t as usize);
        let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| {
            assert!(
                v.volume_built(),
                "timepoint {t}: a volume drawn all the way"
            );
            v.residency.volume.built_frame == Some(t as usize) && !v.volume_building()
        });
        let released = calls.iter().any(|c| matches!(c, Call::ReleaseVolume));
        assert!(!released, "timepoint {t}");
        assert_eq!(volumes(&calls), [((W, H, 16), unorm(t * 16))], "{t}");
        let (bytes, _) = volume_uploads(&calls)[0];
        assert_eq!(shares(&calls), [(bytes as u64, true)], "{t}: in place");
    }
}

/// The full volume and its preview, on the GPU together while the full one
/// is handed over beside it, take no more than the VRAM limit allows: the
/// full volume is planned to the limit less the room a preview takes. At a
/// limit of a quarter of what the driver reports, the two held together
/// never pass the generation's budget. Planned to the whole budget, and
/// held beside it within all the driver reported, they took 147 376 bytes
/// of a budget of 131 040.
#[test]
fn a_volume_and_its_preview_together_keep_to_the_vram_limit() {
    let mut viewer = opened_as(SampleType::U16, 1, 1, 112);
    viewer.view_mode = ViewMode::Volume;
    viewer.vram_share = VramShare::Percent25;
    let full = VolumeLayout::new((W, H, 112), 1, TexelFormat::Unorm16).total_bytes();
    let mut r = Recorder {
        memory: Some(4 * full as u64),
        ..Recorder::default()
    };
    let mut inputs = FrameInputs::default();
    inputs.volume.preview_from = 0;
    inputs.volume.upload_bytes = 32 << 10;
    // What the recorder holds after each sync: the textures there, and
    // those of the volume drawn meanwhile.
    let bytes = |l: &Option<VolumeLayout>| l.as_ref().map_or(0, VolumeLayout::total_bytes);
    let mut most = 0;
    let mut calls = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !(viewer.volume_built() && !viewer.volume_building()) {
        viewer.sync(&mut r, &inputs);
        calls.extend(r.take());
        most = most.max(bytes(&r.textures) + bytes(&r.held));
        assert!(Instant::now() < deadline, "never came");
        std::thread::sleep(Duration::from_millis(2));
    }
    let planned = viewer.residency.volume.planned.unwrap();
    assert!(most <= planned.budget, "{most} > {}", planned.budget);
    assert_eq!(volumes(&calls).len(), 2, "a preview and the full volume");
    assert!(held(&calls).contains(&true), "the preview drawn beside it");
}

/// A full volume that fails to build after its preview is up leaves the
/// preview drawn, said to be a preview still, the failure said, and
/// nothing more to wait for: drawn as if it were the volume, the coarse
/// preview was taken for it, beside a note that the volume had failed.
/// Plane 0, garbled, is one no slice of the preview reads.
#[test]
fn a_full_volume_that_fails_after_its_preview_leaves_the_preview_said() {
    let mut viewer = Viewer::new();
    viewer
        .load_bytes(garbled_lzw(1, 12, 0), "garbled.tif".into())
        .unwrap();
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.preview_from = 0;
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| v.volume_failed());
    assert_eq!(volumes(&calls), [((W, H, 2), (3000.0 / 65535.0) as f32)]);
    assert!(viewer.volume_built() && viewer.volume_preview());
    assert!(!viewer.volume_building(), "nothing more to wait for");
    assert!(
        matches!(&volume_notes(&viewer)[..], [VolumeNote::Failed(why)] if why.contains("LZW")),
        "{:?}",
        volume_notes(&viewer)
    );
    for _ in 0..3 {
        viewer.sync(&mut r, &inputs);
        assert!(volume_uploads(&r.take()).is_empty(), "not asked for again");
        assert!(viewer.volume_preview() && !viewer.volume_building());
    }
}

/// Previews given up in a generation, the GPU having had no room for one,
/// stay given up when a change of the VRAM limit keeps the volume: the
/// next timepoint is built whole, with no preview first.
#[test]
fn previews_given_up_stay_given_up_when_the_vram_limit_keeps_the_volume() {
    let mut viewer = opened_as(SampleType::U16, 1, 16, 4);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    r.upload_results.push_back(Err(no_room()));
    let mut inputs = FrameInputs::default();
    inputs.volume.preview_from = 0;
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built() && !v.volume_building()
    });
    let preview = ((W, H, 2), unorm(3));
    assert_eq!(volumes(&calls), [preview, ((W, H, 16), unorm(0))]);
    assert_eq!(viewer.residency.volume.planned.unwrap().preview, None);
    let generation = viewer.residency.volume.generation;

    viewer.vram_share = VramShare::Percent50;
    viewer.sync(&mut r, &inputs);
    let volume = &viewer.residency.volume;
    assert_eq!(volume.generation, generation, "the volume kept");
    assert_eq!(
        volume.planned.unwrap().preview,
        None,
        "previews still given up"
    );
    viewer.document_mut().unwrap().set_frame(1);
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.residency.volume.built_frame == Some(1) && !v.volume_building()
    });
    assert_eq!(volumes(&calls), [((W, H, 16), unorm(16))], "whole at once");
}

/// The GPU out of memory for a volume handed over beside the one drawn
/// meanwhile, which goes with it: the volume is handed over again, alone,
/// the same size, rather than rebuilt at half as a volume alone that did
/// not fit is.
#[test]
fn a_volume_with_no_room_beside_the_one_drawn_is_handed_over_again_alone() {
    let preview = Arc::new(zeroed((64, 64, 8)));
    let full = Arc::new(zeroed((64, 64, 64)));
    let mut r = Recorder::default();
    let mut res = VolumeResidency::default();
    // Room for both, as the budget says: the GPU says otherwise.
    res.planned = Some(planned_at(1 << 30));
    let mut notices = Notices::default();
    let key = (res.generation, 0, Level::Preview);
    upload_volume(&mut r, preview, key, &mut res, &mut notices, u64::MAX);
    let generation = res.generation;
    r.take();

    r.upload_results.push_back(Err(no_room()));
    let key = (res.generation, 0, Level::Full);
    let more = upload_volume(&mut r, full, key, &mut res, &mut notices, 4 << 10);
    assert!(more, "to be handed over again");
    assert_eq!(res.built_frame, None, "nothing up");
    assert!(!res.uploading.as_ref().expect("kept").held);
    while continue_upload(&mut r, &mut res, &mut notices, 4 << 10) {}
    let calls = r.take();
    assert_eq!(volumes(&calls).len(), 2, "refused, then again");
    assert!(held(&calls).iter().all(|&h| !h), "alone");
    assert_eq!(res.generation, generation, "not rebuilt");
    assert_eq!(res.budget_cap, None);
    assert_eq!((res.built_frame, res.preview_up), (Some(0), false));
}

/// The same for a refusal that comes late, as WebGPU's does: the full
/// volume, refused beside the preview, is handed over again, alone, from
/// its first share, and is up as the full volume, not rebuilt smaller.
#[test]
fn a_late_refusal_beside_the_volume_drawn_hands_it_over_again_alone() {
    let mut viewer = opened_as(SampleType::U16, 1, 1, 112);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.preview_from = 0;
    inputs.volume.upload_bytes = 32 << 10;
    sync_until(&mut viewer, &mut r, &inputs, |_, calls| {
        held(calls).contains(&true)
    });
    let generation = viewer.residency.volume.generation;
    r.late = Some((no_room(), 1 << 20));
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built() && !v.volume_building()
    });
    assert_eq!(volumes(&calls), [((W, H, 112), unorm(0))], "again, alone");
    assert!(held(&calls).iter().all(|&h| !h));
    let volume = &viewer.residency.volume;
    assert_eq!(volume.generation, generation, "not rebuilt");
    assert_eq!(volume.budget_cap, None);
    assert!(!viewer.volume_preview());
}

/// A refusal for want of memory.
fn no_room() -> VolumeUploadError {
    VolumeUploadError::OutOfMemory("no room".into())
}

/// Without threads, a movie of a stack slow to read moves through time a
/// preview at a time while full volumes cannot keep up: a full build the
/// clock has moved on from gives way to the preview of the timepoint on
/// show, and once the movie stops the timepoint it rests on is built whole.
#[cfg(not(feature = "threads"))]
#[test]
fn without_threads_playback_shows_previews_while_full_volumes_lag() {
    // One channel, sixteen slices, four timepoints. At a unit a sync a
    // preview is three syncs or so, a full volume twenty, and the clock
    // moves on every sixth.
    let mut viewer = opened_as(SampleType::U16, 1, 16, 4);
    viewer.view_mode = ViewMode::Volume;
    viewer.playback.play();
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.build_units = 1;
    inputs.volume.preview_from = 0;
    let mut previews = Vec::new();
    for sync in 1..=120 {
        if sync % 6 == 0 {
            let mut doc = viewer.document_mut().unwrap();
            let next = (doc.frame() + 1) % 4;
            doc.set_frame(next);
        }
        viewer.sync(&mut r, &inputs);
        for (dims, _) in volumes(&r.take()) {
            assert_eq!(dims, (W, H, 2), "sync {sync}: only previews while playing");
            previews.push(viewer.residency.volume.built_frame.expect("up"));
        }
    }
    assert!(previews.len() >= 12, "{previews:?}");
    assert!((0..4).all(|t| previews.contains(&t)), "{previews:?}");

    viewer.playback.playing = false;
    let rest = viewer.document().unwrap().frame() as u32;
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| !v.volume_building());
    let full = volumes(&calls);
    assert_eq!(full.last(), Some(&((W, H, 16), unorm(rest * 16))));
}

/// A movie of a stack slow to read whose full volumes keep up with the
/// clock (here it moves on once the timepoint on show is up whole) shows
/// each timepoint whole, with threads or without: over the whole volume up,
/// the next timepoint's full volume is asked for first, and refills the
/// textures there in one call, as a stack without previews does. A preview
/// at each step showed the movie coarse and sharp in turn, and handed two
/// volumes over into new textures where one refill does.
#[test]
fn playback_whose_full_builds_keep_up_refills_the_volume_in_place() {
    let mut viewer = opened_as(SampleType::U16, 1, 16, 4);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.preview_from = 0;
    sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built() && !v.volume_building()
    });
    r.take();
    viewer.playback.play();
    for step in 1..=4u32 {
        let t = step % 4;
        viewer.document_mut().unwrap().set_frame(t as usize);
        let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| {
            assert!(v.volume_built(), "step {step}: a volume drawn all the way");
            assert!(!v.volume_preview(), "step {step}: no preview");
            v.residency.volume.built_frame == Some(t as usize) && !v.volume_building()
        });
        assert_eq!(
            volumes(&calls),
            [((W, H, 16), unorm(t * 16))],
            "step {step}"
        );
        let (bytes, _) = volume_uploads(&calls)[0];
        assert_eq!(
            shares(&calls),
            [(bytes as u64, true)],
            "step {step}: in place"
        );
    }
}

/// A movie whose full volumes cannot keep up with the clock (here it moves
/// on whenever a full build is asked for, before that can land) moves
/// through time a preview at a time, with threads or without. Over the
/// whole volume up, the next timepoint's full volume is asked for first;
/// once the clock has left it unbuilt, previews follow, each shown as the
/// timepoint it is of, and the view is never without a volume. Once the
/// movie stops, the timepoint it rests on is built whole. Nothing is kept
/// here (a budget of nothing): what kept volumes do to such a movie is the
/// next test's.
#[test]
fn playback_whose_full_builds_lag_shows_previews() {
    let mut viewer = opened_as(SampleType::U16, 1, 16, 4);
    viewer.set_memory_budget(0);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.preview_from = 0;
    // A full volume many syncs long without threads.
    inputs.volume.build_units = 1;
    sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built() && !v.volume_building()
    });
    r.take();
    let generation = viewer.residency.volume.generation;
    viewer.playback.play();
    viewer.document_mut().unwrap().set_frame(1);
    viewer.sync(&mut r, &inputs);
    assert_eq!(
        viewer.residency.volume.requested,
        Some((generation, 1, Level::Full)),
        "the full volume first"
    );
    let mut previews = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(30);
    while previews.len() < 8 {
        let full_asked = viewer
            .residency
            .volume
            .requested
            .is_some_and(|key| key.2 == Level::Full);
        if full_asked {
            let mut doc = viewer.document_mut().unwrap();
            let next = (doc.frame() + 1) % 4;
            doc.set_frame(next);
        }
        viewer.sync(&mut r, &inputs);
        assert!(viewer.volume_built(), "a volume drawn all the way");
        for (dims, corner) in volumes(&r.take()) {
            assert_eq!(dims, (W, H, 2), "only previews while playing");
            let t = viewer.residency.volume.built_frame.expect("up") as u32;
            assert_eq!(corner, unorm(t * 16 + 3), "shown as the timepoint it is of");
            previews.push(t);
        }
        assert!(Instant::now() < deadline, "{previews:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!((0..4).all(|t| previews.contains(&t)), "{previews:?}");
    assert_eq!(kept(&viewer).stats().kept, 0);

    viewer.playback.playing = false;
    let rest = viewer.document().unwrap().frame() as u32;
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| !v.volume_building());
    let full = volumes(&calls);
    assert_eq!(full.last(), Some(&((W, H, 16), unorm(rest * 16))));
    assert!(!viewer.volume_preview());
}

/// The movie of the test before, whose full volumes cannot keep up with
/// the clock, with room for volumes kept: a timepoint whose full volume
/// was built before, and kept, is shown whole, with no build. The first is,
/// built before the movie started, and any whose full build the clock left
/// but the builder finished. The others are shown a preview at a time, as
/// before, each as the timepoint it is of. The timepoint after a whole
/// volume has its full volume asked for first, as at the start of the
/// movie, so a timepoint the clock leaves before that lands may go unshown
/// in a round. Once the movie stops, the timepoint it rests on is whole,
/// kept or built.
#[test]
fn playback_whose_full_builds_lag_shows_the_volumes_kept_whole() {
    let mut viewer = opened_as(SampleType::U16, 1, 16, 4);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.preview_from = 0;
    inputs.volume.build_units = 1;
    sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built() && !v.volume_building()
    });
    r.take();
    viewer.playback.play();
    let (mut previews, mut whole) = (Vec::new(), Vec::new());
    let deadline = Instant::now() + Duration::from_secs(30);
    // Three times round.
    while previews.len() + whole.len() < 12 {
        let volume = &viewer.residency.volume;
        let full_asked = volume.requested.is_some_and(|key| key.2 == Level::Full);
        let frame = viewer.document().unwrap().frame();
        let whole_up = volume.built_frame == Some(frame) && !viewer.volume_preview();
        if full_asked || (whole_up && !viewer.volume_building()) {
            let mut doc = viewer.document_mut().unwrap();
            let next = (doc.frame() + 1) % 4;
            doc.set_frame(next);
        }
        let hits = kept(&viewer).stats().hits;
        viewer.sync(&mut r, &inputs);
        assert!(viewer.volume_built(), "a volume drawn all the way");
        for (dims, corner) in volumes(&r.take()) {
            let t = viewer.residency.volume.built_frame.expect("up") as u32;
            if dims == (W, H, 16) {
                assert_eq!(corner, unorm(t * 16), "shown as the timepoint it is of");
                assert_eq!(kept(&viewer).stats().hits, hits + 1, "kept, not built");
                whole.push(t);
            } else {
                assert_eq!(dims, (W, H, 2), "else only previews");
                assert_eq!(corner, unorm(t * 16 + 3), "shown as the timepoint it is of");
                previews.push(t);
            }
        }
        assert!(Instant::now() < deadline, "{previews:?} {whole:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(whole.contains(&0), "built before: {whole:?}");
    assert!(previews.contains(&2), "never built whole: {previews:?}");

    viewer.playback.playing = false;
    let rest = viewer.document().unwrap().frame() as u32;
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| !v.volume_building());
    let resting = viewer.residency.volume.built_frame == Some(rest as usize);
    match volumes(&calls).last() {
        Some(last) => assert_eq!(last, &((W, H, 16), unorm(rest * 16))),
        None => assert!(resting, "whole already, kept"),
    }
    assert!(!viewer.volume_preview());
}

// --------------------------------------------------------- the kept volumes

/// Show every timepoint of `viewer`'s 4D stack in turn, `rounds` times
/// round, each until its volume is up whole: the builds asked for on the
/// way, and the first voxel of every volume uploaded, a round each.
fn play_round(
    viewer: &mut Viewer,
    r: &mut Recorder,
    inputs: &FrameInputs,
    rounds: usize,
) -> (Vec<Vec<BuildKey>>, Vec<Vec<f32>>) {
    let n = viewer.document().unwrap().frame_count();
    let (mut asked, mut shown) = (Vec::new(), Vec::new());
    for _ in 0..rounds {
        let (mut builds, mut corners) = (Vec::new(), Vec::new());
        for t in 0..n {
            viewer.document_mut().unwrap().set_frame(t);
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                viewer.sync(r, inputs);
                corners.extend(volumes(&r.take()).into_iter().map(|(_, c)| c));
                if let Some(key) = viewer.residency.volume.requested {
                    if builds.last() != Some(&key) {
                        builds.push(key);
                    }
                }
                let volume = &viewer.residency.volume;
                if volume.built_frame == Some(t) && !viewer.volume_building() {
                    break;
                }
                assert!(Instant::now() < deadline, "timepoint {t}");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        asked.push(builds);
        shown.push(corners);
    }
    (asked, shown)
}

/// A 4D stack played round twice: the first time round every timepoint's
/// volume is built, and kept; the second, every one is found among them,
/// and handed over with no build asked for, with threads or without, each
/// the timepoint it is of, refilling the textures in place.
#[test]
fn a_4d_loop_played_round_again_builds_nothing() {
    // Two channels, three slices, five timepoints: the planes of timepoint
    // `t` start at `t * 6`.
    let mut viewer = opened_as(SampleType::U16, 2, 3, 5);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let inputs = FrameInputs::default();
    viewer.playback.play();
    let (asked, shown) = play_round(&mut viewer, &mut r, &inputs, 2);
    let unorm = |p| (sample(p) / 65535.0) as f32;
    let corners: Vec<f32> = (0..5).map(|t| unorm(t * 6)).collect();
    assert_eq!(asked[0].len(), 5, "{:?}", asked[0]);
    assert!(asked[0].iter().all(|key| key.2 == Level::Full));
    assert_eq!(shown[0], corners);
    assert_eq!(asked[1], [], "none built the second time round");
    assert_eq!(shown[1], corners, "each the timepoint it is of");
    let stats = kept(&viewer).stats();
    assert_eq!((stats.kept, stats.hits, stats.misses), (5, 5, 5));
    assert_eq!((stats.evicted, stats.declined), (0, 0));
    assert!(r.held.is_none() && r.sliced.is_none());

    // Stopped, a scrub back over them builds nothing either.
    viewer.playback.playing = false;
    let (asked, _) = play_round(&mut viewer, &mut r, &inputs, 1);
    assert_eq!(asked[0], []);
    // One look a timepoint: not one a sync.
    let stats = kept(&viewer).stats();
    assert_eq!((stats.hits, stats.misses), (10, 5));
    // No build under way at any timepoint found, and none to spare: no pass
    // round the stack for the next timepoint lacking.
    assert_eq!(kept(&viewer).walks(), 0);
}

/// A volume given back for the 2D view's textures comes back from the
/// volumes kept, with no build, into new textures: handed over a share a
/// sync, as a new volume built is.
#[test]
fn a_volume_given_back_comes_back_from_the_volumes_kept_a_share_a_sync() {
    let (mut viewer, mut r) = shown_in_2d(NO_ROOM_BESIDE);
    let mut inputs = FrameInputs::default();
    viewer.view_mode = ViewMode::Volume;
    sync_until_built(&mut viewer, &mut r, &inputs);
    r.image_results
        .push_back(Poll::Ready(Err("out of memory".into())));
    viewer.view_mode = ViewMode::Movie;
    viewer.sync(&mut r, &inputs);
    assert!(!viewer.volume_built(), "given back");
    r.take();

    viewer.view_mode = ViewMode::Volume;
    inputs.volume.upload_bytes = 1 << 10;
    let calls = sync_until_built(&mut viewer, &mut r, &inputs);
    let shares = shares(&calls);
    assert!(shares.len() > 2, "a share a sync: {shares:?}");
    assert_eq!(
        shares.iter().map(|&(bytes, _)| bytes).sum::<u64>(),
        whole_volume()
    );
    assert_eq!(shares.last().map(|&(_, done)| done), Some(true));
    let stats = kept(&viewer).stats();
    assert_eq!((stats.hits, stats.misses), (1, 1), "built once");
}

/// A movie whose full volumes cannot keep up with the clock (here it moves
/// on at every sync a build is under way, or the volume of the timepoint on
/// show is up), of a stack fast enough to
/// read that no preview is planned: the build under way is finished first,
/// with threads as without, shown as the timepoint it is of, and kept. Asked
/// for afresh at every step, none landed with threads, and the view stayed
/// on the volume it entered with while the movie played. Each finished is
/// kept, so the timepoints a round leaves unbuilt are the next round's to
/// build, and none is built twice.
#[test]
fn playback_without_previews_whose_builds_lag_shows_each_build_it_finishes() {
    let mut viewer = opened_as(SampleType::U16, 1, 3, 6);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    // A full volume many syncs long without threads.
    inputs.volume.build_units = 1;
    sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built() && !v.volume_building()
    });
    r.take();
    viewer.playback.play();
    let (mut built, mut found) = (vec![0], Vec::new());
    let deadline = Instant::now() + Duration::from_secs(30);
    // Until every timepoint has been built, and kept, and found once since.
    let all = |found: &[u32]| (0..6).all(|t| found.contains(&t));
    while kept(&viewer).stats().kept < 6 || !all(&found) {
        let volume = &viewer.residency.volume;
        let on_show = volume.built_frame == Some(viewer.document().unwrap().frame());
        if volume.requested.is_some() || on_show {
            let mut doc = viewer.document_mut().unwrap();
            let next = (doc.frame() + 1) % 6;
            doc.set_frame(next);
        }
        let hits = kept(&viewer).stats().hits;
        viewer.sync(&mut r, &inputs);
        for (dims, corner) in volumes(&r.take()) {
            let t = viewer.residency.volume.built_frame.expect("up") as u32;
            assert_eq!(dims, (W, H, 3));
            assert_eq!(corner, unorm(t * 3), "shown as the timepoint it is of");
            match kept(&viewer).stats().hits > hits {
                true => found.push(t),
                false => {
                    assert!(!built.contains(&t), "built twice: {built:?} {t}");
                    built.push(t);
                }
            }
        }
        assert!(Instant::now() < deadline, "{built:?} {found:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(built.len() > 1, "built while playing: {built:?}");
}

/// The volumes kept stay within their account of the memory budget: past
/// it, the least recently shown goes, where nothing plays. While a movie
/// plays, only what there is room for is kept, and the next time round
/// finds every one of those.
#[test]
fn the_volumes_kept_stay_within_their_account() {
    let mut viewer = opened_as(SampleType::U16, 2, 3, 6);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let inputs = FrameInputs::default();
    sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    let (_, one) = kept(&viewer).account().expect("one kept");
    // Room for two and a half.
    viewer.set_memory_budget(one * 5 / 2);
    play_round(&mut viewer, &mut r, &inputs, 1);
    let (limit, used) = kept(&viewer).account().unwrap();
    assert!(used <= limit, "{used} of {limit}");
    assert_eq!(kept(&viewer).times(), [4, 5], "the most recently shown");
    let report = viewer.memory_budget().report();
    let charged: u64 = report.iter().map(|a| a.used).sum();
    assert!(charged <= one * 5 / 2, "{report:?}");

    viewer.playback.play();
    let (asked, _) = play_round(&mut viewer, &mut r, &inputs, 2);
    assert_eq!(asked[0].len(), 4, "0 to 3 built: {:?}", asked[0]);
    assert_eq!(kept(&viewer).times(), [4, 5], "nothing let go of for them");
    assert_eq!(asked[1].len(), 4, "4 and 5 found: {:?}", asked[1]);
    let (limit, used) = kept(&viewer).account().unwrap();
    assert!(used <= limit);
}

/// Another channel layout, its volumes of another shape, lets go of every
/// volume kept of the one before, and closes the account; the volumes of
/// the new one are kept from then.
#[test]
fn a_layout_change_lets_go_of_the_volumes_kept() {
    let mut viewer = opened_as(SampleType::U16, 2, 3, 2);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let inputs = FrameInputs::default();
    play_round(&mut viewer, &mut r, &inputs, 1);
    assert_eq!(kept(&viewer).times(), [0, 1]);
    let generation = viewer.residency.volume.generation;

    // Two slices of three timepoints, where there were three of two.
    viewer.set_dimension_order(2, 2, 3);
    viewer.sync(&mut r, &inputs);
    assert_ne!(viewer.residency.volume.generation, generation);
    assert_eq!(kept(&viewer).stats().evicted, 2);
    let before = viewer.memory_budget().report();
    assert!(
        before.iter().all(|a| a.name != "kept volumes"),
        "{before:?}"
    );
    sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built() && !v.volume_building()
    });
    assert_eq!(kept(&viewer).times().len(), 1, "of the new layout");
}

/// A generation planned again (here as an upload out of memory, or a lower
/// VRAM limit, would plan it) lets go of the volumes kept of the one
/// before at the next sync: they are of another size.
#[test]
fn a_volume_planned_again_lets_go_of_the_volumes_kept() {
    let mut viewer = opened_as(SampleType::U16, 1, 3, 3);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let inputs = FrameInputs::default();
    play_round(&mut viewer, &mut r, &inputs, 1);
    assert_eq!(kept(&viewer).times().len(), 3);
    viewer.residency.volume.rebuild();
    viewer.sync(&mut r, &inputs);
    assert!(
        kept(&viewer).times().len() <= 1,
        "{:?}",
        kept(&viewer).times()
    );
    assert_eq!(kept(&viewer).stats().evicted, 3);
}

/// A preview, the coarse volume shown while the full one builds, is never
/// kept: only the full volume that follows it.
#[test]
fn previews_are_not_kept() {
    let mut viewer = opened_as(SampleType::U16, 1, 16, 2);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.preview_from = 0;
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built() && !v.volume_building()
    });
    let shapes: Vec<_> = volumes(&calls).into_iter().map(|(d, _)| d).collect();
    assert_eq!(shapes, [(W, H, 2), (W, H, 16)], "a preview, then whole");
    let stats = kept(&viewer).stats();
    assert_eq!((stats.kept, stats.declined), (1, 0));
    assert_eq!(kept(&viewer).times(), [0]);

    // Back on it, from another timepoint: whole at once, no preview first.
    viewer.document_mut().unwrap().set_frame(1);
    sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built() && !v.volume_building()
    });
    viewer.document_mut().unwrap().set_frame(0);
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built() && !v.volume_building()
    });
    let shapes: Vec<_> = volumes(&calls).into_iter().map(|(d, _)| d).collect();
    assert_eq!(shapes, [(W, H, 16)]);
}

/// Every timepoint kept, then the GPU refuses the volume up late (WebGPU),
/// out of memory: rebuilt at no more than half its size, a new generation.
/// A timepoint kept at the old size is not handed over again: it is built
/// anew, and no volume of the old plan is found.
#[test]
fn a_volume_refused_late_lets_go_of_the_volumes_kept_of_the_plan_before() {
    let mut viewer = opened_as(SampleType::U16, 1, 3, 3);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder {
        memory: Some(4 << 30),
        ..Recorder::default()
    };
    let inputs = FrameInputs::default();
    play_round(&mut viewer, &mut r, &inputs, 1);
    assert_eq!(kept(&viewer).times().len(), 3);
    let generation = viewer.residency.volume.generation;
    let hits = kept(&viewer).stats().hits;
    r.late = Some((VolumeUploadError::OutOfMemory("no room".into()), 512 * MB));
    viewer.sync(&mut r, &inputs);
    assert_ne!(viewer.residency.volume.generation, generation);
    assert_eq!(viewer.residency.volume.budget_cap, Some(256 * MB));
    for t in [0, 1] {
        viewer.document_mut().unwrap().set_frame(t);
        sync_until(&mut viewer, &mut r, &inputs, |v, _| {
            v.volume_built() && !v.volume_building() && v.residency.volume.built_frame == Some(t)
        });
    }
    assert_eq!(
        kept(&viewer).stats().hits,
        hits,
        "a volume of the old plan reused"
    );
    assert!(kept(&viewer).times().len() <= 3);
}

/// The full build of a timepoint asked for while a movie played, then the
/// timepoint left for the one whose volume is up, and its build finished by
/// the thread and kept meanwhile: back on it, it comes whole at once from
/// the volumes kept, with no preview first. The look that missed it before
/// is not taken for an answer.
#[cfg(feature = "threads")]
#[test]
fn a_timepoint_kept_while_left_comes_back_whole_with_no_preview() {
    let mut viewer = opened_as(SampleType::U16, 1, 16, 3);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let mut inputs = FrameInputs::default();
    inputs.volume.preview_from = 0;
    sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built() && !v.volume_building() && !v.volume_preview()
    });
    viewer.playback.play();
    viewer.document_mut().unwrap().set_frame(1);
    viewer.sync(&mut r, &inputs);
    let requested = viewer.residency.volume.requested;
    assert_eq!(requested.map(|k| (k.1, k.2)), Some((1, Level::Full)));
    viewer.playback.playing = false;
    viewer.document_mut().unwrap().set_frame(0);
    viewer.sync(&mut r, &inputs);
    let deadline = Instant::now() + Duration::from_secs(10);
    while !kept(&viewer).times().contains(&1) {
        assert!(
            Instant::now() < deadline,
            "the thread finishes it and keeps it"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    r.take();
    viewer.document_mut().unwrap().set_frame(1);
    let calls = sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built() && !v.volume_building() && !v.volume_preview()
    });
    let shapes: Vec<_> = volumes(&calls).into_iter().map(|(d, _)| d).collect();
    let stats = kept(&viewer).stats();
    assert_eq!(shapes, [(W, H, 16)], "{stats:?}");
}

/// A volume given back for the 2D view's textures, then a VRAM limit set in
/// the 2D view that leaves the plan as it was: the generation stands, and
/// back in 3D the volume kept is found, not built again.
#[test]
fn a_vram_limit_that_leaves_the_plan_as_it_was_keeps_the_volumes_kept() {
    let (mut viewer, mut r) = shown_in_2d(4 << 30);
    let inputs = FrameInputs::default();
    viewer.view_mode = ViewMode::Volume;
    sync_until_built(&mut viewer, &mut r, &inputs);
    let reduction = viewer.residency.volume.planned.unwrap().reduction;
    viewer.view_mode = ViewMode::Movie;
    viewer.sync(&mut r, &inputs);
    // As `size_image` leaves it when the GPU refuses the 2D textures beside
    // the volume.
    {
        use scivis_render::VolumeRenderer as _;
        r.release_volume();
    }
    viewer.residency.volume.volume_given_back();
    assert!(!viewer.volume_built(), "given back");
    let generation = viewer.residency.volume.generation;
    viewer.vram_share = VramShare::Percent75;
    viewer.sync(&mut r, &inputs);
    assert_eq!(viewer.residency.volume.generation, generation);
    viewer.view_mode = ViewMode::Volume;
    sync_until_built(&mut viewer, &mut r, &inputs);
    let after = viewer.residency.volume.planned.unwrap().reduction;
    assert_eq!(after.dims, reduction.dims, "the plan stands");
    let stats = kept(&viewer).stats();
    assert_eq!((stats.hits, stats.evicted), (1, 0), "{stats:?}");
}

/// A 4D stack of `frames` timepoints of `slices` LZW planes of 256 x 256 of
/// noise: its volumes take long enough to build for a test to act while one
/// is under way.
#[cfg(feature = "threads")]
fn slow_to_build(slices: u32, frames: u32) -> Viewer {
    const SIDE: u32 = 256;
    let opts = WriterOptions::new(SIDE, SIDE, SampleType::U16)
        .compression(Compression::Lzw)
        .metadata(StackMetaWrite::new(1, slices as usize));
    let mut w = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    for p in 0..slices * frames {
        let plane: Vec<u16> = (0..SIDE * SIDE)
            .map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(p) >> 16) as u16)
            .collect();
        w.write_frame_u16(&plane).unwrap();
    }
    let mut viewer = Viewer::new();
    let bytes = w.finish().unwrap().into_inner();
    viewer.load_bytes(bytes, "slow.tif".into()).unwrap();
    viewer
}

/// With threads: a movie plays, the volumes kept have room for no more, and
/// a full build asked for at a miss is under way when the clock lands on a
/// timepoint kept. That build is stopped where nothing would take it: the
/// movie asks for another timepoint's build before it is back on its own.
/// Run to its end, it was a build's time and a volume's memory for
/// nothing, at every such step. It goes on where its timepoint is the next
/// the movie lacks, which takes it when it is on show, and where the
/// volumes kept have room for it, which keep it.
#[cfg(feature = "threads")]
#[test]
fn a_build_nothing_would_take_or_keep_stops_when_a_kept_volume_lands() {
    let mut viewer = slow_to_build(16, 4);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let inputs = FrameInputs::default();
    let up = |t: usize| {
        move |v: &Viewer, _: &[Call]| {
            v.residency.volume.built_frame == Some(t) && v.volume_built() && !v.volume_building()
        }
    };
    sync_until(&mut viewer, &mut r, &inputs, up(0));
    let (_, one) = kept(&viewer).account().expect("one kept");
    // Room for two.
    viewer.set_memory_budget(one * 5 / 2);
    viewer.document_mut().unwrap().set_frame(1);
    sync_until(&mut viewer, &mut r, &inputs, up(1));
    assert_eq!(kept(&viewer).times(), [0, 1]);
    let idle = |viewer: &Viewer| {
        let deadline = Instant::now() + Duration::from_secs(30);
        let builder = || viewer.document().unwrap().services.volume_builder.as_ref();
        while builder().is_some_and(|b| b.busy()) {
            assert!(Instant::now() < deadline, "the builder never stopped");
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    // Ask for the build of `miss`, then land on `hit`, kept, while it is
    // under way, and wait for the builder.
    let step = |viewer: &mut Viewer, r: &mut Recorder, miss: usize, hit: usize| {
        viewer.document_mut().unwrap().set_frame(miss);
        viewer.sync(r, &inputs);
        let asked = viewer.residency.volume.requested;
        assert_eq!(
            asked.map(|k| (k.1, k.2)),
            Some((miss, Level::Full)),
            "a miss"
        );
        viewer.document_mut().unwrap().set_frame(hit);
        viewer.sync(r, &inputs);
        assert_eq!(viewer.residency.volume.built_frame, Some(hit), "found");
        idle(viewer);
    };

    viewer.playback.play();
    // Played on from 0, the movie asks for 2's build before 3 is back.
    let declined = kept(&viewer).stats().declined;
    let walks = kept(&viewer).walks();
    step(&mut viewer, &mut r, 3, 0);
    let stats = kept(&viewer).stats();
    assert_eq!(stats.declined, declined, "stopped: {stats:?}");
    // No room: the next timepoint lacking is looked for, once.
    assert_eq!(kept(&viewer).walks(), walks + 1);

    // Played on from 1, 2 is the next it asks for: finished, not kept, and
    // taken when 2 is on show, in the first sync there.
    step(&mut viewer, &mut r, 2, 1);
    assert_eq!(kept(&viewer).stats().declined, declined + 1);
    viewer.document_mut().unwrap().set_frame(2);
    viewer.sync(&mut r, &inputs);
    assert_eq!(viewer.residency.volume.built_frame, Some(2), "taken");

    // Room for one more: finished, and kept.
    viewer.set_memory_budget(one * 9 / 2);
    step(&mut viewer, &mut r, 3, 0);
    assert!(
        kept(&viewer).times().contains(&3),
        "{:?}",
        kept(&viewer).times()
    );
    assert_eq!(kept(&viewer).stats().declined, declined + 1);
    // Room decides it: the next lacking is not looked for.
    assert_eq!(kept(&viewer).walks(), walks + 2);
}

/// Timepoints 1 and 3 kept and the build of 0 under way when a movie
/// starts: 1 is found and shown whole, then 2 is built and shown. The build
/// of 0, which nothing will show after 1, is not: the movie never goes back
/// in time. On the interface thread it was finished first and landed after
/// 1, and with previews an older, coarse one replaced the whole volume
/// found. With threads it is finished and kept, or stopped, never shown.
#[test]
fn a_volume_found_while_playing_is_not_followed_by_an_older_one() {
    for preview_from in [u64::MAX, 0] {
        let mut viewer = opened_as(SampleType::U16, 1, 16, 4);
        viewer.view_mode = ViewMode::Volume;
        let mut r = Recorder::default();
        let mut inputs = FrameInputs::default();
        inputs.volume.preview_from = preview_from;
        inputs.volume.build_units = 1;
        for t in [1, 3] {
            viewer.document_mut().unwrap().set_frame(t);
            sync_until(&mut viewer, &mut r, &inputs, |v, _| {
                v.residency.volume.built_frame == Some(t)
                    && !v.volume_preview()
                    && !v.volume_building()
            });
        }
        assert_eq!(kept(&viewer).times(), [1, 3]);
        viewer.document_mut().unwrap().set_frame(0);
        viewer.sync(&mut r, &inputs);
        assert!(viewer.volume_building(), "the build of 0 under way");

        viewer.playback.play();
        let mut shown = Vec::new();
        for t in [1, 2] {
            viewer.document_mut().unwrap().set_frame(t);
            let deadline = Instant::now() + Duration::from_secs(30);
            loop {
                viewer.sync(&mut r, &inputs);
                let volume = &viewer.residency.volume;
                let now = (volume.built_frame, viewer.volume_preview());
                if shown.last() != Some(&now) {
                    shown.push(now);
                }
                if now == (Some(t), false) && !viewer.volume_building() {
                    break;
                }
                assert!(Instant::now() < deadline, "{preview_from}: {shown:?}");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let times: Vec<_> = shown.iter().map(|&(t, _)| t).collect();
        assert!(!times.contains(&Some(0)), "{preview_from}: {shown:?}");
        assert!(times.is_sorted(), "back in time: {preview_from}: {shown:?}");
        assert_eq!(shown[0], (Some(1), false), "found whole: {shown:?}");
    }
}

/// Out of the 3D view the volumes kept give way to the decoded planes: the
/// 2D view's plane cache has the limit it had before 3D was entered, and
/// the volumes keep what fits beside it, found when 3D is back.
#[test]
fn back_in_2d_the_planes_have_the_room_they_had_before_3d() {
    use crate::planecache::PLANE_CACHE_BYTES;
    let mut viewer = opened_compressed(1, 3, 4);
    let mut r = Recorder::default();
    let inputs = FrameInputs::default();
    for t in [0, 1, 0] {
        show_frame(&mut viewer, &mut r, t);
    }
    let (_, planes) = account(&viewer, "decoded planes").expect("a plane kept");
    assert_eq!(planes, PLANE_CACHE_BYTES);

    viewer.view_mode = ViewMode::Volume;
    sync_until(&mut viewer, &mut r, &inputs, uploaded_a_volume);
    let (_, one) = kept(&viewer).account().expect("one kept");
    // The planes' share and two volumes and a half: in 3D, three volumes,
    // their claim of four against the planes' share; in 2D, two.
    viewer.set_memory_budget(PLANE_CACHE_BYTES + one * 5 / 2);
    play_round(&mut viewer, &mut r, &inputs, 1);
    assert_eq!(
        kept(&viewer).times(),
        [1, 2, 3],
        "{:?}",
        viewer.memory_budget()
    );
    let (_, cut) = account(&viewer, "decoded planes").unwrap();
    assert!(cut < PLANE_CACHE_BYTES, "{cut}");

    viewer.view_mode = ViewMode::Movie;
    show_frame(&mut viewer, &mut r, 1);
    let (_, planes) = account(&viewer, "decoded planes").unwrap();
    assert_eq!(planes, PLANE_CACHE_BYTES, "{:?}", viewer.memory_budget());
    assert_eq!(kept(&viewer).times(), [2, 3], "the most recently shown");
    assert!(all_within(&viewer), "{:?}", viewer.memory_budget());

    viewer.view_mode = ViewMode::Volume;
    viewer.document_mut().unwrap().set_frame(2);
    let hits = kept(&viewer).stats().hits;
    sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.residency.volume.built_frame == Some(2) && !v.volume_building()
    });
    assert_eq!(kept(&viewer).stats().hits, hits + 1, "found");
}

// ---------------------------------------------------------- the plane cache

/// A viewer with an LZW-compressed stack of [`stack_of`]'s open: its planes
/// are decoded to be shown, so a frame left keeps them in the plane cache.
fn opened_compressed(channels: u32, slices: u32, frames: u32) -> Viewer {
    let mut viewer = Viewer::new();
    let bytes = compressed_stack_of(SampleType::U16, channels, slices, frames, Compression::Lzw);
    viewer.load_bytes(bytes, "lzw.tif".into()).unwrap();
    viewer
}

/// Show frame `t` and say what was uploaded.
fn show_frame(viewer: &mut Viewer, r: &mut Recorder, t: usize) -> Vec<(usize, f64)> {
    viewer.document_mut().unwrap().set_frame(t);
    viewer.sync(r, &FrameInputs::default());
    uploads(&r.take())
}

/// The plane cache of `viewer`'s document.
fn plane_cache(viewer: &Viewer) -> &crate::planecache::PlaneCache {
    &viewer.document().unwrap().services.planes
}

/// Scrubbing from a frame of a compressed stack to another and back decodes
/// the first once: its planes were kept when it was left, and are uploaded
/// from there. Each was decoded again every time it was shown. Nothing is
/// looked up on a sync that shows the frame it showed.
#[test]
fn going_back_to_a_frame_decodes_it_once() {
    let mut viewer = opened_compressed(2, 1, 3);
    let mut r = Recorder::default();
    let a = [(0, sample(0)), (1, sample(1))];
    let b = [(0, sample(2)), (1, sample(3))];
    assert_eq!(show_frame(&mut viewer, &mut r, 0), a);
    assert_eq!(viewer.residency.decode.decoded, 2);
    assert_eq!(show_frame(&mut viewer, &mut r, 1), b);
    assert_eq!(viewer.residency.decode.decoded, 4);
    assert_eq!(show_frame(&mut viewer, &mut r, 0), a, "the frame asked for");
    assert_eq!(viewer.residency.decode.decoded, 4, "A decoded once");
    assert_eq!(show_frame(&mut viewer, &mut r, 1), b);
    assert_eq!(viewer.residency.decode.decoded, 4, "and B");

    let looked = |v: &Viewer| {
        let stats = plane_cache(v).stats();
        stats.hits + stats.misses
    };
    let before = looked(&viewer);
    viewer.sync(&mut r, &FrameInputs::default());
    assert!(uploads(&r.take()).is_empty());
    assert_eq!(looked(&viewer), before, "nothing looked up");
}

/// In the 3D view of a 4D stack, with the histograms open, from a timepoint
/// to another and back: the way back decodes nothing for its histograms,
/// which are binned from the planes kept and are the first visit's. The
/// view decoded the planes again every time.
#[test]
fn going_back_to_a_timepoint_in_3d_decodes_nothing_for_its_histograms() {
    let mut viewer = opened_compressed(2, 3, 2);
    viewer.view_mode = ViewMode::Volume;
    let mut r = Recorder::default();
    let inputs = FrameInputs {
        histograms: true,
        ..FrameInputs::default()
    };
    let bins = |v: &Viewer| -> Vec<(usize, f32, f32, u64)> {
        let doc = v.document().unwrap();
        let shown = doc.histograms().shown(doc);
        shown
            .iter()
            .map(|h| (h.channel, h.lo, h.hi, h.counted))
            .collect()
    };
    let at = |viewer: &mut Viewer, r: &mut Recorder, t: usize| {
        viewer.document_mut().unwrap().set_frame(t);
        let version = viewer.document().unwrap().histograms().version();
        sync_until(viewer, r, &inputs, |v, _| {
            v.document().unwrap().histograms().version() > version && !v.volume_building()
        });
    };
    sync_until(&mut viewer, &mut r, &inputs, |v, _| {
        v.volume_built()
            && !v
                .document()
                .unwrap()
                .histograms()
                .shown(v.document().unwrap())
                .is_empty()
    });
    let first = bins(&viewer);
    assert_eq!(first.len(), 2, "both channels binned");
    let decoded = viewer.residency.decode.decoded;
    assert_eq!(decoded, 2, "the two planes of the slice shown");

    at(&mut viewer, &mut r, 1);
    assert_eq!(viewer.residency.decode.decoded, decoded + 2, "t' decoded");
    at(&mut viewer, &mut r, 0);
    assert_eq!(
        viewer.residency.decode.decoded,
        decoded + 2,
        "the way back decodes nothing"
    );
    assert_eq!(bins(&viewer), first);
}

/// Whether the accounts of `viewer`'s budget are all within their limits.
fn all_within(viewer: &Viewer) -> bool {
    let report = viewer.memory_budget().report();
    report.iter().all(|a| a.used <= a.limit)
}

/// What the budget's account `name` holds, and may.
fn account(viewer: &Viewer, name: &str) -> Option<(u64, u64)> {
    let report = viewer.memory_budget().report();
    let line = report.iter().find(|a| a.name == name)?;
    Some((line.used, line.limit))
}

/// Wait for the window worker, if there is one, to have built what it was
/// asked for, and sync once more: what it did on its own thread meanwhile
/// (its bands' account opened, cutting the plane cache's) is then honoured.
fn settle_bands(viewer: &mut Viewer, r: &mut Recorder, inputs: &FrameInputs) {
    let deadline = Instant::now() + Duration::from_secs(30);
    let busy = |v: &Viewer| {
        let worker = v.document().unwrap().services.window_worker.as_ref();
        worker.is_some_and(|w| w.busy())
    };
    while busy(viewer) {
        assert!(
            Instant::now() < deadline,
            "the window worker never finished"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    viewer.sync(r, inputs);
    r.take();
}

/// The plane cache and the band caches stay within the accounts the budget
/// gives them, whatever is scrubbed to and panned over, the frame fitting
/// its textures (decoded whole, its planes kept) or not (decoded in bands):
/// all of them, after every step.
///
/// The plane cache's account is a leftover one, of what the bands' shares
/// leave. At a total the bands' shares come to more than, it has nothing
/// once they open theirs, and they are cut among themselves; at one just
/// past the window worker's, they have all of theirs, and it the rest (the
/// interface thread here builds no window, and opens no account). Filled
/// while its
/// account was the only one, it is cut when the bands open theirs, and
/// honours the cut at the next sync: a view working in bands does not use
/// it, and it stayed over its account until a frame was next decoded whole.
/// The window worker opens its account on its own thread, whenever it first
/// keeps a band (and again after a lower VRAM limit has it started afresh),
/// so the accounts are looked at once it is done, after the sync after.
#[test]
fn the_plane_and_band_caches_stay_within_their_accounts() {
    use crate::bandcache::MAX_CACHE_BYTES;
    const ROOM: u64 = 24 << 10;
    for total in [ROOM, MAX_CACHE_BYTES + ROOM / 2] {
        let mut viewer = opened_compressed(2, 1, 12);
        viewer.set_memory_budget(total);
        // Room for the whole frame at the highest VRAM limit, and for a
        // window of it at the lowest.
        let mut r = Recorder {
            memory: Some(2400),
            ..Default::default()
        };
        let mut inputs = FrameInputs::default();

        // Every frame shown whole: the plane cache's is the one account.
        for t in 0..12 {
            show_frame(&mut viewer, &mut r, t);
        }
        let alone = plane_cache(&viewer).len();
        assert!(alone >= 12, "{total}: planes kept: {alone}");
        assert!(all_within(&viewer), "{total}: every frame shown whole");
        // Shown in bands: the bands' accounts open, and the plane cache's
        // comes down.
        viewer.vram_share = VramShare::Percent25;
        sync_until(&mut viewer, &mut r, &inputs, |v, _| {
            v.over_texture_limit() && v.resident_window().is_some()
        });
        settle_bands(&mut viewer, &mut r, &inputs);
        assert!(all_within(&viewer), "{total}: {:?}", viewer.memory_budget());
        let cut = plane_cache(&viewer).len();
        assert!(cut < alone, "{total}: planes kept: {alone}, then {cut}");

        // A small generator, the same run every time.
        let mut seed = 0x2545_f491_u32;
        let mut next = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % n
        };
        let (mut banded, mut kept) = (false, false);
        for step in 0..300 {
            match next(4) {
                0 | 1 => {
                    let t = next(12) as usize;
                    viewer.document_mut().unwrap().set_frame(t);
                }
                2 => {
                    let scale = [1.0, 0.5, 0.25][next(3) as usize];
                    let at = |n: u32| (n as f32 / 8.0) * (1.0 - scale);
                    inputs.image.uv_scale = [scale; 2];
                    inputs.image.uv_offset = [at(next(9)), at(next(9))];
                }
                _ => {
                    // The frame fits its textures, or is shown a window of
                    // it at a time.
                    viewer.vram_share = match next(2) {
                        0 => VramShare::Percent25,
                        _ => VramShare::Percent95,
                    };
                }
            }
            sync_until(&mut viewer, &mut r, &inputs, |v, _| {
                v.resident_window().is_some()
            });
            settle_bands(&mut viewer, &mut r, &inputs);
            assert!(
                all_within(&viewer),
                "{total}, step {step}: {:?}",
                viewer.memory_budget()
            );
            let used = |name| account(&viewer, name).is_some_and(|(used, _)| used > 0);
            banded |= used("decoded bands");
            kept |= used("decoded planes");
        }
        assert!(banded, "{total}: bands kept");
        assert!(kept || total == ROOM, "{total}: planes kept beside them");
    }
}

/// Bands kept by the window worker before the plane cache keeps a plane,
/// then whole frames shown: the plane cache's account, opened then, takes
/// only what the bands' shares leave, and cuts none of them, so the
/// worker's bands, which no window asks anything of while frames are shown
/// whole, are not left over a limit cut under them. It cut theirs, and the
/// worker's bands stayed over it until their next window, which never came.
#[test]
fn bands_kept_before_any_plane_are_not_cut_by_the_planes() {
    use crate::bandcache::{IDLE_CACHE_BYTES, MAX_CACHE_BYTES};
    for total in [24 << 10, MAX_CACHE_BYTES + IDLE_CACHE_BYTES + (12 << 10)] {
        let mut viewer = opened_compressed(2, 1, 12);
        viewer.set_memory_budget(total);
        let mut r = Recorder {
            memory: Some(2400),
            ..Default::default()
        };
        let mut inputs = FrameInputs::default();
        viewer.vram_share = VramShare::Percent25;
        for t in 0..12 {
            viewer.document_mut().unwrap().set_frame(t);
            for (scale, at) in [(1.0f32, 0.0f32), (0.5, 0.25), (0.25, 0.5)] {
                inputs.image.uv_scale = [scale; 2];
                inputs.image.uv_offset = [at; 2];
                sync_until(&mut viewer, &mut r, &inputs, |v, _| {
                    v.over_texture_limit() && v.resident_window().is_some()
                });
                settle_bands(&mut viewer, &mut r, &inputs);
            }
        }
        assert_eq!(account(&viewer, "decoded planes"), None, "{total}");
        // The interface thread's, and the worker's.
        let bands = |v: &Viewer| -> Vec<u64> {
            let report = v.memory_budget().report();
            let bands = report.iter().filter(|a| a.name == "decoded bands");
            bands.map(|a| a.used).collect()
        };
        let before = bands(&viewer);
        assert!(before.iter().sum::<u64>() > 0, "{total}: bands kept");

        inputs.image.uv_scale = [1.0; 2];
        inputs.image.uv_offset = [0.0; 2];
        viewer.vram_share = VramShare::Percent95;
        for t in 0..12 {
            viewer.document_mut().unwrap().set_frame(t);
            sync_until(&mut viewer, &mut r, &inputs, |v, _| !v.over_texture_limit());
            assert!(
                all_within(&viewer),
                "{total}, frame {t}: {:?}",
                viewer.memory_budget()
            );
        }
        let report = viewer.memory_budget().report();
        let used: u64 = report.iter().map(|a| a.used).sum();
        assert!(used <= total, "{used} of {total}: {report:?}");
        assert_eq!(bands(&viewer), before, "{total}: the bands as they were");
        assert!(account(&viewer, "decoded planes").is_some(), "{total}");
    }
}

/// A total lowered under bands the window worker keeps, while no window is
/// asked of it, is honoured at the next sync: the worker's bands are held
/// to their account without waiting for its next window.
#[test]
fn the_window_workers_bands_honour_a_lower_total_at_the_next_sync() {
    let mut viewer = opened_compressed(2, 1, 12);
    viewer.set_memory_budget(64 << 10);
    let mut r = Recorder {
        memory: Some(2400),
        ..Default::default()
    };
    let mut inputs = FrameInputs::default();
    viewer.vram_share = VramShare::Percent25;
    for t in 0..12 {
        viewer.document_mut().unwrap().set_frame(t);
        for (scale, at) in [(1.0f32, 0.0f32), (0.5, 0.25), (0.25, 0.5)] {
            inputs.image.uv_scale = [scale; 2];
            inputs.image.uv_offset = [at; 2];
            sync_until(&mut viewer, &mut r, &inputs, |v, _| {
                v.over_texture_limit() && v.resident_window().is_some()
            });
            settle_bands(&mut viewer, &mut r, &inputs);
        }
    }
    let before = viewer.memory_budget().report();
    let held: u64 = before.iter().map(|a| a.used).sum();
    assert!(held > 16 << 10, "bands kept: {before:?}");
    viewer.set_memory_budget(8 << 10);
    assert!(!all_within(&viewer), "over the new total");
    viewer.sync(&mut r, &inputs);
    assert!(all_within(&viewer), "{:?}", viewer.memory_budget());
}

/// While a movie plays with its decode taking more than half the frame
/// interval, a frame left keeps its planes only in exchange for planes the
/// cache lets go of: until its account is full, nothing is kept, and the
/// view decodes into its own buffers again, as before there was a cache.
/// With the time to spare, or paused, it keeps them. (A rate of a million
/// frames a second leaves no decode the time; one frame in ten seconds
/// leaves these tiny frames all of it, however loaded the machine.)
#[test]
fn a_movie_short_of_time_keeps_planes_only_in_exchange() {
    let mut viewer = opened_compressed(2, 1, 6);
    let mut r = Recorder::default();
    // On this thread: the decode latched across cores, as playback that
    // fell behind left it.
    viewer.decode_parallel = true;
    viewer.playback.playing = true;
    viewer.playback.set_fps(1e6);
    for t in 0..6 {
        show_frame(&mut viewer, &mut r, t);
    }
    let stats = plane_cache(&viewer).stats();
    assert_eq!((stats.kept, stats.declined), (0, 10), "{stats:?}");
    assert_eq!(plane_cache(&viewer).len(), 0);
    assert!(viewer.residency.decode_took.is_some(), "timed");

    // Full, a plane left is kept for the one let go of, whose buffer the
    // next decode takes.
    viewer.set_memory_budget(4 * (W * H * 2) as u64);
    viewer.playback.set_fps(0.1);
    for t in 0..3 {
        show_frame(&mut viewer, &mut r, t);
    }
    assert_eq!(plane_cache(&viewer).len(), 4, "the account full");
    viewer.playback.set_fps(1e6);
    let kept = plane_cache(&viewer).stats().kept;
    for t in 3..6 {
        assert_eq!(
            show_frame(&mut viewer, &mut r, t),
            [(0, sample(2 * t as u32)), (1, sample(2 * t as u32 + 1))]
        );
    }
    assert_eq!(plane_cache(&viewer).stats().kept, kept + 6, "in exchange");
    assert_eq!(plane_cache(&viewer).len(), 4);

    // Paused, it is kept however long the decode took.
    viewer.playback.playing = false;
    viewer.set_memory_budget(u64::MAX);
    show_frame(&mut viewer, &mut r, 0);
    assert_eq!(plane_cache(&viewer).len(), 6);
}

/// Where a decode's time is not known (a browser has no clock), a movie
/// behind its rate by more than 5%, as the smoothed demand says, keeps
/// planes only in exchange; one keeping up keeps them.
#[test]
fn untimed_the_pace_goes_by_the_demand() {
    use crate::planecache::{Keeping, Pace};
    let interval = Some(Duration::from_millis(33));
    let pace = |demand| Pace { interval, demand };
    assert_eq!(pace(1.0).keeping(None), Keeping::Always);
    assert_eq!(pace(1.2).keeping(None), Keeping::InExchange);
    // Timed, the decode says, whatever the demand.
    let took = Some(Duration::from_millis(10));
    assert_eq!(pace(1.2).keeping(took), Keeping::Always);
    assert_eq!(
        pace(1.0).keeping(Some(Duration::from_millis(20))),
        Keeping::InExchange
    );
    // Not playing: always.
    let paused = Pace {
        interval: None,
        demand: 3.0,
    };
    assert_eq!(
        paused.keeping(Some(Duration::from_secs(1))),
        Keeping::Always
    );
}

/// After the axes are reassigned, the frame shown is the file's plane its
/// new index says, decoded anew, and the planes kept under the old channel
/// layout are let go of at the first look under the new one. What this pins
/// is that the layout is part of a plane's key: a plane's samples depend
/// only on its IFD, sample plane and kind (and whether it is read as RGB,
/// which only moves with the layout), so a plane found under the old one
/// would be the right samples of its IFD, but it is not looked for. The
/// unit tests (`planecache_tests.rs`) show that no plane kept under one
/// layout is served under another.
#[test]
fn no_plane_of_the_old_axes_is_shown_after_they_are_reassigned() {
    let mut viewer = opened_compressed(2, 1, 3);
    let mut r = Recorder::default();
    for t in 0..3 {
        show_frame(&mut viewer, &mut r, t);
    }
    assert_eq!(plane_cache(&viewer).len(), 4, "frames 0 and 1 kept");
    let decoded = viewer.residency.decode.decoded;

    // One channel, six timepoints: timepoint 1 is the file's plane 1, where
    // it was planes 2 and 3.
    viewer.set_dimension_order(1, 1, 6);
    assert_eq!(show_frame(&mut viewer, &mut r, 1), [(0, sample(1))]);
    assert_eq!(viewer.residency.decode.decoded, decoded + 1, "decoded anew");
    assert_eq!(
        plane_cache(&viewer).len(),
        0,
        "the old axes' planes let go of"
    );
    // And kept under the new ones.
    assert_eq!(show_frame(&mut viewer, &mut r, 2), [(0, sample(2))]);
    assert_eq!(show_frame(&mut viewer, &mut r, 1), [(0, sample(1))]);
    assert_eq!(viewer.residency.decode.decoded, decoded + 2);
}

/// A copy of a frame the view left and came back to is composed from the
/// planes kept, a whole plane at a time, and is the picture a copy that
/// decodes it is.
#[test]
fn a_copy_of_a_frame_kept_is_composed_from_its_planes() {
    let mut viewer = opened_compressed(2, 1, 3);
    let mut r = Recorder::default();
    show_frame(&mut viewer, &mut r, 0);
    let fresh = crate::snapshot::of_frame(viewer.document().unwrap()).expect("composed");
    show_frame(&mut viewer, &mut r, 1);
    viewer.document_mut().unwrap().set_frame(0);
    let hits = plane_cache(&viewer).stats().hits;
    let kept = crate::snapshot::of_frame(viewer.document().unwrap()).expect("composed");
    assert_eq!(plane_cache(&viewer).stats().hits, hits + 2, "both planes");
    assert_eq!((kept.width, kept.height), (fresh.width, fresh.height));
    assert!(kept.rgba == fresh.rgba, "the same picture");
}
