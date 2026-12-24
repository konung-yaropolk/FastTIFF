//! Wide integers and half floats are drawn as floats: one scale for a stack.
//!
//! A channel of 32- or 64-bit integers, or of half floats, is a float channel:
//! its texture holds the file's own values (`R32F` in 2D, a float volume in
//! 3D), and its contrast window, in those values, is applied in the shader.
//! Nothing is rescaled or clamped on the way in, so a value is the same texel
//! in every frame, slice and band, and whatever window is set shows every
//! frame through it: one far brighter than the first is not cut off. Whatever
//! reads the picture back (the read-ahead, the windows of a frame too large
//! for one texture, the 3D volume, the copy, a plugin's `u16` read) reads it
//! on that one scale.
//!
//! These replaced a 16-bit texture per wide-integer channel, rescaled from
//! one range, which held every value past that range at its end.

use crate::batch_oracle_tests::VIEW;
use crate::document::{Document, Window};
use crate::frame::FrameInputs;
use crate::histogram::{Binning, BINS};
use crate::plugins::{describe_view, StackHost};
use crate::prefetch::{build_jobs, decode_owned, Decoded};
use crate::recorder::Recorder;
use crate::units::SampleUnits;
use crate::viewer::{ViewMode, Viewer};
use crate::volume::build_volume;
use crate::worker::CancelToken;
use fast_tiff_lib::{Compression, SampleType, StackMetaWrite, TiffWriter, WriterOptions};
use fasttiff_plugin_api::{HostContextExt, Plane};
use scivis_render::pack::TexelFormat;
use scivis_render::{ChannelKind, VolumeCaps};
use std::io::Cursor;

const W: u32 = 16;
const H: u32 = 8;
const N: usize = (W * H) as usize;

/// A document of `frames`, each `spp` interleaved samples a pixel of `st`, in
/// this machine's byte order.
fn document(st: SampleType, size: (u32, u32), spp: u16, frames: &[Vec<u8>]) -> Document {
    let opts = WriterOptions::new(size.0, size.1, st)
        .samples_per_pixel(spp)
        .rows_per_strip(4)
        .metadata(StackMetaWrite::new(1, 1));
    written(opts, frames)
}

/// A document of `frames`, written as `opts` says.
fn written(opts: WriterOptions, frames: &[Vec<u8>]) -> Document {
    Document::from_bytes(file(opts, frames), "wide.tif".into(), false).expect("open")
}

/// The file of `frames`, written as `opts` says.
fn file(opts: WriterOptions, frames: &[Vec<u8>]) -> Vec<u8> {
    let mut w = TiffWriter::new(Cursor::new(Vec::new()), opts).expect("writer");
    for f in frames {
        w.write_frame_bytes(f).expect("frame");
    }
    w.finish().expect("finish").into_inner()
}

fn i32s(v: impl IntoIterator<Item = i32>) -> Vec<u8> {
    v.into_iter().flat_map(i32::to_ne_bytes).collect()
}

fn u32s(v: impl IntoIterator<Item = u32>) -> Vec<u8> {
    v.into_iter().flat_map(u32::to_ne_bytes).collect()
}

/// Pixel `i` of frame `f` of [`two_spans`].
fn span_value(f: usize, i: usize) -> i32 {
    let top = [1000, 100_000][f];
    match i {
        AT => 1000,
        _ if i == N - 1 => top,
        _ => i as i32 * (top / N as i32),
    }
}

/// Two frames of `i32`: the first spans 0..=1000, the second 0..=100000, and
/// 1000 is pixel [`AT`] of both.
fn two_spans() -> Document {
    Document::from_bytes(two_spans_file(), "wide.tif".into(), false).expect("open")
}

/// The file of [`two_spans`].
fn two_spans_file() -> Vec<u8> {
    let frame = |f: usize| i32s((0..N).map(|i| span_value(f, i)));
    let opts = WriterOptions::new(W, H, SampleType::I32)
        .rows_per_strip(4)
        .metadata(StackMetaWrite::new(1, 1));
    file(opts, &[frame(0), frame(1)])
}

/// A viewer with [`two_spans`] open, in `mode`.
fn two_spans_viewer(mode: ViewMode) -> Viewer {
    let mut viewer = Viewer::new();
    viewer
        .load_bytes(two_spans_file(), "wide.tif".into())
        .expect("open");
    viewer.view_mode = mode;
    viewer
}

/// Show frame `f` of the viewer's stack, its histograms asked for, as a
/// frontend does: syncing for as long as a sync asks for another frame.
fn show(viewer: &mut Viewer, gpu: &mut Recorder, f: usize) {
    viewer.document_mut().expect("open").set_frame(f);
    let inputs = FrameInputs {
        histograms: true,
        ..Default::default()
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while viewer.sync(gpu, &inputs).needs_repaint {
        assert!(
            std::time::Instant::now() < deadline,
            "the sync never settled"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// A pixel of [`two_spans`] holding 1000 in both frames.
const AT: usize = 37;

/// The texture of channel `c` at `frame`, as the view uploads it.
fn texture(doc: &Document, frame: usize, c: usize) -> Decoded {
    let enabled: Vec<bool> = (0..doc.display.channel_count()).map(|i| i == c).collect();
    let jobs = build_jobs(doc, frame, &enabled);
    decode_owned(&doc.tiff, &jobs).expect("decode").remove(0)
}

/// What a texture holds, as numbers.
fn texels(d: &Decoded) -> Vec<f32> {
    match d {
        Decoded::U8(v) => v.iter().map(|&t| f32::from(t)).collect(),
        Decoded::U16(v) => v.iter().map(|&t| f32::from(t)).collect(),
        Decoded::F32(v) => v.clone(),
    }
}

/// Where `texel` of a channel of `units` sits in `window`, `0..=1`: the 2D
/// shader's arithmetic, its floor on the window's span included (one step of
/// an integer texture; next to nothing for a float one, whose values may all
/// lie within a fraction of one).
fn drawn(units: SampleUnits, window: Window, texel: f32) -> f32 {
    let (lo, hi) = units.to_texture(window);
    let floor = match units.kind() {
        ChannelKind::Float => 1e-30,
        _ => 1.0,
    };
    ((texel - lo) / (hi - lo).max(floor)).clamp(0.0, 1.0)
}

/// The picture of channel `c` at `frame`, each pixel's place in the window.
fn picture(doc: &Document, frame: usize, c: usize) -> Vec<f32> {
    let s = doc.display.settings()[c];
    texels(&texture(doc, frame, c))
        .into_iter()
        .map(|t| drawn(s.units, s.window, t))
        .collect()
}

fn near(a: f32, b: f32, tolerance: f32) -> bool {
    (a - b).abs() <= tolerance
}

/// The whole point: 1000 is one texel value, and one level of the picture,
/// whatever else its frame holds. Ranged frame by frame, it was full
/// intensity in the first frame and a hundredth of that in the second.
#[test]
fn a_raw_value_is_the_same_texel_and_level_in_every_frame() {
    let doc = two_spans();
    let s = doc.display.settings()[0];
    assert_eq!(s.kind(), ChannelKind::Float, "a wide integer channel");
    assert_eq!(s.window, Window::new(0.0, 1000.0), "the first frame's span");
    for f in 0..2 {
        let values = texels(&texture(&doc, f, 0));
        let want: Vec<f32> = (0..N).map(|i| span_value(f, i) as f32).collect();
        assert_eq!(values, want, "frame {f}: the texture is the values");
        assert_eq!(picture(&doc, f, 0)[AT], 1.0, "frame {f}");
    }
}

/// Nothing is cut off where it is read: a window widened to a later frame's
/// values shows them, in the 2D view, the read-ahead, the copy of the view
/// and a plugin's read, and the first frame through it too.
#[test]
fn a_later_brighter_frame_is_not_cut_off_once_the_window_is_widened() {
    let mut doc = two_spans();
    let window = Window::new(0.0, 100_000.0);
    doc.display.set_window(0, window);
    for f in 0..2 {
        let got = picture(&doc, f, 0);
        for (i, &level) in got.iter().enumerate() {
            let want = span_value(f, i) as f32 / 100_000.0;
            assert!(near(level, want, 1e-6), "frame {f}, pixel {i}: {level}");
        }
    }

    // The copy of the view, which the exporters are held to.
    doc.set_frame(1);
    let shown = crate::snapshot::of_frame(&doc).expect("compose");
    for i in [0, 3, AT, 64, N - 2, N - 1] {
        let want = span_value(1, i) as f32 / 100_000.0 * 255.0;
        let red = f32::from(shown.rgba[4 * i]);
        assert!(near(red, want, 1.0), "pixel {i}: {red}, expected {want}");
    }

    // A plugin's `u16` read is the same picture.
    let mut host = StackHost::new(&doc, describe_view(&doc, 1, false, VIEW));
    for f in 0..2 {
        let mut got = Vec::new();
        host.read_plane_u16(Plane::new(0, 0, f), &mut got)
            .expect("read");
        let want: Vec<u16> = picture(&doc, f, 0)
            .iter()
            .map(|&t| (t * 65535.0).round() as u16)
            .collect();
        assert_eq!(got, want, "frame {f}");
    }
}

/// The read-ahead decodes what the view would, and folds the range of a
/// channel whose track grows when asked to, every value of it, so the
/// interface thread need not. What it bins of a frame that widens the track
/// is binned over the track as the frame leaves it, which the interface
/// thread then keeps.
#[cfg(feature = "threads")]
#[test]
fn the_read_ahead_is_on_the_channels_scale() {
    let doc = two_spans();
    let worker = crate::prefetch::Prefetcher::new(std::sync::Arc::clone(&doc.tiff))
        .expect("the thread should spawn");
    let rev = doc.display.revision();
    let read_ahead_binned = |frame: usize, fold: bool, binning: Option<Binning>| {
        let mut ranges = [false; scivis_render::MAX_CHANNELS];
        ranges[0] = fold;
        worker.request(
            rev,
            frame,
            build_jobs(&doc, frame, &[true]),
            binning,
            ranges,
        );
        let start = std::time::Instant::now();
        loop {
            if let Some(ahead) = worker.take_matching(rev, frame) {
                break ahead;
            }
            assert!(
                start.elapsed() < std::time::Duration::from_secs(5),
                "the read-ahead never answered"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    let read_ahead = |frame: usize, fold: bool| read_ahead_binned(frame, fold, None);
    let ahead = read_ahead(1, true);
    let want: Vec<f32> = (0..N).map(|i| span_value(1, i) as f32).collect();
    assert_eq!(texels(&ahead.channels[0].data), want);
    assert_eq!(
        ahead.channels[0].range,
        Some(Some(Window::new(0.0, 100_000.0)))
    );
    // Not asked, not folded.
    assert_eq!(read_ahead(0, false).channels[0].range, None);

    // Binned over the track frame 1 leaves, 0..100,000, though asked for
    // under the first frame's, 0..1000: what the interface thread will have
    // once it has widened the track to the range folded with it.
    assert_eq!(
        crate::histogram::shared_track(&doc),
        Window::new(0.0, 1000.0)
    );
    let ahead = read_ahead_binned(1, true, Some(Binning::of(&doc)));
    let hist = &ahead.histograms[0];
    assert_eq!((hist.lo, hist.hi), (0.0, 100_000.0));
    let mut want = vec![0u32; BINS];
    for i in 0..N {
        let t = span_value(1, i) as f32 / 100_000.0 * BINS as f32;
        want[(t as usize).min(BINS - 1)] += 1;
    }
    assert_eq!(hist.bins, want);
    // Not folded, not widened.
    let ahead = read_ahead_binned(1, false, Some(Binning::of(&doc)));
    assert_eq!(
        (ahead.histograms[0].lo, ahead.histograms[0].hi),
        (0.0, 1000.0)
    );
}

/// A frame too large for one texture is drawn from bands, and the bands join:
/// the window is the texture the whole frame would have been, sample for
/// sample, though every band holds values of its own. Ranged band by band,
/// every band ran from black to white.
#[test]
fn the_bands_of_a_window_are_on_one_scale() {
    let h = 4 * 4096;
    let px: Vec<u32> = (0..4 * h).map(|i| 5_000 + i * 11).collect();
    let doc = document(SampleType::U32, (4, h), 1, &[u32s(px.iter().copied())]);
    let (w, h) = doc.dimensions().expect("open");
    assert!(
        crate::bandcache::bands_covering(0..h, crate::bandcache::band_rows(w, 4)).len() >= 2,
        "the test needs several bands"
    );
    let jobs = build_jobs(&doc, 0, &[true]);
    let got = crate::window::assemble(
        &doc.tiff,
        &mut Default::default(),
        1,
        &jobs,
        &crate::roi::Roi::full(w, h),
        0,
        &CancelToken::never(),
        &mut Default::default(),
    )
    .expect("assembled");
    let want: Vec<f32> = px.iter().map(|&v| v as f32).collect();
    assert!(texels(&got[0]) == want, "a band is on a scale of its own");
}

/// The volume of `doc`, at full size, on a GPU with `caps`.
fn volume(doc: &Document, caps: VolumeCaps) -> scivis_render::pack::PackedVolume {
    let plan = crate::sync::plan_volume(doc, caps, 0, (1, 1, 1), crate::volume::Level::Full);
    build_volume(&doc.tiff, &plan, &CancelToken::never())
        .expect("not cancelled")
        .expect("built")
        .packed
}

/// What the volume of one channel holds at pixel `i` of slice `z`.
fn voxel(packed: &scivis_render::pack::PackedVolume, z: usize, i: usize) -> f32 {
    let texel = packed.layout.texel_bytes(0);
    let slice = packed.layout.slice_bytes(0);
    packed
        .layout
        .format
        .decode(&packed.levels[0][0][z * slice + i * texel..][..texel])
}

fn caps(float32: bool) -> VolumeCaps {
    VolumeCaps {
        max_3d_size: 2048,
        unorm16: true,
        float32,
        half_floats: !float32,
    }
}

/// The 3D view's slices are the stack's frames, and one scale holds them
/// all: on a GPU that filters 32-bit floats and on one that stores half
/// floats, a raw value is one voxel value in every slice, and a window
/// widened to the brighter slice shows it.
#[test]
fn a_raw_value_is_the_same_in_every_slice_of_the_volume() {
    let mut doc = two_spans();
    let window = Window::new(0.0, 100_000.0);
    doc.display.set_window(0, window);
    let units = doc.display.settings()[0].units;
    for (float32, format) in [(true, TexelFormat::Float32), (false, TexelFormat::Float16)] {
        let packed = volume(&doc, caps(float32));
        assert_eq!(packed.layout.format, format);
        assert_eq!(voxel(&packed, 0, AT), voxel(&packed, 1, AT), "{format:?}");
        let (lo, hi) = units.to_unorm(window);
        let level = |v: f32| ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
        for z in 0..2 {
            for i in 0..N {
                let want = span_value(z, i) as f32 / 100_000.0;
                let got = level(voxel(&packed, z, i));
                assert!(
                    near(got, want, 2e-3),
                    "{format:?} slice {z} pixel {i}: {got}"
                );
            }
        }
    }
}

/// Integers past what a half float holds (65504) and past what `f32` tells
/// apart (2^24) still have a place in a volume of either format: the volume
/// is normalized to a scale the whole 32-bit range fits, so nothing in it is
/// infinite or clipped, and the largest value is at the top of a window
/// widened to it.
#[test]
fn every_32_bit_value_fits_the_volume() {
    let top = u32::MAX;
    let special = [70_000, (1 << 24) + 1, 3_000_000_000, top];
    let frame0 = u32s((0..N as u32).map(|i| i * 7));
    let frame1 = u32s((0..N).map(|i| special.get(i).copied().unwrap_or(i as u32)));
    let mut doc = document(SampleType::U32, (W, H), 1, &[frame0, frame1]);
    let window = Window::new(0.0, top as f32);
    doc.display.set_window(0, window);
    let units = doc.display.settings()[0].units;
    let (lo, hi) = units.to_unorm(window);
    for float32 in [true, false] {
        let packed = volume(&doc, caps(float32));
        for z in 0..2 {
            for i in 0..N {
                assert!(voxel(&packed, z, i).is_finite(), "slice {z} pixel {i}");
            }
        }
        for (i, &v) in special.iter().enumerate() {
            let got = (voxel(&packed, 1, i) - lo) / (hi - lo);
            let want = v as f32 / top as f32;
            assert!(near(got, want, 1e-3), "{v} ({float32}): {got}");
        }
    }
}

/// Every voxel of `packed`'s one channel, at every level of its mip chain.
fn every_voxel(packed: &scivis_render::pack::PackedVolume) -> Vec<f32> {
    let format = packed.layout.format;
    let texel = packed.layout.texel_bytes(0);
    packed.levels[0]
        .iter()
        .flat_map(|level| level.chunks_exact(texel).map(move |t| format.decode(t)))
        .collect()
}

/// 64-bit integers run past what any span puts in a half float, so their
/// volume is a full float wherever the GPU filters one: glow's, and a wgpu
/// device's with `FLOAT32_FILTERABLE`, where a value 2^50 holds its place.
/// Where none does, it is a half float, and a value past the largest half
/// float is held there rather than made infinite: the brightest the volume
/// can show, with every mip level and brick maximum finite.
#[test]
fn sixty_four_bit_integers_stay_finite_in_a_volume() {
    use TexelFormat::*;
    let big: u64 = 1 << 50;
    let u64s = |v: Vec<u64>| -> Vec<u8> { v.into_iter().flat_map(u64::to_ne_bytes).collect() };
    let frame0 = u64s((0..N as u64).map(|i| i * 3).collect());
    let frame1 = u64s(
        (0..N as u64)
            .map(|i| if i == 5 { big } else { i })
            .collect(),
    );
    let doc = document(SampleType::U64, (W, H), 1, &[frame0, frame1]);
    let units = doc.display.settings()[0].units;
    let (scale, offset) = units.volume_affine();
    let wgpu_float32 = VolumeCaps {
        half_floats: true,
        ..caps(true)
    };
    for (caps, format) in [
        (caps(true), Float32),
        (wgpu_float32, Float32),
        (caps(false), Float16),
    ] {
        let packed = volume(&doc, caps);
        assert_eq!(packed.layout.format, format, "{caps:?}");
        let got = voxel(&packed, 1, 5);
        match format {
            Float32 => {
                let value = (got - offset) / scale;
                assert!(near(value, big as f32, big as f32 * 1e-6), "{value}");
            }
            _ => assert_eq!(got, 65_504.0, "saturated"),
        }
        // Its neighbours keep their places either way.
        let small = (voxel(&packed, 1, 7) - offset) / scale;
        assert!(near(small, 7.0, 0.5), "{format:?}: {small}");
        assert!(
            every_voxel(&packed).iter().all(|v| v.is_finite()),
            "{format:?}"
        );
        assert!(
            packed.bricks.max[0].iter().all(|v| v.is_finite()),
            "{format:?}"
        );
    }
}

/// The volume's memory is counted in the texels it is stored as: four bytes
/// a voxel where the GPU filters 32-bit floats, two where it stores half
/// floats. The budget plan reduces a volume by that, before it is built.
#[test]
fn the_volume_budget_counts_its_float_texels() {
    let doc = two_spans();
    for (float32, format) in [(true, TexelFormat::Float32), (false, TexelFormat::Float16)] {
        let plan = crate::sync::plan_volume(
            &doc,
            caps(float32),
            0,
            (1, 1, 1),
            crate::volume::Level::Full,
        );
        assert_eq!(plan.format, format);
        // Room for the volume at two bytes a voxel, with its mip chain, and
        // not at four.
        let bytes = scivis_render::pack::VolumeLayout::new((W, H, 2), 1, TexelFormat::Float16)
            .total_bytes();
        let reduced = crate::sync::plan_reduction(
            &doc,
            caps(float32),
            bytes,
            &crate::VolumeSettings::default(),
            &crate::VolumeInputs::default(),
        );
        assert_eq!(reduced.strides == (1, 1, 1), !float32, "{format:?}");
    }
}

/// The histogram of a frame the scan did not see is of that frame's values,
/// binned from the texture, which holds them: frame 1, running a hundred
/// times past the frame the track was opened on, is binned over a track
/// grown to hold it, not piled into the last bin of the first frame's.
#[test]
fn the_histogram_of_a_later_frame_agrees_with_its_texture() {
    let mut viewer = two_spans_viewer(ViewMode::Movie);
    let mut gpu = Recorder::default();
    show(&mut viewer, &mut gpu, 0);
    show(&mut viewer, &mut gpu, 1);
    let doc = viewer.document().expect("open");
    let hist = &doc.histograms().shown(doc)[0];
    assert_eq!(
        (hist.lo, hist.hi),
        (0.0, 100_000.0),
        "the track it is binned over"
    );
    let mut want = vec![0u32; BINS];
    for i in 0..N {
        let v = span_value(1, i) as f32;
        let t = (v - hist.lo) / (hist.hi - hist.lo) * BINS as f32;
        want[(t as usize).min(BINS - 1)] += 1;
    }
    assert_eq!(hist.bins, want);
    assert_eq!(hist.bins, binned(doc, 1), "the texture's histogram");
    // Over a track of the data, where the values are told apart, rather
    // than the first frame's, where all but two were in its last bin.
    let used = hist.bins.iter().filter(|&&b| b > 0).count();
    assert!(used > 100, "the values fill {used} bins");
}

/// The bins of frame `f`'s texture, over `doc`'s track as it stands.
fn binned(doc: &Document, f: usize) -> Vec<u32> {
    let binning = Binning::of(doc);
    binning
        .bin(0, texture(doc, f, 0).view())
        .expect("binned")
        .bins
}

/// In the app: once frame 1 is shown, the slider's track reaches its values
/// and an auto contrast fitted on it shows them, so the brighter frame is
/// not cut off. Held to the first frame's span, the slider stopped at 1000
/// and Auto on frame 1 gave 785..1000, which drew nearly all of it white.
#[test]
fn auto_contrast_and_the_slider_reach_a_later_brighter_frame() {
    let mut viewer = two_spans_viewer(ViewMode::Movie);
    let mut gpu = Recorder::default();
    show(&mut viewer, &mut gpu, 0);
    let s = viewer.document().expect("open").display.settings()[0];
    assert_eq!(s.bounds, Window::new(0.0, 1000.0), "opened on frame 0");
    show(&mut viewer, &mut gpu, 1);
    let mut doc = viewer.document_mut().expect("open");
    assert_eq!(
        doc.display().settings()[0].bounds,
        Window::new(0.0, 100_000.0),
        "the slider's track"
    );
    let hists = doc.histograms().shown(&doc).to_vec();
    doc.display_mut().auto_contrast(&hists);
    let w = doc.display().settings()[0].window;
    assert!(w.lo < 1000.0 && w.hi > 95_000.0, "auto: {w:?}");
    // Drawn through it, frame 1 runs from black to white, not white.
    let doc = viewer.document().expect("open");
    let level = picture(doc, 1, 0);
    let white = level.iter().filter(|&&l| l >= 1.0).count();
    assert!(white <= 2, "{white} of {N} pixels white");
    assert!(
        near(level[N / 2], 0.5, 0.02),
        "the middle: {}",
        level[N / 2]
    );

    // Going back to the first frame keeps the track: the window can still
    // be dragged out to the brighter frame from there.
    show(&mut viewer, &mut gpu, 0);
    let s = viewer.document().expect("open").display.settings()[0];
    assert_eq!(s.bounds, Window::new(0.0, 100_000.0));
}

/// Every value of a frame shown counts, not a sample of them: a frame dark
/// but for one pixel far brighter than the first frame widens the track to
/// that pixel, wherever it lies, so the slider and Auto can reach it.
#[test]
fn a_lone_bright_pixel_widens_the_track() {
    for st in [SampleType::I32, SampleType::F32, SampleType::F64] {
        for at in [0, 1, AT, N / 2 + 3, N - 1] {
            let frame0 = (0..N).map(|i| span_value(0, i) as f64).collect();
            let frame1 = (0..N)
                .map(|i| if i == at { 5_000_000.0 } else { 0.0 })
                .collect();
            let mut viewer = viewer_of(st, &[frame0, frame1]);
            let mut gpu = Recorder::default();
            show(&mut viewer, &mut gpu, 0);
            show(&mut viewer, &mut gpu, 1);
            let doc = viewer.document().expect("open");
            let s = doc.display.settings()[0];
            let what = format!("{st:?}, pixel {at}");
            assert_eq!(s.bounds, Window::new(0.0, 5_000_000.0), "{what}");
            // In the last bin of a histogram over the track it widened.
            let hist = &doc.histograms().shown(doc)[0];
            assert_eq!(hist.hi, 5_000_000.0, "{what}");
            assert_eq!(hist.bins[BINS - 1], 1, "{what}");
        }
    }
}

/// With "Show active range only" on, the histogram and the sliders span the
/// data measured, and for a channel whose track grows that grows with what is
/// shown as the track does: frame 1, a hundred times brighter than the frame
/// the channel opened on, is binned over a measured range that reaches it,
/// and Auto shows it. A window set past the data widens the track only, so
/// the measured range stays the data's, and clearing the option shows the
/// track with the window in it.
#[test]
fn the_active_range_of_a_growing_track_grows_with_what_is_shown() {
    use crate::histogram::shared_track;
    let mut viewer = two_spans_viewer(ViewMode::Movie);
    let mut doc = viewer.document_mut().expect("open");
    doc.set_active_range_only(true);
    doc.display_mut().set_window(0, Window::new(-500.0, 2000.0));
    let s = doc.display().settings()[0];
    assert_eq!(s.active_bounds, Window::new(0.0, 1000.0), "the data");
    assert_eq!(s.bounds, Window::new(-500.0, 2000.0), "holds the window");
    assert_eq!(shared_track(&doc), s.active_bounds);

    let mut gpu = Recorder::default();
    show(&mut viewer, &mut gpu, 0);
    show(&mut viewer, &mut gpu, 1);
    let mut doc = viewer.document_mut().expect("open");
    let s = doc.display().settings()[0];
    assert_eq!(s.active_bounds, Window::new(0.0, 100_000.0));
    assert_eq!(s.bounds, Window::new(-500.0, 100_000.0));
    let hists = doc.histograms().shown(&doc).to_vec();
    assert_eq!(hists.len(), 1, "binned again over the measured range");
    assert_eq!((hists[0].lo, hists[0].hi), (0.0, 100_000.0));
    assert_eq!(hists[0].bins, binned(&doc, 1), "the texture's histogram");
    doc.display_mut().auto_contrast(&hists);
    let w = doc.display().settings()[0].window;
    assert!(w.lo < 1000.0 && w.hi > 95_000.0, "auto: {w:?}");

    doc.set_active_range_only(false);
    assert_eq!(shared_track(&doc), Window::new(-500.0, 100_000.0));
}

/// The fold a growing track is widened by is the finite range of every value,
/// whatever the length, wherever an infinity or a NaN lies.
#[test]
fn the_shown_range_is_every_finite_value() {
    use crate::channels::{finite_range, shown_range};
    for len in 0..70usize {
        let values: Vec<f32> = (0..len)
            .map(|i| match (i * 7 + len) % 11 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                k => (i as f32 - 30.0) * k as f32,
            })
            .collect();
        let want = finite_range(&values).map(|(lo, hi)| Window::new(lo, hi));
        assert_eq!(shown_range(&values), want, "{len}: {values:?}");
    }
    assert_eq!(shown_range(&[f32::NAN; 40]), None);
    assert_eq!(shown_range(&[2.5; 33]), Some(Window::new(2.5, 2.5)));
}

/// A window set past the track widens it, so the slider draws its handles
/// where they are and the histograms are binned over a track that holds it.
#[test]
fn a_window_set_past_the_track_widens_it() {
    let mut doc = two_spans();
    assert_eq!(doc.display.settings()[0].bounds, Window::new(0.0, 1000.0));
    doc.display.set_window(0, Window::new(-5.0, 250_000.0));
    assert_eq!(
        doc.display.settings()[0].bounds,
        Window::new(-5.0, 250_000.0)
    );
    // Not by what is not a number.
    doc.display
        .set_window(0, Window::new(f32::NEG_INFINITY, f32::NAN));
    assert_eq!(
        doc.display.settings()[0].bounds,
        Window::new(-5.0, 250_000.0)
    );
}

/// The bytes of `values` as samples of `st`: 32-bit integers, or floats of
/// 32 or 64 bits.
fn samples(st: SampleType, values: impl IntoIterator<Item = f64>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|v| match st {
            SampleType::I32 => (v as i32).to_ne_bytes().to_vec(),
            SampleType::F32 => (v as f32).to_ne_bytes().to_vec(),
            SampleType::F64 => v.to_ne_bytes().to_vec(),
            other => unreachable!("{other:?}"),
        })
        .collect()
}

/// A viewer with `frames` open, each [`N`] samples of `st`.
fn viewer_of(st: SampleType, frames: &[Vec<f64>]) -> Viewer {
    let frames: Vec<Vec<u8>> = frames
        .iter()
        .map(|f| samples(st, f.iter().copied()))
        .collect();
    let opts = WriterOptions::new(W, H, st)
        .rows_per_strip(4)
        .metadata(StackMetaWrite::new(1, 1));
    let mut viewer = Viewer::new();
    viewer
        .load_bytes(file(opts, &frames), "grows.tif".into())
        .expect("open");
    viewer
}

/// The two frames of [`two_spans`], as values.
fn two_spans_values() -> Vec<Vec<f64>> {
    (0..2)
        .map(|f| (0..N).map(|i| span_value(f, i) as f64).collect())
        .collect()
}

/// A channel of 32- or 64-bit floats grows its track with what is shown, as
/// one of integers does: once frame 1, a hundred times brighter than the
/// frame the channel opened on, is shown, the slider's track and the
/// measured range reach it, its histogram is binned over them, and Auto
/// draws it from black to white. Held to the opening scan's range, the
/// slider stopped at 1000 and Auto on frame 1 drew it nearly all white.
#[test]
fn a_later_brighter_float_frame_widens_the_track() {
    for st in [SampleType::F32, SampleType::F64] {
        for active in [false, true] {
            let what = format!("{st:?}, active range {active}");
            let mut viewer = viewer_of(st, &two_spans_values());
            viewer
                .document_mut()
                .expect("open")
                .set_active_range_only(active);
            let mut gpu = Recorder::default();
            show(&mut viewer, &mut gpu, 0);
            let s = viewer.document().expect("open").display.settings()[0];
            assert!(s.units.track_grows(), "{what}");
            assert_eq!(s.bounds, Window::new(0.0, 1000.0), "{what}: opened");
            show(&mut viewer, &mut gpu, 1);
            let mut doc = viewer.document_mut().expect("open");
            let s = doc.display().settings()[0];
            assert_eq!(s.bounds, Window::new(0.0, 100_000.0), "{what}");
            assert_eq!(s.active_bounds, Window::new(0.0, 100_000.0), "{what}");
            let hists = doc.histograms().shown(&doc).to_vec();
            assert_eq!(hists.len(), 1, "{what}");
            assert_eq!((hists[0].lo, hists[0].hi), (0.0, 100_000.0), "{what}");
            assert_eq!(hists[0].bins, binned(&doc, 1), "{what}");
            doc.display_mut().auto_contrast(&hists);
            let w = doc.display().settings()[0].window;
            assert!(w.lo < 1000.0 && w.hi > 95_000.0, "{what}: auto {w:?}");
            let doc = viewer.document().expect("open");
            let level = picture(doc, 1, 0);
            let white = level.iter().filter(|&&l| l >= 1.0).count();
            assert!(white <= 2, "{what}: {white} of {N} pixels white");
            // Back on the first frame the track stays, so the window can be
            // dragged out to the brighter frame from there.
            show(&mut viewer, &mut gpu, 0);
            let s = viewer.document().expect("open").display.settings()[0];
            assert_eq!(s.bounds, Window::new(0.0, 100_000.0), "{what}");
        }
    }
}

/// Play `st`'s [`two_spans`] frames as three, the first twice, with the
/// histogram open: frame 0 shown stopped, frame 1 binned at 10 s of the
/// playback clock, which shuts the throttle on the interface thread for a
/// quarter second, and frame 2, a hundred times brighter, a hundredth of a
/// second later. With `read_ahead`, frame 2 is taken from the read-ahead
/// (decoded ahead for `i32` and `f64`, read in place for `f32`), waited for
/// rather than raced. Returns the viewer, frame 1's histograms, and how many
/// planes the interface thread folded showing frame 2 and the histograms'
/// version before and after.
fn play_into_a_brighter_frame(
    st: SampleType,
    read_ahead: bool,
) -> (
    Viewer,
    Recorder,
    Vec<crate::histogram::Histogram>,
    usize,
    [u64; 2],
) {
    use crate::channels::FOLDS;
    let [first, brighter] = <[Vec<f64>; 2]>::try_from(two_spans_values()).expect("two");
    let mut viewer = viewer_of(st, &[first.clone(), first, brighter]);
    let mut gpu = Recorder::default();
    show(&mut viewer, &mut gpu, 0);
    viewer.playback.playing = true;
    viewer.playback.last_time = Some(10.0);
    show(&mut viewer, &mut gpu, 1);
    if read_ahead {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let ready = |v: &Viewer| {
            let doc = v.document().expect("open");
            doc.services.prefetch.as_ref().is_some_and(|p| p.ready())
        };
        while !ready(&viewer) {
            assert!(std::time::Instant::now() < deadline, "never read ahead");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    let doc = viewer.document().expect("open");
    let before = doc.histograms().shown(doc).to_vec();
    let version = doc.services.histograms.version();
    let folds = FOLDS.with(std::cell::Cell::get);
    viewer.playback.last_time = Some(10.01);
    show(&mut viewer, &mut gpu, 2);
    let folded = FOLDS.with(std::cell::Cell::get) - folds;
    let after = viewer
        .document()
        .expect("open")
        .services
        .histograms
        .version();
    (viewer, gpu, before, folded, [version, after])
}

/// During playback, with the histogram open and the throttle on this thread
/// shut, a frame that widens the track is not binned for it: binning every
/// such frame would cost the interface thread a binning on every frame of a
/// first pass through a stack that brightens as it goes. Frame 1's
/// histogram, binned over 0..1000, goes on being plotted, laid out again
/// over the track frame 2 widened, so the plot lines up with the sliders and
/// is not empty; and once the throttle allows (here, the movie stopped), the
/// frame on screen is binned over the new track. Whichever path frame 2 took:
/// decoded here, or taken from the read-ahead.
#[test]
fn a_frame_that_widens_the_track_in_playback_waits_for_the_throttle() {
    let paths: &[bool] = if cfg!(feature = "threads") {
        &[false, true]
    } else {
        &[false]
    };
    for st in [SampleType::I32, SampleType::F32, SampleType::F64] {
        for &read_ahead in paths {
            let what = format!("{st:?}, read ahead {read_ahead}");
            let (mut viewer, mut gpu, before, _, [v0, v1]) =
                play_into_a_brighter_frame(st, read_ahead);
            let track = Window::new(0.0, 100_000.0);
            let doc = viewer.document().expect("open");
            assert_eq!(doc.display.settings()[0].bounds, track, "{what}");
            assert_eq!(v0, v1, "{what}: binned on the interface thread");
            assert!(!doc.histograms().describes(doc), "{what}: binned");
            assert_eq!(before.len(), 1, "{what}");
            assert_eq!((before[0].lo, before[0].hi), (0.0, 1000.0), "{what}");
            let hists = doc.histograms().shown(doc);
            assert_eq!(hists.len(), 1, "{what}: nothing to plot");
            assert_eq!((hists[0].lo, hists[0].hi), (0.0, 100_000.0), "{what}");
            assert_eq!(hists[0], before[0].relaid(track), "{what}");
            // Frame 1 runs to 1000, within the first three bins of 390.6.
            let total: u32 = hists[0].bins.iter().sum();
            assert_eq!(total as usize, N, "{what}");
            assert_eq!(hists[0].bins[..3].iter().sum::<u32>(), total, "{what}");

            viewer.playback.playing = false;
            show(&mut viewer, &mut gpu, 2);
            let doc = viewer.document().expect("open");
            assert!(doc.histograms().describes(doc), "{what}");
            let hists = doc.histograms().shown(doc);
            assert_eq!(hists[0].bins, binned(doc, 2), "{what}");
        }
    }
}

/// A frame taken from the read-ahead had its planes folded by the worker,
/// decoded ahead (`i32`, `f64`) or read in place (`f32`, which the interface
/// thread then borrows zero-copy): showing it folds none of them on the
/// interface thread, and the track still reaches its values. A frame decoded
/// here is folded here, once a plane.
#[cfg(feature = "threads")]
#[test]
fn a_frame_read_ahead_is_folded_off_the_interface_thread() {
    for st in [SampleType::I32, SampleType::F32, SampleType::F64] {
        let (viewer, _, _, folded, _) = play_into_a_brighter_frame(st, true);
        assert_eq!(folded, 0, "{st:?}: folded on the interface thread");
        let s = viewer.document().expect("open").display.settings()[0];
        assert_eq!(s.bounds, Window::new(0.0, 100_000.0), "{st:?}");

        let mut viewer = viewer_of(st, &two_spans_values());
        let mut gpu = Recorder::default();
        show(&mut viewer, &mut gpu, 0);
        let folds = crate::channels::FOLDS.with(std::cell::Cell::get);
        show(&mut viewer, &mut gpu, 1);
        let folded = crate::channels::FOLDS.with(std::cell::Cell::get) - folds;
        assert_eq!(folded, 1, "{st:?}: a scrub");
    }
}

/// The windows of a frame past the texture limit that the window worker
/// builds are folded there, while it holds them: the track reaches a bright
/// pixel the coarse view of the whole frame averaged with its neighbours once
/// the finer window holding it lands, and the interface thread, which only
/// uploads it, folds none of it. A window is up to twice the view across,
/// tens of millions of samples a channel on a large panel.
#[cfg(feature = "threads")]
#[test]
fn a_window_the_worker_builds_is_folded_off_the_interface_thread() {
    use crate::channels::FOLDS;
    // Frame 1 is frame 0 but for one pixel at an odd row and column, which a
    // view of the whole frame at a stride of two shows only as the mean of
    // its 2 x 2 cell, and which the opening scan, which reads frame 0, does
    // not see.
    let first: Vec<f64> = (0..N).map(|i| span_value(0, i) as f64).collect();
    let bright_at = 5 * W as usize + 13;
    let mut bright = first.clone();
    bright[bright_at] = 50_000.0;
    let mut viewer = viewer_of(SampleType::F32, &[first, bright.clone()]);
    let mut gpu = Recorder {
        max_2d: W / 2,
        ..Recorder::default()
    };
    let mut inputs = FrameInputs::default();
    inputs.image.viewport = crate::PhysicalPx::new((W / 2) as f32, (H / 2) as f32);
    let settle = |viewer: &mut Viewer,
                  gpu: &mut Recorder,
                  inputs: &FrameInputs,
                  done: &dyn Fn(&Viewer) -> bool| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while viewer.sync(gpu, inputs).needs_repaint || !done(viewer) {
            assert!(std::time::Instant::now() < deadline, "never settled");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    let coarse = |v: &Viewer| v.resident_window().is_some_and(|w| w.stride == 2);
    settle(&mut viewer, &mut gpu, &inputs, &coarse);
    viewer.document_mut().expect("open").set_frame(1);
    settle(&mut viewer, &mut gpu, &inputs, &coarse);
    assert!(viewer.over_texture_limit());
    let s = viewer.document().expect("open").display.settings()[0];
    // What the coarse view holds of the cell, as `roi::Sample` averages it.
    let cell = [4, 5].map(|y| [12, 13].map(|x| bright[y * W as usize + x] as f32));
    let [[a, b], [c, d]] = cell;
    let mean = (a * 0.25 + b * 0.25) + (c * 0.25 + d * 0.25);
    assert!(1000.0 < mean && mean < 50_000.0, "{mean}");
    assert_eq!(
        s.bounds,
        Window::new(0.0, mean),
        "the coarse view holds its cell's mean"
    );

    let folds = FOLDS.with(std::cell::Cell::get);
    inputs.image.uv_offset = [0.5, 0.0];
    inputs.image.uv_scale = [0.5, 1.0];
    inputs.image.viewport = crate::PhysicalPx::new((W / 2) as f32, H as f32);
    let fine = |v: &Viewer| v.resident_window().is_some_and(|w| w.stride == 1);
    settle(&mut viewer, &mut gpu, &inputs, &fine);
    let s = viewer.document().expect("open").display.settings()[0];
    assert_eq!(s.bounds, Window::new(0.0, 50_000.0), "the window holds it");
    let folded = FOLDS.with(std::cell::Cell::get) - folds;
    assert_eq!(folded, 0, "folded on the interface thread");
}

/// What is not a finite number is no value to reach: NaNs and infinities in a
/// frame shown leave the track where its finite values put it, and fall in no
/// bin. Of a frame of nothing finite nothing is taken. A 64-bit value past
/// what an `f32` holds is drawn as infinite, and is passed over with them.
#[test]
fn a_float_frame_s_nans_and_infinities_do_not_widen_the_track() {
    for st in [SampleType::F32, SampleType::F64] {
        let odd = |i: usize| match i % 4 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            _ if st == SampleType::F64 && i == 7 => 1e300,
            _ => (i as f64) * 50.0 - 2000.0,
        };
        let frames = vec![
            two_spans_values().swap_remove(0),
            vec![f64::NAN; N],
            (0..N).map(odd).collect(),
        ];
        let mut viewer = viewer_of(st, &frames);
        let mut gpu = Recorder::default();
        show(&mut viewer, &mut gpu, 0);
        show(&mut viewer, &mut gpu, 1);
        let s = viewer.document().expect("open").display.settings()[0];
        assert_eq!(s.bounds, Window::new(0.0, 1000.0), "{st:?}: all NaN");
        show(&mut viewer, &mut gpu, 2);
        let doc = viewer.document().expect("open");
        let finite: Vec<f64> = (0..N)
            .map(odd)
            .filter(|v| v.is_finite() && v.abs() < f32::MAX as f64)
            .collect();
        let lo = finite.iter().copied().fold(f64::INFINITY, f64::min) as f32;
        let hi = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
        assert_eq!(lo, -1850.0, "{st:?}");
        let s = doc.display.settings()[0];
        assert_eq!(s.bounds, Window::new(lo, hi), "{st:?}");
        let hist = &doc.histograms().shown(doc)[0];
        let counted: u32 = hist.bins.iter().sum();
        assert_eq!(counted as usize, finite.len(), "{st:?}: binned");
    }
}

/// Opening a stack of floats reads each IFD the contrast scan probes once,
/// in the probes' order, and showing its frames, whose tracks grow, reads
/// none of them for the scan again: the track grows by what is shown, a
/// frame past the opening range included, not by scanning again. A guard
/// against a regression in the scan's probing, which growth leaves as it was,
/// as much as a test of growth.
#[test]
fn opening_a_float_stack_reads_each_probe_once() {
    use crate::channels::MEASURED;
    for st in [SampleType::F32, SampleType::F64] {
        // Sixteen frames: the probes are 0, 8, 4, 12, ... and the first three
        // are flat, so the scan reads four. Frame 15, which no probe reads,
        // runs past what they found.
        let frames: Vec<Vec<f64>> = (0..16)
            .map(|f| match f {
                12 => (0..N).map(|i| i as f64).collect(),
                15 => vec![-40.0, 9000.0].into_iter().cycle().take(N).collect(),
                _ => vec![f as f64; N],
            })
            .collect();
        MEASURED.with(|m| m.borrow_mut().clear());
        let mut viewer = viewer_of(st, &frames);
        let read = MEASURED.with(|m| m.borrow().clone());
        assert_eq!(read, [0, 8, 4, 12], "{st:?}");
        let s = viewer.document().expect("open").display.settings()[0];
        assert_eq!(s.window, Window::new(0.0, (N - 1) as f32), "{st:?}");
        let mut gpu = Recorder::default();
        for f in [0, 15, 12] {
            show(&mut viewer, &mut gpu, f);
        }
        assert_eq!(MEASURED.with(|m| m.borrow().len()), 4, "{st:?}");
        let s = viewer.document().expect("open").display.settings()[0];
        assert_eq!(s.bounds, Window::new(-40.0, 9000.0), "{st:?}");
    }
}

/// The 3D view grows the track as the 2D view does: to the largest value of
/// the volume, which holds every slice, so a slice far brighter than the
/// first can be reached without first stepping to it in 2D.
#[test]
fn the_volume_grows_the_track_to_its_brightest_slice() {
    for float32 in [true, false] {
        let mut viewer = two_spans_viewer(ViewMode::Volume);
        let mut gpu = Recorder {
            caps: caps(float32),
            ..Recorder::default()
        };
        show(&mut viewer, &mut gpu, 0);
        let s = viewer.document().expect("open").display.settings()[0];
        // As stored: a half float of the normalized value, a part in two
        // thousand of it.
        assert_eq!(s.bounds.lo, 0.0);
        assert!(
            near(s.bounds.hi, 100_000.0, 100.0),
            "{float32}: {:?}",
            s.bounds
        );
    }
}

/// So does a float channel's, whose volume is normalized over its opening
/// plane's span with no floor: a voxel of 1e8 against a first plane of
/// 0..1000 is a hundred thousand spans up. A full-float volume holds it, and
/// the track reaches it; a half-float volume holds it at the largest half
/// float, 65504 spans up, rather than as an infinity, which the track would
/// pass over, and the track reaches what it shows as.
#[test]
fn the_volume_grows_a_float_track_to_its_brightest_voxel() {
    for st in [SampleType::F32, SampleType::F64] {
        for float32 in [true, false] {
            let first = (0..N).map(|i| span_value(0, i) as f64).collect();
            let bright = (0..N).map(|i| if i == 5 { 1e8 } else { 0.0 }).collect();
            let mut viewer = viewer_of(st, &[first, bright]);
            viewer.view_mode = ViewMode::Volume;
            let mut gpu = Recorder {
                caps: caps(float32),
                ..Recorder::default()
            };
            show(&mut viewer, &mut gpu, 0);
            let s = viewer.document().expect("open").display.settings()[0];
            let top = if float32 { 1e8 } else { 65_504.0 * 1000.0 };
            let what = format!("{st:?}, float32 {float32}: {:?}", s.bounds);
            assert_eq!(s.bounds.lo, 0.0, "{what}");
            assert!(near(s.bounds.hi, top, top * 1e-6), "{what}");
        }
    }
}

/// A preview grows the track too, so that a timepoint on show as a preview,
/// while a movie plays, can be reached from the slider then: to values the
/// data holds, each of its voxels an average of samples. Of sixteen float
/// planes, plane 3, the one the preview's first slice reads, holds 9000,
/// and the others the opening plane's 0..127: the track reaches 9000 while
/// the preview is up, before the full volume is.
#[test]
fn a_preview_grows_the_track_to_what_it_holds() {
    let first: Vec<f64> = (0..N).map(|i| i as f64).collect();
    let frames: Vec<Vec<f64>> = (0..16)
        .map(|f| {
            if f == 3 {
                vec![9000.0; N]
            } else {
                first.clone()
            }
        })
        .collect();
    let mut viewer = viewer_of(SampleType::F32, &frames);
    viewer.view_mode = ViewMode::Volume;
    let mut gpu = Recorder {
        caps: caps(true),
        ..Recorder::default()
    };
    let mut inputs = FrameInputs::default();
    inputs.volume.preview_from = 0;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while !viewer.volume_preview() {
        assert!(!viewer.volume_built(), "the preview comes first");
        viewer.sync(&mut gpu, &inputs);
        assert!(std::time::Instant::now() < deadline, "no preview");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let s = viewer.document().expect("open").display.settings()[0];
    assert!(near(s.bounds.hi, 9000.0, 9000.0 * 1e-6), "{:?}", s.bounds);
}

/// The pinned half-float fixtures open as float channels: an `R32F` texture
/// of the samples' values, and a window over those values.
#[test]
fn a_half_float_stack_opens_as_float_with_its_window_in_values() {
    for name in [
        "tff_f16_spp1_p2_none-le.tif",
        "tff_f16_spp1_p2_none-be.tif",
        "tff_f16_spp1_p2_zip-pred3.tif",
    ] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../fast-tiff-lib/tests/fixtures")
            .join(name);
        let doc = Document::from_bytes(std::fs::read(&path).expect("fixture"), path, false)
            .expect("open");
        let mut values = Vec::new();
        StackHost::new(&doc, describe_view(&doc, 0, false, VIEW))
            .read_plane_f32(Plane::new(0, 0, 0), &mut values)
            .expect("read");
        let (lo, hi) = values
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        assert!(lo < 0.0 && hi > lo, "{name}: the fixture has both signs");

        let s = doc.display.settings()[0];
        assert_eq!(s.kind(), ChannelKind::Float, "{name}");
        assert_eq!(s.window, Window::new(lo, hi), "{name}");
        assert_eq!(s.bounds, Window::new(lo, hi), "{name}");
        assert!(texels(&texture(&doc, 0, 0)) == values, "{name}");
    }
}

/// Auto on a wide integer channel gives a window its data can be seen in. Its
/// track was its type's whole range, a histogram bin a 256th of that, so data
/// counting to 127 fell in one bin 16.7 million values wide, and a window
/// fitted to that bin drew it black. As a float channel its track is its data.
#[test]
fn auto_contrast_of_a_wide_channel_fits_its_data() {
    for (st, spp) in [
        (SampleType::U32, 1),
        (SampleType::I32, 1),
        (SampleType::U64, 1),
        (SampleType::U32, 3),
    ] {
        let frame: Vec<u8> = (0..N * spp as usize)
            .flat_map(|k| {
                let v = (k / spp as usize) as u64;
                match st {
                    SampleType::U64 => v.to_ne_bytes().to_vec(),
                    _ => (v as u32).to_ne_bytes().to_vec(),
                }
            })
            .collect();
        let mut doc = document(st, (W, H), spp, &[frame]);
        for s in doc.display.settings() {
            assert_eq!(s.bounds, Window::new(0.0, (N - 1) as f32), "{st:?} {spp}");
        }
        // Start from a window that is not the answer.
        for c in 0..spp as usize {
            doc.display.set_window(c, Window::new(50.0, 60.0));
        }
        let hists = crate::histogram::frame_histograms(&doc);
        assert_eq!(hists.len(), spp as usize);
        doc.display.auto_contrast(&hists);
        for s in doc.display.settings() {
            let w = s.window;
            assert!(
                w.lo <= 2.0 && w.hi >= 120.0 && w.hi <= (N - 1) as f32,
                "{st:?} {spp}: {w:?}"
            );
        }
    }
}

/// The scan for a window looks past a first plane of one value, at any depth
/// of float or wide integer: a volume often starts with air.
#[test]
fn a_flat_first_plane_is_looked_past() {
    for st in [SampleType::F32, SampleType::I32, SampleType::F64] {
        let bytes = |v: f64| match st {
            SampleType::F32 => (v as f32).to_ne_bytes().to_vec(),
            SampleType::F64 => v.to_ne_bytes().to_vec(),
            _ => (v as i32).to_ne_bytes().to_vec(),
        };
        let frames: Vec<Vec<u8>> = (0..4)
            .map(|f| {
                (0..N)
                    .flat_map(|i| bytes(if f == 0 { 5.0 } else { (i * 10) as f64 }))
                    .collect()
            })
            .collect();
        let doc = document(st, (W, H), 1, &frames);
        let s = doc.display.settings()[0];
        assert_eq!(s.window, Window::new(0.0, ((N - 1) * 10) as f32), "{st:?}");
    }
}

/// A channel every probed plane of which holds one value opens on that value
/// and the next, and the planes between the probes are read as they are,
/// nothing held at the end of a range: a label stack blank in most frames
/// still has its labels in the texture, to be seen in any window.
#[test]
fn values_past_the_opening_window_reach_the_texture_as_they_are() {
    // Forty frames, blank but for one that no probe looks at.
    const MARKED: usize = 7;
    for (st, blank) in [
        (SampleType::I32, 0),
        (SampleType::I32, -3),
        (SampleType::U32, 70_000),
    ] {
        let labels: Vec<i32> = (0..N as i32).map(|i| blank + i * 5).collect();
        let frames: Vec<Vec<u8>> = (0..40)
            .map(|f| match f {
                MARKED => i32s(labels.iter().copied()),
                _ => i32s([blank; N]),
            })
            .collect();
        let doc = document(st, (W, H), 1, &frames);
        let s = doc.display.settings()[0];
        assert_eq!(s.kind(), ChannelKind::Float);
        assert_eq!(s.window, Window::new(blank as f32, blank as f32 + 1.0));
        let want: Vec<f32> = labels.iter().map(|&l| l as f32).collect();
        assert_eq!(texels(&texture(&doc, MARKED, 0)), want, "{st:?} {blank}");
    }
}

/// 64-bit integers that `f32` cannot tell apart are one value on screen, as
/// they are in the texture, and the channel still opens on a window and a
/// track of some width, with a histogram that counts them.
#[test]
fn sixty_four_bit_integers_f32_rounds_together_still_open() {
    let base: u64 = 1 << 60;
    let frame: Vec<u8> = (0..N as u64)
        .flat_map(|i| (base + i).to_ne_bytes())
        .collect();
    let doc = document(SampleType::U64, (W, H), 1, &[frame]);
    let s = doc.display.settings()[0];
    let at = base as f32;
    assert_eq!(s.window.lo, at);
    assert!(
        s.window.hi > at && s.window.hi.is_finite(),
        "{:?}",
        s.window
    );
    assert!(
        s.bounds.lo < s.bounds.hi && s.bounds.contains(at),
        "{:?}",
        s.bounds
    );
    assert!(texels(&texture(&doc, 0, 0)).iter().all(|&v| v == at));
    let hists = crate::histogram::frame_histograms(&doc);
    assert_eq!(hists[0].counted, N as u64);
    assert_eq!(hists[0].bins.iter().filter(|&&b| b > 0).count(), 1);
}

/// RGB samples have a float scale a component too, the component's own. A
/// float component, or a wide integer one, is drawn from its values, and
/// opens on what it spans itself in the frame the scan chose, with a track
/// of its own data.
///
/// Its own, because the components need not be alike. Here red and blue count
/// to 127 beside a green that runs to 12,700,000, and the fourth sample,
/// which starts off, holds the type's largest value over part of the frame.
#[test]
fn the_components_of_an_rgb_frame_keep_one_scale_each() {
    // In the second frame everything is ten times the first, and blue, which
    // is blank in the first, is not.
    let component = |f: usize, c: usize, i: usize| -> f64 {
        match c {
            0 => (i * [1, 10][f]) as f64,
            1 => (i * [100_000, 1_000_000][f]) as f64,
            2 => (f * i) as f64,
            _ => f64::from(u32::MAX) * (i % 2) as f64,
        }
    };
    for (st, planar, compression) in [
        (SampleType::F32, false, Compression::None),
        (SampleType::U32, false, Compression::None),
        (SampleType::U32, false, Compression::Lzw),
        (SampleType::U32, true, Compression::None),
        (SampleType::U32, true, Compression::Lzw),
    ] {
        let what = format!("{st:?}, planar {planar}, {compression:?}");
        let frame = |f: usize| -> Vec<u8> {
            let at = |c: usize, i: usize| match st {
                SampleType::F32 => (component(f, c, i) as f32).to_ne_bytes(),
                _ => (component(f, c, i) as u32).to_ne_bytes(),
            };
            // `write_frame_bytes` takes the samples as the layout stores them.
            (0..4 * N)
                .map(|k| match planar {
                    true => (k / N, k % N),
                    false => (k % 4, k / 4),
                })
                .flat_map(|(c, i)| at(c, i))
                .collect()
        };
        let opts = WriterOptions::new(W, H, st)
            .samples_per_pixel(4)
            .planar(planar)
            .compression(compression)
            .rows_per_strip(4)
            .metadata(StackMetaWrite::new(1, 1));
        let doc = written(opts, &[frame(0), frame(1)]);
        let settings = doc.display.settings();
        let on: Vec<bool> = settings.iter().map(|s| s.enabled).collect();
        assert_eq!(on, [true, true, true, false], "{what}");
        // Blue is blank in the first frame, so its range is the second's.
        let top = [127.0, 12_700_000.0, 127.0, u32::MAX as f32];
        for (s, hi) in settings.iter().zip(top) {
            assert_eq!(s.kind(), ChannelKind::Float, "{what}");
            assert_eq!(s.window, Window::new(0.0, hi), "{what}");
            assert_eq!(s.bounds, Window::new(0.0, hi), "{what}");
        }
        for f in 0..2 {
            // All four, from one pass over a chunky frame; and with green off,
            // whose plane the pass then reads for nobody.
            for enabled in [[true; 4], [true, false, true, false]] {
                let jobs = build_jobs(&doc, f, &enabled);
                let planes = decode_owned(&doc.tiff, &jobs).expect("decode");
                assert_eq!(planes.len(), jobs.len());
                for (job, plane) in jobs.iter().zip(&planes) {
                    let c = job.channel;
                    let alone = decode_owned(&doc.tiff, std::slice::from_ref(job))
                        .expect("decode")
                        .remove(0);
                    let want: Vec<f32> = (0..N).map(|i| component(f, c, i) as f32).collect();
                    let at = format!("{what}, frame {f}, component {c}");
                    assert_eq!(texels(plane), want, "{at}");
                    assert_eq!(texels(&alone), want, "{at}, read alone");
                }
            }
        }
    }
}

/// The scan of an RGB stack looks at IFDs until each component that starts on
/// has shown contrast, and no further for one that starts off: an opaque
/// alpha never has any, and would have every file with one read eight IFDs to
/// open. Nor does a component switched on that is empty throughout cost the
/// others their range. In a chunky frame the alpha is measured in every IFD
/// read for the others, its samples decoded with theirs; a planar frame's is
/// a plane of its own, read in the first IFD alone.
#[test]
fn an_extra_sample_without_contrast_is_not_looked_for() {
    // Sixteen frames: the probes are 0, 8, 4, 12, 2, 6, 10 and 14.
    let open_as = |planar: bool, value: &dyn Fn(usize, usize, usize) -> f32| {
        let frames: Vec<Vec<u8>> = (0..16)
            .map(|f| {
                (0..4 * N)
                    .map(|k| match planar {
                        false => value(f, k % 4, k / 4),
                        true => value(f, k / N, k % N),
                    })
                    .flat_map(f32::to_ne_bytes)
                    .collect()
            })
            .collect();
        let opts = WriterOptions::new(W, H, SampleType::F32)
            .samples_per_pixel(4)
            .planar(planar)
            .rows_per_strip(4)
            .metadata(StackMetaWrite::new(1, 1));
        let doc = written(opts, &frames);
        let windows: Vec<Window> = doc.display.settings().iter().map(|s| s.window).collect();
        windows
    };
    let open = |value: &dyn Fn(usize, usize, usize) -> f32| open_as(false, value);
    let ramp = |i: usize, scale: f32| i as f32 * scale;
    let to = |scale: f32| Window::new(0.0, (N - 1) as f32 * scale);
    // A component of one value `v` opens on `v` and the next.
    let flat = |v: f32| Window::new(v, v + 1.0);

    // Colours in frame 0, and an alpha that is opaque there and not later:
    // frame 0 is all that was looked at.
    let windows = open(&|f, c, i| match (f, c) {
        (0, 3) => 1.0,
        (_, 3) => ramp(i, 7.0),
        _ => ramp(i, (f + 1) as f32),
    });
    assert_eq!(windows, [to(1.0), to(1.0), to(1.0), flat(1.0)]);

    // Blue shows only in the last IFD probed. The others keep the range they
    // had in frame 0, and alpha, looked at on the way, has its own from frame
    // 4.
    let windows = open(&|f, c, i| match (f, c) {
        (14, 2) => ramp(i, 3.0),
        (_, 2) => 0.0,
        (4.., 3) => ramp(i, f as f32),
        (_, 3) => 1.0,
        _ => ramp(i, (f + 1) as f32),
    });
    assert_eq!(windows, [to(1.0), to(1.0), to(3.0), to(8.0)]);
    // Planar, the alpha is opaque where it was read.
    let windows = open_as(true, &|f, c, i| match (f, c) {
        (14, 2) => ramp(i, 3.0),
        (_, 2) => 0.0,
        (4.., 3) => ramp(i, f as f32),
        (_, 3) => 1.0,
        _ => ramp(i, (f + 1) as f32),
    });
    assert_eq!(windows, [to(1.0), to(1.0), to(3.0), flat(1.0)]);

    // Blue empty throughout: black at 0, and the rest as they were.
    let windows = open(&|f, c, i| match c {
        2 => 0.0,
        3 => 1.0,
        _ => ramp(i, (f + 1) as f32),
    });
    assert_eq!(windows, [to(1.0), to(1.0), flat(0.0), flat(1.0)]);
}

/// A component's range is the whole frame's, though the frame is read a band
/// of rows at a time: here the least value is in the first row and the
/// greatest in the last, two bands apart.
#[test]
fn a_components_range_is_found_over_every_band_of_a_tall_frame() {
    let (w, h) = (4u32, 3 * 262_144u32);
    let last = (w * h - 1) as usize;
    for planar in [false, true] {
        let value = |c: usize, px: usize| -> f32 {
            match px {
                0 => -10.0 * (c + 1) as f32,
                _ if px == last => 1000.0 * (c + 1) as f32,
                _ => 1.0,
            }
        };
        let n = last + 1;
        let frame: Vec<u8> = (0..3 * n)
            .map(|k| match planar {
                true => (k / n, k % n),
                false => (k % 3, k / 3),
            })
            .flat_map(|(c, px)| value(c, px).to_ne_bytes())
            .collect();
        let opts = WriterOptions::new(w, h, SampleType::F32)
            .samples_per_pixel(3)
            .planar(planar)
            .rows_per_strip(1000)
            .metadata(StackMetaWrite::new(1, 1));
        let doc = written(opts, &[frame]);
        for (c, s) in doc.display.settings().iter().enumerate() {
            let c = (c + 1) as f32;
            let want = Window::new(-10.0 * c, 1000.0 * c);
            assert_eq!(s.window, want, "planar {planar}");
        }
    }
}

/// What a plugin reads as `u16` of a float channel is the picture: the
/// texture through the window, with the shader's floor on its span. For a
/// float channel that floor is next to nothing, so a window narrower than
/// `f32::EPSILON` over data that small is drawn, and read, as it is set.
#[test]
fn a_plugins_u16_read_of_a_float_channel_is_the_picture() {
    let tiny = |f: usize| -> Vec<u8> {
        (0..N)
            .flat_map(|i| ((i * (f + 1)) as f32 * 1e-11).to_ne_bytes())
            .collect()
    };
    let cases = [
        (two_spans(), Window::new(200.0, 800.0)),
        (two_spans(), Window::new(-1000.0, 30_000.0)),
        (two_spans(), Window::new(500.0, 500.25)),
        (
            document(SampleType::F32, (W, H), 1, &[tiny(0), tiny(1)]),
            Window::new(1e-10, 9e-10),
        ),
    ];
    for (mut doc, window) in cases {
        doc.display.set_window(0, window);
        let mut host = StackHost::new(&doc, describe_view(&doc, 0, false, VIEW));
        for frame in 0..2 {
            let mut got = Vec::new();
            host.read_plane_u16(Plane::new(0, 0, frame), &mut got)
                .expect("read");
            let want: Vec<u16> = picture(&doc, frame, 0)
                .iter()
                .map(|&t| (t * 65535.0).round() as u16)
                .collect();
            assert_eq!(got, want, "{window:?}, frame {frame}");
        }
    }
}
