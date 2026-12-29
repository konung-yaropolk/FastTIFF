//! What playing a compressed movie allocates: nothing frame-sized, once the
//! plane cache's account is full, and nothing at all for frames it kept. And
//! what the batch readers allocate: a 3D volume build no plane-sized buffer
//! beyond the volume, and a save nothing frame-sized after its first batch.
//!
//! A test binary of its own because it replaces the global allocator with one
//! that counts, which would count every other suite's allocations too. The
//! tests take a lock so that only one of them plays at a time, and they count
//! what every thread allocates — the read-ahead worker's and a parallel
//! decode's included.
//!
//! The decode behind the view used to allocate and zero-fill a buffer for
//! every channel of every frame shown, on the interface thread and on the
//! read-ahead worker alike, and the library under it a frame-sized native
//! buffer for every compressed one: four 2 MiB allocations a frame for the
//! two-channel stack here. The interface thread now decodes into buffers its
//! view keeps, and the worker into the buffers of the frames handed back to
//! it after they were shown. The volume build copied every plane out of the
//! file before packing it, even one it could have read where it lay.
//!
//! A frame left keeps its decoded planes in the document's plane cache, so
//! until the cache's account is full, the next frame is decoded into a fresh
//! buffer; from then on, into the buffer of the frame the cache lets go of.
//! A frame whose planes are borrowed from the file keeps nothing there.
//!
//! And what the 3D view holds of the 2D view's: the buffers the frame was
//! decoded into go with the 2D textures when it gives them back.

use fast_tiff_viewer::fast_tiff_lib::{
    Compression, MetadataFormat, SampleType, StackMetaWrite, TiffWriter, WriterOptions,
};
use fast_tiff_viewer::scivis_render::budget::{Class, GpuLedger, Lease};
use fast_tiff_viewer::scivis_render::pack::PackedVolume;
use fast_tiff_viewer::scivis_render::{
    ChannelUniform, VolumeCaps, VolumeImage, VolumeInterp, VolumeParams, VolumeUploadError,
};
use fast_tiff_viewer::{
    ChannelKind, DecodeMode, FrameInputs, ImageRenderer, Lut, Viewer, VolumeRenderer,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Counts allocations of at least [`AT_LEAST`] bytes.
struct Counting;

static AT_LEAST: AtomicUsize = AtomicUsize::new(usize::MAX);
static COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= AT_LEAST.load(Ordering::Relaxed) {
            COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= AT_LEAST.load(Ordering::Relaxed) {
            COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size >= AT_LEAST.load(Ordering::Relaxed) {
            COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// A frame of the movie: 1024 x 1024, which is as large as a frame has to be
/// for the library to decode it on several cores.
const SIDE: u32 = 1024;
const CHANNELS: usize = 2;
const TIMEPOINTS: usize = 12;

/// One channel's plane: what "frame-sized" means here.
const PLANE_BYTES: usize = SIDE as usize * SIDE as usize * 2;

/// A renderer that keeps nothing but a staging buffer per channel, as a GPU
/// backend's queue does: an upload is a copy into it.
struct Staging {
    planes: Vec<Vec<u8>>,
    /// What its 2D textures are leased from, as a backend's are; nothing
    /// else is.
    ledger: Arc<GpuLedger>,
    /// The 2D textures' lease: the size `ensure_size` last gave them.
    frame: Lease,
    /// What the driver says this process could have of the GPU's memory:
    /// the headroom it reports is this less what is leased. `None` for a
    /// driver that cannot say.
    memory: Option<u64>,
}

impl Staging {
    fn new() -> Self {
        let ledger = Arc::new(GpuLedger::default());
        Staging {
            planes: vec![vec![0; PLANE_BYTES]; CHANNELS],
            frame: ledger.lease(Class::Frame2d, 0),
            ledger,
            memory: None,
        }
    }

    /// A renderer on a device whose driver says this process could have
    /// `memory` bytes in all.
    fn with_memory(memory: u64) -> Self {
        Staging {
            memory: Some(memory),
            ..Staging::new()
        }
    }

    fn upload(&mut self, channel: usize, bytes: &[u8]) {
        if let Some(plane) = self.planes.get_mut(channel) {
            let n = plane.len().min(bytes.len());
            plane[..n].copy_from_slice(&bytes[..n]);
        }
    }
}

impl ImageRenderer for Staging {
    fn max_2d_texture_size(&self) -> u32 {
        16384
    }
    fn ensure_size(&mut self, width: u32, height: u32, kinds: &[ChannelKind]) {
        let per_texel: usize = kinds.iter().map(|k| k.bytes_per_sample()).sum();
        let bytes = width as u64 * height as u64 * per_texel as u64;
        self.frame.resize(if kinds.is_empty() { 0 } else { bytes });
    }
    fn upload_channel_u8(&mut self, channel: usize, _: u32, _: u32, samples: &[u8]) {
        self.upload(channel, samples);
    }
    fn upload_channel_u16(&mut self, channel: usize, _: u32, _: u32, samples: &[u16]) {
        self.upload(channel, bytemuck::cast_slice(samples));
    }
    fn upload_channel_f32(&mut self, channel: usize, _: u32, _: u32, samples: &[f32]) {
        self.upload(channel, bytemuck::cast_slice(samples));
    }
    fn upload_lut(&mut self, _: usize, _: &Lut) {}
    fn set_params(&mut self, _: &[ChannelUniform], _: u32, _: [f32; 2], _: [f32; 2]) {}
    fn gpu_ledger(&self) -> &Arc<GpuLedger> {
        &self.ledger
    }
    fn gpu_headroom(&self) -> Option<u64> {
        Some(self.memory?.saturating_sub(self.ledger.held()))
    }
}

impl VolumeRenderer for Staging {
    fn volume_caps(&self) -> VolumeCaps {
        VolumeCaps {
            max_3d_size: 2048,
            unorm16: true,
            float32: true,
            half_floats: false,
        }
    }
    fn upload_packed_volume(&mut self, _: &PackedVolume) -> Result<(), VolumeUploadError> {
        Ok(())
    }
    fn release_volume(&mut self) {}
    fn take_late_upload_error(&mut self) -> Option<(VolumeUploadError, usize)> {
        None
    }
    fn volume_pending(&mut self) -> bool {
        false
    }
    fn set_volume_interp(&mut self, _: VolumeInterp) {}
    fn set_volume_acceleration(&mut self, _: bool, _: bool) {}
    fn set_volume_target(&mut self, _: u32, _: u32, _: u32) {}
    fn set_volume_params(&mut self, _: VolumeParams) {}
    fn capture_volume(&mut self, _: u32, _: u32) -> Result<(), String> {
        Ok(())
    }
    fn take_volume_capture(&mut self) -> Option<Result<VolumeImage, String>> {
        None
    }
}

/// A two-channel movie, compressed with the predictor, in ImageJ's channel
/// order: what a two-photon recording is. Written once for both tests.
fn movie() -> Vec<u8> {
    static MOVIE: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    MOVIE.get_or_init(write_movie).clone()
}

fn write_movie() -> Vec<u8> {
    let compression = if cfg!(feature = "codec-zstd") {
        Compression::Zstd
    } else {
        Compression::Lzw
    };
    let meta = StackMetaWrite::new(CHANNELS, 1);
    let opts = WriterOptions::new(SIDE, SIDE, SampleType::U16)
        .compression(compression)
        .predictor(true)
        .rows_per_strip(64)
        .metadata(meta)
        .metadata_format(MetadataFormat::ImageJ);
    let mut w = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    let n = (SIDE * SIDE) as usize;
    for plane in 0..CHANNELS * TIMEPOINTS {
        let px: Vec<u16> = (0..n)
            .map(|i| ((i % 977) * 31 + (i / 1024) * 7 + plane * 113) as u16)
            .collect();
        w.write_frame_u16(&px).unwrap();
    }
    w.finish().unwrap().into_inner()
}

/// Frame-sized allocations made while `play` runs.
fn frame_sized(play: impl FnOnce()) -> usize {
    COUNT.store(0, Ordering::SeqCst);
    AT_LEAST.store(PLANE_BYTES / 2, Ordering::SeqCst);
    play();
    AT_LEAST.store(usize::MAX, Ordering::SeqCst);
    COUNT.load(Ordering::SeqCst)
}

fn opened() -> Viewer {
    let mut viewer = Viewer::new();
    viewer
        .load_bytes(movie(), "movie.tif".into())
        .expect("the movie opens");
    // The parallel regime, forced: a frame this size decodes on several
    // cores, which is where a decode makes the most of its own buffers.
    viewer.decode_mode = DecodeMode::Threaded;
    let doc = viewer.document().expect("open");
    assert_eq!(doc.display().dims().channels, CHANNELS, "two channels");
    viewer
}

fn show(viewer: &mut Viewer, renderer: &mut Staging, frame: usize) {
    viewer.document_mut().expect("open").set_frame(frame);
    viewer.sync(renderer, &FrameInputs::default());
}

/// What the plane cache may hold of the movie, in a budget it has to
/// itself: two frames of its two channels.
const KEPT_PLANES: u64 = 4;

/// The bytes the plane cache holds.
fn kept_bytes(viewer: &Viewer) -> u64 {
    let report = viewer.memory_budget().report();
    let planes = report.iter().filter(|a| a.name == "decoded planes");
    planes.map(|a| a.used).sum()
}

/// A rate no decode of the movie keeps up with: a frame interval of a
/// microsecond, less than twice what any frame takes to decode.
const TOO_FAST: f64 = 1e6;

/// A rate that leaves any decode of the movie the time to spare, however
/// loaded the machine: a frame in ten seconds, the slowest a movie plays.
const AT_LEISURE: f64 = 0.1;

/// Tick `viewer`'s playback clock on by three frames' worth from `clock`:
/// a movie playing at a third of its rate, behind it.
fn fall_behind(viewer: &mut Viewer, clock: &mut f64) {
    *clock += 3.0 / viewer.playback.fps();
    viewer.tick_playback(*clock);
}

/// Scrubbing through the movie, every frame decoded on the interface thread:
/// once the plane cache holds what its account allows, none allocates a
/// buffer for a channel. Each is decoded into the buffer of a plane the cache
/// let go of to keep the last frame's.
#[test]
fn showing_frames_inline_allocates_nothing_frame_sized_once_the_cache_is_full() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut viewer = opened();
    viewer.set_memory_budget(KEPT_PLANES * PLANE_BYTES as u64);
    let mut renderer = Staging::new();
    for t in 0..4 {
        show(&mut viewer, &mut renderer, t);
    }
    let n = frame_sized(|| {
        for t in 4..TIMEPOINTS {
            show(&mut viewer, &mut renderer, t);
        }
    });
    assert_eq!(
        n,
        0,
        "frame-sized allocations over {} frames",
        TIMEPOINTS - 4
    );
    let used: u64 = viewer.memory_budget().report().iter().map(|a| a.used).sum();
    assert_eq!(used, KEPT_PLANES * PLANE_BYTES as u64);
}

/// Scrubbing back over frames the plane cache kept decodes nothing, and
/// allocates nothing frame-sized: each is uploaded from the planes kept.
#[test]
fn going_back_over_frames_kept_decodes_and_allocates_nothing() {
    use fast_tiff_viewer::testing::planes_decoded;
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut viewer = opened();
    let mut renderer = Staging::new();
    for t in 0..TIMEPOINTS {
        show(&mut viewer, &mut renderer, t);
    }
    let decoded = planes_decoded(&viewer);
    assert_eq!(decoded, (TIMEPOINTS * CHANNELS) as u64);
    let n = frame_sized(|| {
        for t in (0..TIMEPOINTS).rev() {
            show(&mut viewer, &mut renderer, t);
        }
    });
    assert_eq!(n, 0, "frame-sized allocations going back");
    assert_eq!(
        planes_decoded(&viewer),
        decoded,
        "planes decoded going back"
    );
    // And what was shown is the frame asked for: frame 0's first channel.
    let first = renderer.planes[0][..2].to_vec();
    show(&mut viewer, &mut renderer, 1);
    show(&mut viewer, &mut renderer, 0);
    assert_eq!(renderer.planes[0][..2], first[..]);
}

/// Playing the movie, every frame decoded ahead by the read-ahead worker and
/// taken from it: once the plane cache holds what its account allows, the
/// worker decodes each into the buffers of a frame the cache let go of to
/// keep one shown, whether the movie leaves its decode the time to spare or
/// not. (Without threads there is no worker, and a played frame is decoded
/// as a scrubbed one is.)
///
/// The cache is filled at a rate that leaves every decode the time, so that
/// every frame left is kept. At the default rate, how full the first frames
/// left it turned on how long the machine took to decode them: after a
/// decode over half the frame interval, a plane is kept only in exchange,
/// which a cache with room declines. On a loaded machine the cache could
/// then fill in the frames counted, each plane kept leaving the worker a
/// fresh buffer to decode into, as it should while the decode has the time.
#[cfg(feature = "threads")]
#[test]
fn playing_through_the_read_ahead_allocates_nothing_frame_sized_once_the_cache_is_full() {
    use fast_tiff_viewer::testing::plane_cache_stats;
    use std::time::{Duration, Instant};
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut viewer = opened();
    let full = KEPT_PLANES * PLANE_BYTES as u64;
    viewer.set_memory_budget(full);
    let mut renderer = Staging::new();
    viewer.playback.set_fps(AT_LEISURE);
    viewer.playback.play();
    // Each frame is shown once the worker has the next one ready, so that it
    // is the read-ahead that is measured rather than the race between it and
    // the interface thread.
    let next = |viewer: &mut Viewer, renderer: &mut Staging, t: usize| {
        show(viewer, renderer, t);
        let start = Instant::now();
        while !fast_tiff_viewer::testing::read_ahead_ready(viewer) {
            assert!(
                start.elapsed() < Duration::from_secs(20),
                "the read-ahead never answered for frame {}",
                t + 1
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    for t in 0..3 {
        next(&mut viewer, &mut renderer, t);
    }
    assert_eq!(kept_bytes(&viewer), full, "frames 1 and 2 kept");
    let before = plane_cache_stats(&viewer).expect("open");
    // Half the frames counted at leisure, half faster than any decode, when
    // a plane is kept only in exchange for one let go of.
    let faster = 3 + (TIMEPOINTS - 4) / 2;
    let n = frame_sized(|| {
        for t in 3..TIMEPOINTS - 1 {
            if t == faster {
                viewer.playback.set_fps(TOO_FAST);
            }
            next(&mut viewer, &mut renderer, t);
        }
    });
    assert_eq!(
        n,
        0,
        "frame-sized allocations over {} frames",
        TIMEPOINTS - 4
    );
    // Every plane shown kept, for one let go of: none declined.
    let stats = plane_cache_stats(&viewer).expect("open");
    let shown = ((TIMEPOINTS - 4) * CHANNELS) as u64;
    assert_eq!(stats.kept - before.kept, shown, "{stats:?}");
    assert_eq!(stats.evicted - before.evicted, shown, "{stats:?}");
    assert_eq!(stats.declined, before.declined, "{stats:?}");
    assert_eq!(kept_bytes(&viewer), full);
}

/// Playing the movie faster than it decodes, on the interface thread as the
/// parallel decode the delay latched does it: no frame left is kept in the
/// plane cache while its account has room, which would leave the next
/// decode a fresh buffer to fault in, so after the first frame none
/// allocates a buffer for a channel, as before there was a cache. At a rate
/// that leaves the decode the time, the frames left are kept.
#[test]
fn playing_faster_than_it_decodes_allocates_nothing_frame_sized_with_room_in_the_cache() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut viewer = opened();
    viewer.decode_mode = DecodeMode::Auto;
    let mut renderer = Staging::new();
    viewer.playback.set_fps(TOO_FAST);
    viewer.playback.play();
    let mut clock = 0.0;
    viewer.tick_playback(clock);
    for _ in 0..3 {
        fall_behind(&mut viewer, &mut clock);
    }
    assert!(viewer.decodes_in_parallel(), "latched");
    show(&mut viewer, &mut renderer, 0);
    let n = frame_sized(|| {
        for t in 1..TIMEPOINTS {
            fall_behind(&mut viewer, &mut clock);
            show(&mut viewer, &mut renderer, t);
        }
    });
    assert_eq!(
        n,
        0,
        "frame-sized allocations over {} frames",
        TIMEPOINTS - 1
    );
    assert_eq!(kept_bytes(&viewer), 0, "nothing kept");

    // At a frame in ten seconds, which leaves any decode the time.
    viewer.playback.set_fps(AT_LEISURE);
    show(&mut viewer, &mut renderer, 0);
    show(&mut viewer, &mut renderer, 1);
    assert_eq!(
        kept_bytes(&viewer),
        4 * PLANE_BYTES as u64,
        "frames left kept"
    );
}

/// The same through the read-ahead worker, which decodes ahead in the
/// threaded regime whether or not playback keeps up: faster than it
/// decodes, the planes of a frame shown go back to the worker's free list
/// rather than to the plane cache, and after the first frames the worker
/// decodes each into the buffers of one shown, allocating nothing
/// frame-sized.
#[cfg(feature = "threads")]
#[test]
fn playing_faster_than_the_read_ahead_decodes_allocates_nothing_frame_sized() {
    use std::time::{Duration, Instant};
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut viewer = opened();
    let mut renderer = Staging::new();
    viewer.playback.set_fps(TOO_FAST);
    viewer.playback.play();
    let mut clock = 0.0;
    viewer.tick_playback(clock);
    let next = |viewer: &mut Viewer, renderer: &mut Staging, clock: &mut f64, t: usize| {
        fall_behind(viewer, clock);
        show(viewer, renderer, t);
        let start = Instant::now();
        while !fast_tiff_viewer::testing::read_ahead_ready(viewer) {
            assert!(
                start.elapsed() < Duration::from_secs(20),
                "the read-ahead never answered for frame {}",
                t + 1
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    for t in 0..3 {
        next(&mut viewer, &mut renderer, &mut clock, t);
    }
    let n = frame_sized(|| {
        for t in 3..TIMEPOINTS - 1 {
            next(&mut viewer, &mut renderer, &mut clock, t);
        }
    });
    assert_eq!(
        n,
        0,
        "frame-sized allocations over {} frames",
        TIMEPOINTS - 4
    );
    assert_eq!(kept_bytes(&viewer), 0, "nothing kept");
}

/// A movie whose planes are borrowed from the file (uncompressed, in the
/// host's byte order) keeps nothing in the plane cache, which asks the
/// budget for nothing, and showing or playing it allocates nothing
/// plane-sized: the zero-copy path is as it was.
#[test]
fn an_uncompressed_movie_keeps_no_plane_and_allocates_nothing_plane_sized() {
    use fast_tiff_viewer::testing::plane_cache_stats;
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut viewer = Viewer::new();
    viewer
        .load_bytes(
            stack(SIDE, SIDE, TIMEPOINTS, Compression::None),
            "uncompressed.tif".into(),
        )
        .expect("the movie opens");
    viewer.decode_mode = DecodeMode::Threaded;
    let mut renderer = Staging::new();
    let n = frame_sized(|| {
        for t in (0..TIMEPOINTS).chain((0..TIMEPOINTS).rev()) {
            show(&mut viewer, &mut renderer, t);
        }
        viewer.playback.play();
        for t in 0..TIMEPOINTS {
            show(&mut viewer, &mut renderer, t);
        }
    });
    assert_eq!(n, 0, "plane-sized allocations");
    assert!(
        viewer.memory_budget().report().is_empty(),
        "{:?}",
        viewer.memory_budget()
    );
    let stats = plane_cache_stats(&viewer).expect("open");
    assert_eq!(stats.kept, 0, "{stats:?}");
}

// ------------------------------------------------------------ batch readers

/// Allocations of at least `at_least` bytes made while `f` runs, on every
/// thread.
fn allocations(at_least: usize, f: impl FnOnce()) -> usize {
    COUNT.store(0, Ordering::SeqCst);
    AT_LEAST.store(at_least, Ordering::SeqCst);
    f();
    AT_LEAST.store(usize::MAX, Ordering::SeqCst);
    COUNT.load(Ordering::SeqCst)
}

/// `planes` frames of `w` x `h` unsigned 16-bit samples, uncompressed or
/// compressed as asked, with no metadata: a movie.
fn stack(w: u32, h: u32, planes: usize, compression: Compression) -> Vec<u8> {
    let opts = WriterOptions::new(w, h, SampleType::U16).compression(compression);
    let mut wr = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    let n = (w * h) as usize;
    for plane in 0..planes {
        let px: Vec<u16> = (0..n)
            .map(|i| ((i % 1021) * 3 + plane * 17) as u16)
            .collect();
        wr.write_frame_u16(&px).unwrap();
    }
    wr.finish().unwrap().into_inner()
}

/// Building the 3D volume of a 64-plane uncompressed stack reads every plane
/// where it lies, in the file: it allocates nothing plane-sized beyond what
/// the packed volume itself is — its level 0, its mip chain, its brick
/// maxima — counted by packing an empty volume of the same layout. The build
/// used to copy every plane out of the file into a buffer of its own first.
#[test]
fn building_a_volume_of_an_uncompressed_stack_copies_no_plane() {
    use fast_tiff_viewer::scivis_render::VolumeCaps;
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // Sides not a multiple of four, so no level of the mip chain is exactly
    // a plane's size.
    let (w, h, planes) = (255u32, 253u32, 64usize);
    let plane = w as usize * h as usize * 2;
    let doc = fast_tiff_viewer::Document::from_bytes(
        stack(w, h, planes, Compression::None),
        "volume.tif".into(),
        false,
    )
    .expect("opens");
    let caps = VolumeCaps {
        max_3d_size: 2048,
        unorm16: true,
        float32: true,
        half_floats: false,
    };
    let screen = fast_tiff_viewer::PhysicalPx::UNKNOWN;
    let build =
        || fast_tiff_viewer::testing::build_volume(&doc, caps, usize::MAX, 0, screen, u64::MAX);
    let built = build().expect("built").packed;
    assert_eq!(built.layout.dims, (w, h, planes as u32), "at full size");
    let layout = built.layout.clone();
    drop(built);
    let packing = allocations(plane / 2, || {
        let mut empty = PackedVolume::new(layout);
        empty.finish();
    });
    let building = allocations(plane / 2, || {
        build();
    });
    assert_eq!(
        building, packing,
        "allocations of half a plane or more: {building} building, {packing} of them the volume's"
    );
}

/// Saving a stack decodes each frame into a buffer it keeps from batch to
/// batch, or hands the writer the file's own bytes, so once the first batch
/// is written nothing frame-sized is allocated for a frame: for an LZW
/// stack, whose frames are decoded, and for an uncompressed one, whose
/// frames are not even copied.
#[test]
fn saving_allocates_nothing_frame_sized_after_the_first_batch() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // A megabyte a frame, written by the save in Deflate strips of a quarter
    // of that: nothing the encoder allocates is half a frame.
    let (w, h, planes) = (1024u32, 512u32, 12usize);
    let frame = w as usize * h as usize * 2;
    for compression in [Compression::Lzw, Compression::None] {
        let doc = fast_tiff_viewer::Document::from_bytes(
            stack(w, h, planes, compression),
            "save.tif".into(),
            false,
        )
        .expect("opens");
        let source = fast_tiff_viewer::save::SaveSource::of(&doc);
        // Three frames a batch; counted from the first frame of the second.
        COUNT.store(0, Ordering::SeqCst);
        let mut progress = |done: f32| {
            if (done * planes as f32).round() as usize == 3 {
                AT_LEAST.store(frame / 2, Ordering::SeqCst);
            }
            true
        };
        let written = fast_tiff_viewer::testing::save_discarding(&source, frame * 3, &mut progress);
        AT_LEAST.store(usize::MAX, Ordering::SeqCst);
        let n = COUNT.load(Ordering::SeqCst);
        assert!(written.expect("saved") > 0);
        assert_eq!(
            n, 0,
            "{compression:?}: frame-sized allocations after the first batch"
        );
    }
}

// ---------------------------------------------------------- the 3D view

/// The 3D view gives back the buffers the frame on show was decoded into on
/// the interface thread with the 2D textures, where it gives those back: for
/// a volume the VRAM limit would reduce beside them, whole in their place.
/// Here the movie's volume (12 frames deep, 55 MiB with its mip chain) and
/// its frame's two 2 MiB planes, on a device with 60 MiB for the process,
/// 57 at the default limit. They are dropped, not handed to the plane
/// cache, which holds nothing more for them. Nor are they held again once a
/// frame moved on in the 3D view is decoded for its histograms: those
/// planes go to the plane cache, for the way back to that timepoint. Where
/// the volume fits beside them, as on a device with a GiB, the textures
/// stay, with the frame in them, and so do the buffers, for scrubbing on in
/// the 2D view without faulting their pages in again.
#[test]
fn the_3d_view_gives_back_the_decode_buffers_with_the_2d_textures() {
    use fast_tiff_viewer::scivis_render::pack::{TexelFormat, VolumeLayout};
    use fast_tiff_viewer::testing::inline_decode_bytes;
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dims = (SIDE, SIDE, TIMEPOINTS as u32);
    let volume = VolumeLayout::new(dims, CHANNELS, TexelFormat::Unorm16).total_bytes() as u64;
    let (total, frame) = ((60u64 << 20) * 95 / 100, (CHANNELS * PLANE_BYTES) as u64);
    assert!(total - frame < volume && volume <= total, "{volume} bytes");
    for (memory, given_back) in [(60u64 << 20, true), (1 << 30, false)] {
        let mut viewer = opened();
        let mut renderer = Staging::with_memory(memory);
        show(&mut viewer, &mut renderer, 0);
        assert_eq!(renderer.ledger.used(Class::Frame2d), frame);
        let held = inline_decode_bytes(&viewer);
        assert!(held >= CHANNELS * PLANE_BYTES, "{held} bytes decoded into");

        viewer.view_mode = fast_tiff_viewer::ViewMode::Volume;
        viewer.sync(&mut renderer, &FrameInputs::default());
        let what = format!("{} MiB for the process", memory >> 20);
        if given_back {
            assert_eq!(renderer.ledger.used(Class::Frame2d), 0, "{what}");
            assert_eq!(inline_decode_bytes(&viewer), 0, "{what}");
            assert_eq!(kept_bytes(&viewer), 0, "{what}: nor kept");
        } else {
            assert_eq!(renderer.ledger.used(Class::Frame2d), frame, "{what}");
            assert_eq!(inline_decode_bytes(&viewer), held, "{what}");
        }

        // Another frame, its histograms wanted: decoded for them in the 3D
        // view, which draws no 2D frame to bin.
        viewer.document_mut().expect("open").set_frame(1);
        let histograms = FrameInputs {
            histograms: true,
            ..FrameInputs::default()
        };
        viewer.sync(&mut renderer, &histograms);
        let doc = viewer.document().expect("open");
        let binned = doc.histograms().shown(doc).len();
        assert_eq!(binned, CHANNELS, "{what}: the frame's histograms");
        let after = inline_decode_bytes(&viewer);
        if given_back {
            assert_eq!(after, 0, "{what}: after a frame moved on in 3D");
            let kept = kept_bytes(&viewer);
            assert_eq!(kept, frame, "{what}: frame 1's planes kept");
        } else {
            assert_eq!(after, held, "{what}: after a frame moved on in 3D");
        }

        // The volume asked for is built before the next test counts what
        // is allocated: the thread it is built on is not joined.
        let start = std::time::Instant::now();
        while viewer.volume_building() || !viewer.volume_built() {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(60),
                "{what}"
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
            viewer.sync(&mut renderer, &FrameInputs::default());
        }
    }
}
