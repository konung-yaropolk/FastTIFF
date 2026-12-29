//! Internals for tests outside this crate, which see only what is `pub`: the
//! frontend's oracle tests, which check this crate against the code it
//! replaced, the built-in plugins' tests, which set up a document the way no
//! frontend can, and this crate's counting-allocator suite (`tests/alloc`),
//! which has to wait for a worker no frontend waits for, and runs a volume
//! build and a save where it can count what they allocate. Not API — hidden
//! from the docs, and nothing a frontend is meant to call. The crate's own
//! integration suites (`tests/it`) need nothing from here: they test what a
//! frontend can do, through the public API, and the internals are tested
//! beside them in the crate.
//!
//! A hidden module rather than a `testing` cargo feature, because a feature
//! would have to be turned on for every test run that needs it. Asked for
//! with `required-features`, `cargo test --workspace` and every CI step
//! naming its own features would skip those tests without a word unless
//! each one said `--features testing`; turned on by a dev-dependency, it
//! unifies into the production build of anything compiled in the same
//! `cargo test`, so it would not keep production code off it where that
//! matters either. A module that is always there costs nothing — these are
//! re-exports — and its name says what it is.

/// The zoom ladder [`View2d`](crate::view2d::View2d) steps along, which the
/// frontend's oracle checks rung for rung against the ladder it replaced.
pub use crate::view2d::zoom::ZoomLadder;

/// Whether the read-ahead worker of `viewer`'s document holds a frame decoded
/// ahead and not yet taken. The counting-allocator suite (`tests/alloc`)
/// waits on it, so that the frame it plays next is the one read ahead rather
/// than whichever of the worker and the sync got there first.
pub fn read_ahead_ready(viewer: &crate::Viewer) -> bool {
    viewer
        .document
        .as_ref()
        .and_then(|d| d.services.prefetch.as_ref())
        .is_some_and(crate::prefetch::Prefetcher::ready)
}

/// Bytes the buffers `viewer`'s view decodes the frame on show into on the
/// interface thread hold ([`InlineDecode`](crate::residency::InlineDecode)),
/// filled or not. The counting-allocator suite (`tests/alloc`) holds them to
/// nothing once the 3D view has given the 2D textures back, and to what they
/// held where it kept them.
pub fn inline_decode_bytes(viewer: &crate::Viewer) -> usize {
    viewer.residency.decode.held_bytes()
}

/// How the plane cache of `viewer`'s document has been used since the
/// document opened: what the views looked up and found in it, what they
/// kept, and what it let go of. The cache keeps the decoded planes of frames
/// shown and left, so that going back to one does not decode it again. The
/// plane cache bench (`examples/plane_cache_bench.rs`) reports its hit rate.
pub fn plane_cache_stats(viewer: &crate::Viewer) -> Option<PlaneCacheStats> {
    Some(viewer.document.as_ref()?.services.planes.stats())
}

/// How many planes `viewer`'s view has decoded on the interface thread for
/// its document, to show its frames and bin their histograms: what the
/// plane cache saves shows as planes not decoded.
pub fn planes_decoded(viewer: &crate::Viewer) -> u64 {
    viewer.residency.decode.decoded
}

pub use crate::planecache::PlaneCacheStats;

/// How the kept volumes of `viewer`'s document have been used since the
/// document opened: what the 3D view looked for and found among them, what
/// the builds kept, and what was let go of. The 3D view keeps the full
/// volumes it builds, per timepoint, so that a timepoint of a 4D stack come
/// back on show is not built again.
pub fn kept_volume_stats(viewer: &crate::Viewer) -> Option<KeptVolumeStats> {
    Some(viewer.document.as_ref()?.services.volumes.stats())
}

/// The timepoint whose volume the renderer holds for `viewer`'s 3D view,
/// whole or a preview of it; `None` while it holds none. A bench counts
/// the volumes shown while a 4D stack plays by it.
pub fn volume_timepoint(viewer: &crate::Viewer) -> Option<usize> {
    viewer.residency.volume.built_frame
}

pub use crate::volumecache::KeptVolumeStats;

/// Give the channels of `doc` these LUTs, in order, as a reinterpretation of
/// its channels does. A frontend picks a LUT from the presets; the PNG
/// exporter's tests need one of their own — pure green, say — to show that
/// each channel goes through the LUT it is displayed with.
pub fn set_luts(doc: &mut crate::Document, luts: Vec<crate::Lut>) {
    doc.display.set_luts(luts);
}

use crate::volume::Level;
/// A volume built, and what the build read and spent its time on.
pub use crate::volume::{BuildStats, BuiltVolume, Phases};

/// The 3D volume the view builds of `doc`'s timepoint `time` (of a 4D stack;
/// `0` otherwise) on a renderer with `caps`, in a generation of `budget`
/// bytes, for a screen of `screen` (its detail cap;
/// [`PhysicalPx::UNKNOWN`](crate::PhysicalPx) for none), built where this is
/// called, with what the build counted and timed. Planned beside the room
/// its preview takes where it has one (past `preview_from` bytes of the
/// file, see [`VolumeInputs::preview_from`](crate::VolumeInputs::preview_from)),
/// as the view plans it. The counting-allocator suite (`tests/alloc`)
/// measures what a build allocates, and the volume bench
/// (`examples/volume_bench.rs`) how long it takes; through the view it would
/// be built on a worker, at a time of the worker's choosing.
pub fn build_volume(
    doc: &crate::Document,
    caps: scivis_render::VolumeCaps,
    budget: usize,
    time: usize,
    screen: crate::PhysicalPx,
    preview_from: u64,
) -> Option<BuiltVolume> {
    let inputs = crate::VolumeInputs {
        screen,
        preview_from,
        ..Default::default()
    };
    let view = crate::VolumeSettings::default();
    let (reduction, _) = crate::sync::plan_levels(doc, caps, budget, &view, &inputs);
    let plan = crate::sync::plan_volume(doc, caps, time, reduction.strides, Level::Full);
    crate::volume::build_volume(&doc.tiff, &plan, &crate::worker::CancelToken::never())
        .ok()?
        .ok()
}

/// The coarse preview the view shows of `doc`'s timepoint `time` while that
/// volume ([`build_volume`], of the same arguments) builds, built where this
/// is called; `None` when the view would show none: its planes take no more
/// than `preview_from` bytes of the file (see
/// [`VolumeInputs::preview_from`](crate::VolumeInputs::preview_from)), or a
/// preview would be no smaller than the volume. The volume bench
/// (`examples/volume_bench.rs`) times it against the full build: what the
/// 3D view takes to show something, and what it takes to show all of it.
pub fn build_preview(
    doc: &crate::Document,
    caps: scivis_render::VolumeCaps,
    budget: usize,
    time: usize,
    screen: crate::PhysicalPx,
    preview_from: u64,
) -> Option<BuiltVolume> {
    let inputs = crate::VolumeInputs {
        screen,
        preview_from,
        ..Default::default()
    };
    let view = crate::VolumeSettings::default();
    let (_, strides) = crate::sync::plan_levels(doc, caps, budget, &view, &inputs);
    let plan = crate::sync::plan_volume(doc, caps, time, strides?, Level::Preview);
    crate::volume::build_volume(&doc.tiff, &plan, &crate::worker::CancelToken::never())
        .ok()?
        .ok()
}

/// A save of `source` into nothing: the file a save writes, thrown away as it
/// is written, handing the writer `batch_bytes` of frames at a time rather
/// than the save's own 64 MiB. Returns how many bytes it wrote. The
/// counting-allocator suite measures what a save allocates, which a sink
/// growing a buffer of its own would add to, and needs several batches of a
/// stack small enough to encode in a debug build.
pub fn save_discarding(
    source: &crate::save::SaveSource,
    batch_bytes: usize,
    on_progress: &mut dyn FnMut(f32) -> bool,
) -> anyhow::Result<u64> {
    /// Takes every byte, keeps none, and knows where it is: the writer seeks
    /// back to its header at the end.
    struct Discard {
        at: u64,
        len: u64,
    }
    impl std::io::Write for Discard {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.at += bytes.len() as u64;
            self.len = self.len.max(self.at);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl std::io::Seek for Discard {
        fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
            self.at = match to {
                std::io::SeekFrom::Start(at) => at,
                std::io::SeekFrom::End(by) => self.len.saturating_add_signed(by),
                std::io::SeekFrom::Current(by) => self.at.saturating_add_signed(by),
            };
            Ok(self.at)
        }
    }
    let sink = Discard { at: 0, len: 0 };
    Ok(crate::save::write_all(source, sink, on_progress, batch_bytes)?.len)
}
