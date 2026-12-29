//! 3D volume assembly for the volume view: decoding a stack (or, for a 4D
//! stack, one timepoint's Z range) into a volume packed the way the GPU holds
//! it ([`scivis_render::pack`]) — channels sharing textures, a mip chain, and
//! per-brick maxima for skipping empty space — sized to fit the GPU's
//! 3D-texture limit, a memory budget and the screen; plus a background builder
//! thread so neither the initial build nor a 4D timepoint rebuild blocks the UI.
//!
//! The build is parallel **across output slices** (rayon): each task decodes
//! the source planes behind one output slice (RGB planes share a single
//! decompression), averages them down, and writes its slab of every packed
//! texture, which are disjoint `chunks_mut` of the final buffers — no locking,
//! no reassembly pass. It writes a row at a time, through the texel format's
//! own loops ([`pack::Texel`]), and folds each row it stores into its
//! thread's brick maxima while the row is at hand, so the volume is not read
//! back for them after: only the mip chain is a pass of its own.
//!
//! A source plane the file already holds as its texture wants it — an
//! uncompressed plane in the host's byte order — is read where it lies, in
//! the file's mapping, and never copied. The rest are decoded into buffers
//! each worker thread keeps from one slice to the next, with its decode
//! scratch and a reduced slice's sums, so a build allocates per thread rather
//! than per plane.
//!
//! # How a volume is made to fit
//!
//! A stack too large for the budget is reduced by a whole number of voxels per
//! axis, the **average** of each box rather than one sample of it: point
//! sampling keeps one voxel in nine at a stride of three and drops the rest,
//! which shimmers as the view turns and loses whatever fell between samples.
//! The axis reduced first is the one whose voxels are *finest* in physical
//! units, so a stack of thin optical sections — fine in x and y, coarse in z —
//! gives up in-plane detail it has to spare before depth it has little of.
//!
//! The reduction is planned once a generation, by the sync, before the first
//! build is asked for ([`choose_strides`], [`VolumeReduction`]), and every
//! build of the generation takes its strides from the plan: every timepoint of
//! a 4D stack comes out the same size, so a step through time refills the
//! textures rather than replacing them, and what the 3D view will show, and
//! why it is less than the stack, is known before a build lands.
//!
//! The builder is a `LatestWorker` ([`crate::worker`]) over the window's own
//! stack, shared. A request for another `(generation, time, level)` replaces
//! the one waiting and cancels the build under way at its next plane, so
//! scrubbing a 4D stack skips timepoints instead of building each one, and the
//! wanted timepoint waits for a plane of the stale build rather than all of
//! it. The finished volume is posted into a result slot the UI thread polls,
//! and used only on an exact `(generation, time, level)` match, so a stale
//! build can cost work but never show wrong data.
//!
//! A full volume is kept besides, per timepoint, in the document's kept
//! volumes ([`crate::volumecache`]), by the build that made it: a timepoint
//! of a 4D stack come back on show is one upload and no build.
//!
//! # A preview first
//!
//! A stack whose planes are slow to read is shown coarse at once, then whole:
//! when the planes a volume reads come to more than
//! [`VolumeInputs::preview_from`](crate::VolumeInputs::preview_from) bytes in
//! the file, the sync asks for a [`Level::Preview`] of it first, of a fixed
//! small size ([`preview_strides`]), shows that, and then asks for the
//! [`Level::Full`] volume, which replaces it. A preview reads one source plane
//! in every [`PREVIEW_DEPTH_STEP`] along the depth (the middle one of each
//! output slice's box, not their average) and averages each of those in x and
//! y as the full volume does, so it costs a fraction of the full pass, and the
//! full pass itself is the build it was without one, to the bit. The two are on
//! the GPU together while the full volume is handed over, so the full volume is
//! planned to the budget less the room a preview may take ([`preview_room`]).
//! Where the
//! file is stored in strips a few rows each, a preview reduced several strips
//! in y decodes only the first strip of each box ([`Crop::Sampled`]) and
//! averages that.
//!
//! # Without threads
//!
//! A browser has no thread to build on, so there the view builds the volume
//! itself, a share of it a frame: the build is a [`VolumeBuild`], whose
//! [`step`](VolumeBuild::step) reads a few source planes, or builds a slab of
//! the mip chain, and leaves the rest for the next sync, so that entering 3D
//! is a run of short frames rather than one that holds the page for the
//! whole build. A share is counted in work units ([`StepBudget`]), not time:
//! the viewer has no clock, and a browser's `std::time::Instant` panics. The
//! background builder runs the same [`VolumeBuild`], all of it in one step,
//! its slices across cores, and a volume is the same to the bit whichever way
//! it was built.

use crate::planecache::LayoutPlanes;
use crate::prefetch::{decode_having, decode_jobs, ChannelBufs, ChannelJob, ReadScratch, Samples};
use crate::units::SampleUnits;
use crate::volumecache::VolumeCache;
use crate::worker::{CancelToken, Cancelled, LatestWorker, Unclaimed};
use fast_tiff_lib::{Compression, Crop, TiffStack};
#[cfg(feature = "threads")]
use rayon::prelude::*;
use scivis_render::pack::{self, BrickMaxima, PackedVolume, TexelFormat, VolumeLayout};
use scivis_render::{ChannelKind, MAX_CHANNELS};
use std::sync::Arc;

/// The GPU memory a volume may take at the default VRAM limit when the
/// driver cannot say how much there is: the GPU memory ledger's total then
/// (see `sync::set_gpu_total`), of which the volume may have all but what
/// the rest of the renderer holds. Every level of every packed texture counts
/// against it.
pub(crate) const DEFAULT_VOLUME_BUDGET: usize =
    scivis_render::budget::GpuLedger::DEFAULT_TOTAL as usize;

/// The least a budget is cut to by retries after the GPU ran out of memory:
/// below this there is no volume worth showing.
pub(crate) const MIN_VOLUME_BUDGET: usize = 32 << 20;

/// The packed volume is built in RAM before upload. Leave half the available
/// RAM for parallel slice decoding, staging, and other programs. On 32-bit
/// hosts the file and the volume must also share a small address space.
pub(crate) fn ram_limit(available: Option<u64>) -> usize {
    let address_limit = if usize::BITS == 32 {
        1 << 30
    } else {
        isize::MAX as usize
    };
    available.map_or(address_limit, |free| {
        (free / 2).min(address_limit as u64) as usize
    })
}

/// A built volume, packed for upload, and what building it took.
pub struct BuiltVolume {
    pub packed: PackedVolume,
    pub stats: BuildStats,
}

/// A volume for the view to hand to the renderer: one a build just made, in
/// the `Arc` the document's kept volumes share where it is a full one
/// ([`VolumeCache::deposit`](crate::volumecache::VolumeCache::deposit)), or
/// one kept from before.
pub(crate) struct Landed {
    pub(crate) packed: Arc<PackedVolume>,
    /// What building it took; `None` for a volume kept from before, which
    /// was not built for this.
    pub(crate) stats: Option<BuildStats>,
}

/// Bytes of packed volumes handed to a thread of their own to be freed
/// ([`let_go`]) and not freed yet: RAM a volume planned meanwhile can count
/// on, which the system does not yet say is free.
static LETTING_GO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Let go of a packed volume the view is done with, where that costs the
/// frame nothing: on a thread of its own, where there are threads, when
/// this is the last handle on it. Giving the memory of a large one back to
/// the system is no small thing, 64 ms for 768 MB on Windows, a frame and
/// more of the interface thread's. Until that thread has freed it, its
/// bytes are counted in [`letting_go`].
pub(crate) fn let_go(volume: Arc<PackedVolume>) {
    #[cfg(feature = "threads")]
    {
        use std::sync::atomic::Ordering;
        // Not for a volume a thread costs more than, nor for one held
        // elsewhere still (the kept volumes, say), where only a count goes
        // down.
        const WORTH_A_THREAD: usize = 16 << 20;
        if Arc::strong_count(&volume) == 1 && volume.layout.total_bytes() >= WORTH_A_THREAD {
            let bytes = crate::volumecache::held_bytes(&volume);
            LETTING_GO.fetch_add(bytes, Ordering::Relaxed);
            let freed = move || {
                drop(volume);
                LETTING_GO.fetch_sub(bytes, Ordering::Relaxed);
            };
            // A thread that cannot be had drops it with the closure, here,
            // without running it.
            let started = std::thread::Builder::new()
                .name("volume release".into())
                .spawn(freed);
            if started.is_err() {
                LETTING_GO.fetch_sub(bytes, Ordering::Relaxed);
            }
            return;
        }
    }
    drop(volume);
}

/// Bytes of volumes being freed on threads of their own ([`let_go`]).
pub(crate) fn letting_go() -> u64 {
    LETTING_GO.load(std::sync::atomic::Ordering::Relaxed)
}

/// What a volume build read, decoded and spent its time on: what tells
/// whether entering 3D waits on the decoder or on the packing.
///
/// Whether it waits on the file is told only for the planes it decodes. A
/// plane the file already holds as its texture wants it (uncompressed, in the
/// host's byte order) is borrowed where it lies, in the file's mapping, and
/// its pages are read off the file only as it is averaged and encoded: those
/// reads are timed in [`Phases::reduce_encode`], not [`Phases::decode`], and
/// [`bytes_borrowed`](Self::bytes_borrowed) says how much of a build they
/// are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BuildStats {
    /// IFDs read, one per IFD per source plane: an RGB frame's channels are
    /// planes of one IFD and read together, so they count once.
    pub ifd_reads: u64,
    /// Bytes of samples decoded into buffers. A plane the file already holds
    /// as its texture wants it is borrowed instead and adds nothing, so an
    /// uncompressed stack in the host's byte order decodes none.
    pub bytes_decoded: u64,
    /// Bytes of samples borrowed where they lie in the file, rather than
    /// decoded: read off it lazily, as they are averaged and encoded.
    pub bytes_borrowed: u64,
    /// Bytes of samples the 2D view had decoded already, read from the
    /// document's plane cache rather than from the file. Their IFDs are not
    /// read, and not counted in [`ifd_reads`](Self::ifd_reads).
    pub bytes_kept: u64,
    /// Where the time went; `None` in a browser, where there is no clock to
    /// read (`std::time::Instant::now` panics on `wasm32-unknown-unknown`).
    pub phases: Option<Phases>,
}

/// The time a volume build spent in each of its phases.
///
/// The first two are summed over the threads that did the work, so on a
/// build across cores they add up to more than its wall time; their ratio is
/// how that wall time divides between them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Phases {
    /// Reading out of the file the source planes that are decoded, and
    /// decoding them. A plane borrowed where it lies in the file's mapping
    /// ([`BuildStats::bytes_borrowed`]) costs nothing here: the read hands
    /// it over untouched.
    pub decode: std::time::Duration,
    /// Averaging the planes down (when reduced), encoding them as texels,
    /// and folding each row stored into the brick maxima; and for a borrowed
    /// plane, reading it off the file too, its pages being first touched
    /// here — from the OS's cache, or from the disk.
    pub reduce_encode: std::time::Duration,
    /// The mip chain, a pass over the whole volume after the rest, and
    /// merging the brick maxima each thread folded. Wall time.
    pub finish: std::time::Duration,
}

/// How a volume is reduced to fit, planned once a generation and kept for
/// every timepoint of it: what the 3D view shows of the stack, and why that
/// is not all of it. [`Viewer::volume_reduction`](crate::Viewer::volume_reduction)
/// gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VolumeReduction {
    /// The volume's voxels along x, y and depth.
    pub dims: (u32, u32, u32),
    /// How many of the stack's voxels each of its voxels averages, along
    /// each axis: `(1, 1, 1)` at full size.
    pub strides: (u32, u32, u32),
    /// What made it smaller than the stack, if anything did.
    pub cause: ReductionCause,
}

/// Why a volume is smaller than the stack, the tightest reason first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReductionCause {
    /// It is not: every voxel of the stack is in it.
    None,
    /// No axis keeps more voxels than twice the screen's longest side, or
    /// 2048 where that is more. By design, and not worth a word: the detail
    /// given up is detail the screen could not have shown.
    Screen,
    /// The GPU's 3D textures are smaller than the screen would have used.
    TextureLimit,
    /// The GPU memory the volume may take ran out first: the VRAM limit's
    /// share ([`VramShare`](crate::roi::VramShare)) of what the driver
    /// reports free, or of a fixed figure where it cannot say.
    Budget,
    /// The RAM the volume is built in ran out first: it is packed in memory
    /// before it is uploaded, in no more than half of what the system
    /// reports free.
    HostMemory,
    /// The GPU ran out of memory for a larger volume, and this one was
    /// planned again at no more than half the size that failed.
    OutOfMemory,
}

impl ReductionCause {
    /// Whether the user is shown less than the screen could have shown, which
    /// is worth saying ([`VolumeNote::Subsampled`](crate::VolumeNote)).
    pub fn worth_a_notice(self) -> bool {
        !matches!(self, ReductionCause::None | ReductionCause::Screen)
    }
}

/// The most voxels a volume keeps along any axis for `screen` (no cap when
/// the frontend cannot tell its size): twice the screen's longest side, so a
/// view zoomed in twofold is still sharp, and never under 2048.
pub(crate) fn detail_cap(screen: crate::screen::PhysicalPx) -> u32 {
    match screen.longest_side() {
        0 => u32::MAX,
        side => side.saturating_mul(2).max(2048),
    }
}

/// Everything the builder needs besides the file itself. Dimensions come from
/// the app's (possibly manually overridden) metadata, not the worker's own
/// parse, so a channels/frames swap in the UI is honored by background builds.
#[derive(Clone)]
pub(crate) struct VolumePlan {
    /// Each channel's units, which say both how it decodes (its kind) and how
    /// its samples are normalized into the volume
    /// ([`SampleUnits::volume_affine`]).
    pub units: Vec<SampleUnits>,
    pub rgb: bool,
    pub channels: usize,
    pub slices: usize,
    pub frames: usize,
    /// Timepoint to build in the 4D (`slices > 1`) case; ignored otherwise.
    pub time: usize,
    /// How the renderer stores the volume's samples.
    pub format: TexelFormat,
    /// How many source voxels each voxel of the volume averages along each
    /// axis: [`VolumeReduction::strides`], planned once a generation so that
    /// every timepoint of it is built the same size. A preview's
    /// ([`preview_strides`]) reads one plane of each box along the depth.
    pub strides: (u32, u32, u32),
    /// The full volume, or a preview of it.
    pub level: Level,
    /// The document's plane cache, under the channel layout the plan is of:
    /// a plane of a full build the 2D view decoded already is read from
    /// there. Nothing is kept there by a build. `None` reads every plane.
    pub planes: Option<LayoutPlanes>,
}

impl VolumePlan {
    /// How many volumes the stack has, one a timepoint: its timepoints in
    /// the 4D case, and one otherwise, whose depth is the frame axis.
    pub(crate) fn timepoints(&self) -> usize {
        match self.slices > 1 {
            true => self.frames.max(1),
            false => 1,
        }
    }
}

/// Which pass over a stack a volume build is: see [the module
/// docs](self#a-preview-first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Level {
    /// A coarse placeholder, shown while the full volume builds: one source
    /// plane of each output slice's box along the depth, averaged in x and
    /// y, at [`preview_strides`]. Never kept once the full volume is up,
    /// nor among the document's kept volumes ([`crate::volumecache`]).
    Preview,
    /// The volume the view is planned to show: every source voxel of each
    /// box averaged, at the generation's strides.
    Full,
}

/// What a volume build is asked for and answered under: the generation it is
/// of, the timepoint, and which pass.
pub(crate) type BuildKey = (u64, usize, Level);

/// The most a preview takes on the GPU, every level of every texture, when
/// an eighth of the budget is more ([`preview_room`]): small enough that
/// it is built in a fraction of the full pass and handed to the GPU in one
/// sync (32 MiB is a browser's share a sync), large enough to show the
/// stack's shape: 512 x 683 x 32 of a 2048 x 2048 x 256 16-bit stack.
pub(crate) const PREVIEW_BYTES: usize = 32 << 20;

/// The most a preview of a generation of `budget` bytes takes on the GPU,
/// every level of every texture: [`PREVIEW_BYTES`], or an eighth of the
/// budget where that is less. The full volume is planned to the rest of the
/// budget, as the two are on the GPU together while the full volume is
/// handed over beside its preview (see `sync::plan_levels`).
pub(crate) fn preview_room(budget: usize) -> usize {
    PREVIEW_BYTES.min(budget / 8)
}

/// A preview reads one source plane in this many along the depth
/// ([`preview_strides`]): its reads are at most this fraction of the full
/// pass's. Measured on a 2048 x 2048 x 256 16-bit LZW stack, 16 threads,
/// whose full volume took 1.7 s: a preview reading one plane in 4 took
/// 0.42 s, in 8 0.2 s, and in 16 0.19 s, hardly sooner on a busy machine,
/// for half the slices.
pub(crate) const PREVIEW_DEPTH_STEP: u32 = 8;

/// The strides of the preview of a volume of `dims` voxels with `channels`
/// channels stored as `format`, in a generation of `budget` bytes:
/// [`choose_strides`] at the generation's [`preview_room`], of a depth
/// [`PREVIEW_DEPTH_STEP`] times shallower, so that
/// its depth stride, in source planes, is a multiple of that, and its x and
/// y are reduced until its voxels are about as coarse as that makes them
/// (`scale`) and it fits. `None` when a preview would show nothing the full
/// volume does not: it is no smaller than `full`, the full volume's own
/// reduction, or is less than two slices deep.
pub(crate) fn preview_strides(
    dims: (u32, u32, u32),
    channels: usize,
    format: TexelFormat,
    budget: usize,
    scale: [f32; 3],
    (max_dim, detail_cap): (u32, u32),
    full: &VolumeReduction,
) -> Option<(u32, u32, u32)> {
    let k = PREVIEW_DEPTH_STEP;
    let bytes = preview_room(budget);
    let shallow = (dims.0, dims.1, dims.2.div_ceil(k));
    let [sx, sy, sz] = scale.map(|s| if s.is_finite() && s > 0.0 { s } else { 1.0 });
    let r = choose_strides(
        shallow,
        channels,
        format,
        bytes,
        [sx, sy, sz * k as f32],
        max_dim,
        detail_cap,
    );
    let strides = (r.strides.0, r.strides.1, r.strides.2 * k);
    let out = (
        dims.0.div_ceil(strides.0),
        dims.1.div_ceil(strides.1),
        dims.2.div_ceil(strides.2),
    );
    let size = |dims| VolumeLayout::new(dims, channels, format).total_bytes();
    let worth = out.2 >= 2 && size(out) < size(full.dims);
    worth.then_some(strides)
}

/// What the planes `plan`'s volume reads of `tiff` take in the file: the
/// bytes of each IFD's pieces as stored where it is compressed, and of its
/// samples decoded where it is not. What decides whether the volume is
/// previewed first ([`VolumeInputs::preview_from`](crate::VolumeInputs)):
/// the bytes a build has to decompress, or page in from the file, rather
/// than how long that took on some machine. Saturating, as the counts are
/// the file's.
pub(crate) fn source_bytes(tiff: &TiffStack, plan: &VolumePlan) -> u64 {
    let slices = plan.slices.max(1);
    let (depth, time) = if slices > 1 {
        (slices, Some(plan.time))
    } else {
        (plan.frames.max(1), None)
    };
    let dims = crate::display::Dims {
        channels: plan.channels.max(1),
        slices,
        frames: plan.frames.max(1),
    };
    let n = plan.units.len().min(MAX_CHANNELS);
    let mut total = 0u64;
    let mut last = None;
    for k in 0..depth {
        let (t, z) = time.map_or((k, 0), |t| (t, k));
        for c in 0..n {
            let (ifd, _) = crate::dimensions::plane_index(dims, plan.rgb, c, z, t);
            // An RGB frame's channels are planes of one IFD, read together.
            if last == Some(ifd) {
                continue;
            }
            last = Some(ifd);
            let Some(info) = tiff.frames.get(ifd) else {
                continue;
            };
            let bytes = if info.compression == Compression::None {
                info.decoded_len().map_or(0, |b| b as u64)
            } else {
                info.strip_byte_counts
                    .iter()
                    .fold(0u64, |acc, &b| acc.saturating_add(b))
            };
            total = total.saturating_add(bytes);
        }
    }
    total
}

/// How to reduce a volume of `dims` voxels with `channels` channels stored as
/// `format`, and why: how many source voxels per output voxel along each
/// axis, the volume that leaves, and what made it smaller than the stack.
///
/// Starts from the smallest strides the per-axis texture limit `max_dim` and
/// the detail cap allow, then grows one stride at a time until the packed
/// volume, its mip chain included, fits `budget`: always the stride of the
/// axis whose output voxels are physically finest (`stride × scale`), the
/// larger output winning a tie, and never one already down to a single voxel.
///
/// The cause is the tightest of the three: [`ReductionCause::Budget`] if a
/// stride had to grow (or not even one voxel fits), else
/// [`ReductionCause::TextureLimit`] if the texture limit asked more of some
/// axis than the detail cap did, else [`ReductionCause::Screen`] if the detail
/// cap reduced anything at all. Which of the budget's limits it was is for
/// the caller to say, which knows them.
pub(crate) fn choose_strides(
    dims: (u32, u32, u32),
    channels: usize,
    format: TexelFormat,
    budget: usize,
    scale: [f32; 3],
    max_dim: u32,
    detail_cap: u32,
) -> VolumeReduction {
    let dims = [dims.0.max(1), dims.1.max(1), dims.2.max(1)];
    let strides_for = |limit: u32| dims.map(|d| d.div_ceil(limit.max(64)).max(1));
    let (by_texture, by_screen) = (strides_for(max_dim), strides_for(detail_cap));
    let start: [u32; 3] = std::array::from_fn(|i| by_texture[i].max(by_screen[i]));
    let mut stride = start;
    let voxel_bytes = VolumeLayout::new((1, 1, 1), channels, format).total_bytes();
    let voxel_limit = (budget / voxel_bytes) as u128;
    if voxel_limit == 0 {
        // Not even one voxel fits: the sync says so rather than building
        // (see [`fits_a_voxel`]).
        return VolumeReduction {
            dims: (1, 1, 1),
            strides: (dims[0], dims[1], dims[2]),
            cause: ReductionCause::Budget,
        };
    }
    let scale = scale.map(|s| if s.is_finite() && s > 0.0 { s } else { 1.0 });
    let out = |stride: [u32; 3]| [0, 1, 2].map(|i| dims[i].div_ceil(stride[i]));
    loop {
        let out = out(stride);
        // A thin volume can reach one voxel on one axis before the other
        // axes stop shrinking. Count each actual mip level. Use wide math
        // because even a rejected candidate can exceed the address space.
        let levels = pack::mip_levels((out[0], out[1], out[2]));
        let voxels: u128 = (0..levels)
            .map(|level| {
                out.iter()
                    .map(|&d| u128::from((d >> level).max(1)))
                    .product::<u128>()
            })
            .sum();
        if voxels <= voxel_limit {
            break;
        }
        let pick = (0..3).filter(|&i| out[i] > 1).min_by(|&a, &b| {
            let (va, vb) = (stride[a] as f32 * scale[a], stride[b] as f32 * scale[b]);
            va.total_cmp(&vb).then(out[b].cmp(&out[a]))
        });
        match pick {
            Some(i) => stride[i] += 1,
            // One voxel on every axis: nothing left to give.
            None => break,
        }
    }
    let cause = if stride != start {
        ReductionCause::Budget
    } else if (0..3).any(|i| by_texture[i] > by_screen[i]) {
        ReductionCause::TextureLimit
    } else if start != [1; 3] {
        ReductionCause::Screen
    } else {
        ReductionCause::None
    };
    let [w, h, d] = out(stride);
    VolumeReduction {
        dims: (w, h, d),
        strides: (stride[0], stride[1], stride[2]),
        cause,
    }
}

/// Whether `budget` bytes hold the smallest volume there is of `channels`
/// channels stored as `format`: one voxel, one mip level. Below it
/// [`choose_strides`] has nothing to give, and nothing is built.
pub(crate) fn fits_a_voxel(budget: usize, channels: usize, format: TexelFormat) -> bool {
    budget >= VolumeLayout::new((1, 1, 1), channels, format).total_bytes()
}

/// A source plane read costs a work unit ([`StepBudget::Units`]) per this
/// many samples it reads, every channel's at that depth, and one at least: a
/// 1024 x 1024 plane is four.
pub(crate) const UNIT_SAMPLES: u64 = 1 << 18;

/// A slab of the mip chain costs a work unit per this many components of
/// the level above it that it reads ([`PackedVolume::mip_step`]), and one at
/// least. More than a plane's unit: a component of the mip chain is decoded
/// and compared, where a sample of a source plane is read out of the file,
/// decoded, and averaged or encoded.
pub(crate) const MIP_UNIT_COMPONENTS: u64 = 1 << 20;

/// What a slab of the mip chain that reads `components` components of the
/// level above it costs, in work units.
fn mip_cost(components: u64) -> u64 {
    components.div_ceil(MIP_UNIT_COMPONENTS).max(1)
}

/// How much of a volume build one [`VolumeBuild::step`] may do.
///
/// Work, not time: the viewer has no clock of its own, and in a browser,
/// where a build is stepped, `std::time::Instant` is not there to read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepBudget {
    /// The rest of the build, in this call, across cores where there are
    /// threads: the background builder's.
    All,
    /// About this many work units: a source plane read costs one per
    /// [`UNIT_SAMPLES`] samples, a slab of the mip chain one per
    /// [`MIP_UNIT_COMPONENTS`] components it reads. A step does at least one
    /// plane or one slice of the mip chain whatever it costs, so it always
    /// moves the build on, and stops before one that would take it past the
    /// budget.
    Units(u32),
}

/// Where a [`VolumeBuild::step`] left the build.
pub(crate) enum Step {
    /// There is more to do: step it again.
    Working,
    /// Built: the volume, and what building it took.
    Ready(BuiltVolume),
    /// It cannot be built, for the reason given — a plane that does not
    /// decode, or a stack with no volume in it. Stepping it again changes
    /// nothing.
    Failed(String),
}

/// A volume being built: [`build_volume`]'s work, resumable.
///
/// Level 0 is written an output slice at a time, each the average of the
/// source planes behind it, then the mip chain is built from it a level at
/// a time. [`step`](Self::step) does as much of that as its [`StepBudget`]
/// allows and says where it got to. Given [`StepBudget::All`] it is the
/// parallel pass the background builder runs, the slices shared out across
/// cores; given [`StepBudget::Units`] it reads a few source planes on the
/// calling thread, one after the other, and leaves the rest for the next
/// call, which is how a browser, with no thread to build on, builds a volume
/// a frame's share at a time instead of holding the page until it is done.
/// The volume is the same to the bit however it was stepped: each output
/// slice is made from its own source planes alone, in the same order, and
/// so is each slice of the mip chain from the level above it.
pub(crate) struct VolumeBuild {
    shape: Shape,
    /// The volume being written; `None` once it has been handed over, or
    /// given up on.
    packed: Option<PackedVolume>,
    stage: Stage,
    /// The brick maxima folded by the slices' workers, merged as each is
    /// done with ([`SliceWork::bricks`]).
    bricks: BrickMaxima,
    /// What the workers done with counted.
    tally: Tally,
    /// Time spent on the mip chain and on merging the maxima.
    finish: std::time::Duration,
}

/// Where a [`VolumeBuild`] has got to.
enum Stage {
    /// Level 0 is being written: output slice `oz` is next, `read` of its
    /// source planes already added into `work`'s sums by an earlier step.
    /// `work` is what a build stepped on one thread keeps from step to step;
    /// `None` until such a step needs one. Boxed: its buffers' handles and
    /// brick grid are some hundreds of bytes, which the other stages need not
    /// carry.
    Slices {
        oz: u32,
        read: u32,
        work: Option<Box<SliceWork>>,
    },
    /// Level 0 is written and its brick maxima taken: the mip chain, from
    /// where the cursor says.
    Mips(pack::MipCursor),
    /// Handed over, failed or cancelled: nothing more to do.
    Over,
}

/// What a [`VolumeBuild`] makes of its [`VolumePlan`]: which source planes
/// each output slice averages, and how their samples become texels.
struct Shape {
    layout: VolumeLayout,
    /// A source plane's width and height.
    src: (u32, u32),
    /// Source planes along the volume's depth.
    depth: u32,
    strides: (u32, u32, u32),
    /// At full size: samples go straight into the slab, with no sums.
    direct: bool,
    /// The timepoint whose Z range is the depth, in 4D; `None` when the
    /// depth is the frame axis.
    time: Option<usize>,
    dims: crate::display::Dims,
    rgb: bool,
    kinds: Vec<ChannelKind>,
    affines: Vec<(f32, f32)>,
    /// Per channel, the magnitude its stored values saturate at
    /// ([`SampleUnits::volume_limit`]).
    limits: Vec<Option<f32>>,
    /// What reading the planes of one depth, every channel's, costs in
    /// work units: of the rows decoded of each, all of them unless
    /// [`sampled`](Self::sampled).
    read_cost: u64,
    /// A preview's: each output slice reads one source plane, the middle one
    /// of its box along the depth, rather than averaging all of them.
    one_plane_a_slice: bool,
    /// The strips a preview decodes of each plane, when it reads only some
    /// of them; `None` when it reads all of every plane.
    sampled: Option<SampledRows>,
    /// Where a whole plane the 2D view decoded already is read from
    /// ([`VolumePlan::planes`]).
    planes: Option<LayoutPlanes>,
}

/// The strips of each plane a preview decodes: the first of each output
/// row's box, where a box is several strips tall ([`Crop::Sampled`]). Each
/// output row averages the rows of its strip, rather than all of its box.
struct SampledRows {
    crop: Crop,
    /// The rows of a strip: each output row's, in the decoded plane.
    rows_per_strip: u32,
    /// The rows a plane decodes to.
    height: u32,
}

impl SampledRows {
    /// The strips to decode of planes of `height` rows stored as `frame`
    /// is, reduced `stride` rows to an output row, or `None` when that reads
    /// every strip, or the strips do not line up with the boxes
    /// (`crate::window::step_for`).
    fn new(frame: &fast_tiff_lib::FrameInfo, height: u32, stride: u32) -> Option<Self> {
        let step = crate::window::step_for(frame, stride)?;
        let per = frame.rows_per_strip.max(1);
        // The strip at the top of each box: the last may be short, where the
        // plane ends inside it.
        let boxes = height.div_ceil(stride);
        let last = (height - (boxes - 1) * stride).min(per);
        Some(SampledRows {
            crop: Crop::Sampled {
                rows: 0..height,
                step,
            },
            rows_per_strip: per,
            height: (boxes - 1) * per + last,
        })
    }
}

impl VolumeBuild {
    /// A build of `plan`'s volume of `tiff`, nothing of it done yet: no
    /// plane is read, and no memory taken for the volume, until
    /// [`step`](Self::step). `Err` with the reason when the stack has no
    /// volume to build: no planes, no channels, or fewer than two planes
    /// deep.
    ///
    /// The first step gives level 0 its memory, the way that step writes
    /// it. Across cores ([`StepBudget::All`]) the slices are written in any
    /// order, so all of it at once, zeroed by the allocator: pages the system
    /// hands over zeroed, and touched only as they are written. A step at a
    /// time ([`StepBudget::Units`]) writes the slices in order, so it is
    /// reserved, and zeroed a slice at a time as the slices are reached: in
    /// a browser, memory the allocator had already used must be cleared
    /// before it is handed over zeroed, which for a volume of half a
    /// gigabyte held the first step for a tenth of a second.
    pub(crate) fn new(tiff: &TiffStack, plan: &VolumePlan) -> Result<Self, String> {
        let Some(f0) = tiff.frames.first() else {
            return Err("the stack has no planes".into());
        };
        let (w, h) = (f0.width, f0.height);
        let slices = plan.slices.max(1);
        let channels = plan.channels.max(1);
        let is_4d = slices > 1;
        // Depth axis: Z at the current timepoint (4D) or the whole frame axis.
        let depth = if is_4d {
            slices as u32
        } else {
            plan.frames.max(1) as u32
        };
        let n = plan.units.len().min(MAX_CHANNELS);
        if w == 0 || h == 0 || n == 0 {
            return Err("the stack has no samples to build a volume of".into());
        }
        if depth < 2 {
            return Err("a volume needs at least two planes of depth".into());
        }
        let (sx, sy, sz) = plan.strides;
        let strides = (sx.max(1), sy.max(1), sz.max(1));
        let out = |n: u32, s: u32| n.div_ceil(s);
        let dims = (out(w, strides.0), out(h, strides.1), out(depth, strides.2));
        let layout = VolumeLayout::new(dims, n, plan.format);
        let preview = plan.level == Level::Preview;
        let sampled = preview
            .then(|| SampledRows::new(f0, h, strides.1))
            .flatten();
        // A plane's read is paid for by the rows it decodes: a preview that
        // decodes a strip of each box reads that many, not the plane's.
        let rows = sampled.as_ref().map_or(h, |s| s.height);
        let samples = w as u64 * rows as u64 * n as u64;
        let shape = Shape {
            src: (w, h),
            depth,
            strides,
            direct: strides == (1, 1, 1),
            time: is_4d.then_some(plan.time),
            dims: crate::display::Dims {
                channels,
                slices,
                frames: plan.frames.max(1),
            },
            rgb: plan.rgb,
            kinds: plan.units[..n].iter().map(|u| u.kind()).collect(),
            affines: plan.units[..n].iter().map(|u| u.volume_affine()).collect(),
            limits: plan.units[..n]
                .iter()
                .map(|u| u.volume_limit(plan.format))
                .collect(),
            read_cost: samples.div_ceil(UNIT_SAMPLES).max(1),
            one_plane_a_slice: preview,
            sampled,
            planes: plan.planes.clone(),
            layout,
        };
        Ok(VolumeBuild {
            packed: Some(PackedVolume {
                layout: shape.layout.clone(),
                // Level 0 of every texture, empty until the first step.
                levels: shape
                    .layout
                    .textures
                    .iter()
                    .map(|_| vec![Vec::new()])
                    .collect(),
                bricks: BrickMaxima::empty((1, 1, 1), 0),
            }),
            bricks: BrickMaxima::empty(shape.layout.dims, n),
            shape,
            stage: Stage::Slices {
                oz: 0,
                read: 0,
                work: None,
            },
            tally: Tally::default(),
            finish: std::time::Duration::ZERO,
        })
    }

    /// Do as much of the build as `budget` allows, reading `tiff`, the
    /// stack it was made for.
    ///
    /// `cancel` is asked before each source plane is read — once per output
    /// slice, and per plane of the several a reduced slice averages — and
    /// before the mip chain is started. Once it says stop, every task still
    /// running finishes the plane it is on, the half-built volume is
    /// dropped, and the result is [`Cancelled`]. Inline callers pass
    /// [`CancelToken::never`].
    pub(crate) fn step(
        &mut self,
        tiff: &TiffStack,
        cancel: &CancelToken,
        budget: StepBudget,
    ) -> Result<Step, Cancelled> {
        let done = match budget {
            StepBudget::All => self.run_all(tiff, cancel),
            StepBudget::Units(n) => self.run_units(tiff, cancel, n.max(1) as u64),
        };
        let done = match done {
            Ok(done) => done,
            Err(e) => {
                self.stage = Stage::Over;
                self.packed = None;
                if e.is::<Cancelled>() {
                    return Err(Cancelled);
                }
                log::warn!("volume build failed: {e:#}");
                return Ok(Step::Failed(format!(
                    "the volume could not be built: {e:#}"
                )));
            }
        };
        if !done {
            return Ok(Step::Working);
        }
        self.stage = Stage::Over;
        let stats = self.stats();
        Ok(match self.packed.take() {
            Some(packed) => Step::Ready(BuiltVolume { packed, stats }),
            None => Step::Failed("the volume was already handed over".into()),
        })
    }

    /// What the build has read, decoded and spent so far; all of it once it
    /// is [ready](Step::Ready).
    pub(crate) fn stats(&self) -> BuildStats {
        let mut tally = self.tally;
        if let Stage::Slices {
            work: Some(work), ..
        } = &self.stage
        {
            tally = tally + work.tally;
        }
        BuildStats {
            ifd_reads: tally.ifd_reads,
            bytes_decoded: tally.bytes_decoded,
            bytes_borrowed: tally.bytes_borrowed,
            bytes_kept: tally.bytes_kept,
            phases: Lap::CLOCKED.then_some(Phases {
                decode: tally.decode,
                reduce_encode: tally.reduce_encode,
                finish: self.finish,
            }),
        }
    }

    /// The rest of the build: the slices left shared out across cores (one
    /// after another without threads), after the one an earlier step left
    /// half read, then the whole of the mip chain left. Whether it is done,
    /// which it is unless there was nothing to do it to.
    fn run_all(&mut self, tiff: &TiffStack, cancel: &CancelToken) -> anyhow::Result<bool> {
        let VolumeBuild {
            shape,
            packed,
            stage,
            bricks,
            tally,
            finish,
        } = self;
        let Some(packed) = packed.as_mut() else {
            anyhow::bail!("the build is over");
        };
        if let Stage::Slices { oz, read, work } = stage {
            whole_level0(packed);
            if *read > 0 {
                // A slice an earlier step started, from where it stopped.
                let work = work.get_or_insert_with(|| Box::new(shape.new_work()));
                let mut slabs = slabs_of(packed, *oz);
                let (from, to) = shape.source_planes(*oz);
                let mut lap = Lap::start();
                for k in from + *read..to {
                    cancel.check()?;
                    work.read_plane(shape, tiff, &mut slabs, *oz, k, &mut lap)?;
                }
                work.close_slice(shape, &mut slabs, *oz, &mut lap);
                *oz += 1;
                *read = 0;
            }
            let idle: Vec<SliceWork> = work.take().into_iter().map(|work| *work).collect();
            let works = shape.write_slices(tiff, cancel, packed, *oz, idle)?;
            // The mip chain is a pass over the whole volume; the brick maxima
            // were folded as the slices were written, a grid a thread, merged
            // here in whatever order the threads gave their grids back
            // (`set_bricks` makes the result the same bits whatever the order).
            cancel.check()?;
            let mut lap = Lap::start();
            for work in works {
                bricks.merge(&work.bricks);
                *tally = *tally + work.tally;
            }
            let all = std::mem::replace(bricks, BrickMaxima::empty((1, 1, 1), 0));
            packed.set_bricks(all);
            *stage = Stage::Mips(pack::MipCursor::default());
            *finish += lap.lap();
        }
        let Stage::Mips(at) = stage else {
            anyhow::bail!("the build is over");
        };
        let mut lap = Lap::start();
        while !at.done(&packed.layout) {
            packed.mip_step(at, None);
        }
        *finish += lap.lap();
        Ok(true)
    }

    /// About `units` work units of the build, on this thread: source planes
    /// in order, then slabs of the mip chain ([`StepBudget::Units`]). Whether
    /// it is done.
    fn run_units(
        &mut self,
        tiff: &TiffStack,
        cancel: &CancelToken,
        units: u64,
    ) -> anyhow::Result<bool> {
        let VolumeBuild {
            shape,
            packed,
            stage,
            bricks,
            tally,
            finish,
        } = self;
        let Some(packed) = packed.as_mut() else {
            anyhow::bail!("the build is over");
        };
        let mut spent = 0u64;
        loop {
            match stage {
                Stage::Slices { oz, read, work } => {
                    if *oz == shape.layout.dims.2 {
                        // Level 0 is written: on to the mip chain.
                        cancel.check()?;
                        let mut lap = Lap::start();
                        if let Some(work) = work.take() {
                            bricks.merge(&work.bricks);
                            *tally = *tally + work.tally;
                        }
                        let all = std::mem::replace(bricks, BrickMaxima::empty((1, 1, 1), 0));
                        packed.set_bricks(all);
                        *stage = Stage::Mips(pack::MipCursor::default());
                        *finish += lap.lap();
                        continue;
                    }
                    let cost = shape.read_cost;
                    if spent > 0 && spent + cost > units {
                        return Ok(false);
                    }
                    cancel.check()?;
                    let work = work.get_or_insert_with(|| Box::new(shape.new_work()));
                    let mut slabs = slabs_of(packed, *oz);
                    let (from, to) = shape.source_planes(*oz);
                    let mut lap = Lap::start();
                    if *read == 0 {
                        work.open_slice(&mut lap);
                    }
                    work.read_plane(shape, tiff, &mut slabs, *oz, from + *read, &mut lap)?;
                    *read += 1;
                    if from + *read == to {
                        work.close_slice(shape, &mut slabs, *oz, &mut lap);
                        *oz += 1;
                        *read = 0;
                    }
                    spent += cost;
                }
                Stage::Mips(at) => {
                    let least = at.next_reads(&packed.layout);
                    if least == 0 {
                        return Ok(true);
                    }
                    if spent > 0 && spent + mip_cost(least) > units {
                        return Ok(false);
                    }
                    // As many slices as the units left pay for, and one at
                    // least.
                    let room = units.saturating_sub(spent) * MIP_UNIT_COMPONENTS;
                    let mut lap = Lap::start();
                    let read = packed.mip_step(at, Some(room));
                    *finish += lap.lap();
                    spent += mip_cost(read);
                }
                Stage::Over => anyhow::bail!("the build is over"),
            }
        }
    }
}

/// Output slice `oz`'s slab of every packed texture of `packed`'s level 0,
/// for a build that writes the slices in order: level 0 reserved whole the
/// first time, and zeroed up to the end of slice `oz` (see
/// [`VolumeBuild::new`]).
fn slabs_of(packed: &mut PackedVolume, oz: u32) -> Vec<&mut [u8]> {
    let PackedVolume { layout, levels, .. } = packed;
    levels
        .iter_mut()
        .enumerate()
        .map(|(t, levels)| {
            let bytes = layout.slice_bytes(t);
            let (at, end) = (oz as usize * bytes, (oz as usize + 1) * bytes);
            let level = &mut levels[0];
            if level.len() < end {
                level.reserve_exact(layout.level_bytes(t, 0) - level.len());
                level.resize(end, 0);
            }
            &mut level[at..end]
        })
        .collect()
}

/// Level 0 of every texture of `packed` at its full size, for a pass that
/// writes the slices in any order: zeroed by the allocator where none of it
/// has been written yet, which natively costs nothing until a page is
/// touched, and after the slices an earlier step wrote otherwise.
fn whole_level0(packed: &mut PackedVolume) {
    let PackedVolume { layout, levels, .. } = packed;
    for (t, levels) in levels.iter_mut().enumerate() {
        let full = layout.level_bytes(t, 0);
        let level = &mut levels[0];
        if level.is_empty() {
            *level = vec![0; full];
        } else {
            level.resize(full, 0);
        }
    }
}

impl Shape {
    /// A worker's buffers for this build, none of them sized to a plane
    /// until it reads one.
    fn new_work(&self) -> SliceWork {
        let n = self.kinds.len();
        let (sx, sy, _) = self.strides;
        let (ow, oh, _) = self.layout.dims;
        // Nothing to average at full size: samples go straight into the
        // slab, without a slice of sums per channel.
        let summed = if self.direct { 0 } else { n };
        // A plane decoded a strip of each box: a box is that strip.
        let (src, sy) = match &self.sampled {
            Some(rows) => ((self.src.0, rows.height), rows.rows_per_strip),
            None => (self.src, sy),
        };
        SliceWork {
            bufs: ChannelBufs::default(),
            scratch: ReadScratch::default(),
            jobs: Vec::with_capacity(n),
            boxes: SliceBoxes::new(summed, src, (sx, sy), (ow, oh)),
            row: Vec::with_capacity(ow as usize),
            bricks: BrickMaxima::empty(self.layout.dims, n),
            tally: Tally::default(),
        }
    }

    /// The source planes along the depth that output slice `oz` averages:
    /// its box, or a preview's one plane of it, the middle one.
    fn source_planes(&self, oz: u32) -> (u32, u32) {
        let from = oz * self.strides.2;
        let to = (from + self.strides.2).min(self.depth);
        if self.one_plane_a_slice {
            let middle = from + (to - from - 1) / 2;
            return (middle, middle + 1);
        }
        (from, to)
    }

    /// Write output slices `from..` of `packed`'s level 0: in parallel
    /// across them with threads, lending each rayon split a worker out of
    /// `idle` (or a new one), one after another without. Every worker used,
    /// with what it folded and counted.
    fn write_slices(
        &self,
        tiff: &TiffStack,
        cancel: &CancelToken,
        packed: &mut PackedVolume,
        from: u32,
        idle: Vec<SliceWork>,
    ) -> anyhow::Result<Vec<SliceWork>> {
        let layout = &self.layout;
        let od = layout.dims.2;
        // Hand each task its slab of every packed texture: disjoint
        // `chunks_mut` of level 0.
        let mut slab_iters: Vec<_> = packed
            .level0_mut()
            .into_iter()
            .enumerate()
            .map(|(t, level)| {
                let bytes = layout.slice_bytes(t);
                level[from as usize * bytes..].chunks_mut(bytes)
            })
            .collect();
        let mut tasks: Vec<(u32, Vec<&mut [u8]>)> =
            Vec::with_capacity(od.saturating_sub(from) as usize);
        for oz in from..od {
            tasks.push((
                oz,
                slab_iters
                    .iter_mut()
                    .map(|it| it.next().expect("slab per slice"))
                    .collect(),
            ));
        }
        drop(slab_iters);
        let slice = |work: &mut SliceWork, (oz, mut slabs): (u32, Vec<&mut [u8]>)| {
            // Read once at each change of phase: before and after each
            // plane's decode, and after the slice is written.
            let mut lap = Lap::start();
            work.open_slice(&mut lap);
            let (z_from, z_to) = self.source_planes(oz);
            for k in z_from..z_to {
                // The step a superseded build still costs: one plane's decode
                // per task running. `try_for_each` stops handing out slices
                // at the first `Err`.
                cancel.check()?;
                work.read_plane(self, tiff, &mut slabs, oz, k, &mut lap)?;
            }
            work.close_slice(self, &mut slabs, oz, &mut lap);
            anyhow::Ok(())
        };
        // A `SliceWork` lent to each rayon split for every output slice it
        // builds and given back when it ends, so the build keeps one per
        // thread running however finely rayon splits the slices — which for
        // a cheap build is a split per slice, and so a `SliceWork` per slice
        // if each split made its own. One in all without threads, where the
        // same closure runs sequentially: identical output, just one core.
        #[cfg(feature = "threads")]
        let (result, works) = {
            let idle = std::sync::Mutex::new(idle);
            let result = tasks.into_par_iter().try_for_each_init(
                || Lent::from(&idle, || self.new_work()),
                |work, task| slice(work, task),
            );
            // Every split has ended and given its `SliceWork` back.
            (result, idle.into_inner().unwrap_or_else(|e| e.into_inner()))
        };
        #[cfg(not(feature = "threads"))]
        let (result, works) = {
            let mut idle = idle;
            let mut work = idle.pop().unwrap_or_else(|| self.new_work());
            let result = tasks
                .into_iter()
                .try_for_each(|task| slice(&mut work, task));
            (result, vec![work])
        };
        result.map(|()| works)
    }
}

/// Build the 3D volume for `plan`, packed for upload, with what the build
/// read and where its time went ([`BuildStats`]): a [`VolumeBuild`] given
/// [`StepBudget::All`]. The depth axis is the whole frame axis in the
/// ordinary case, or (4D, `slices > 1`) the Z axis at timepoint `plan.time`.
/// All channels share the same reduction, the plan's strides (see
/// [`choose_strides`]). `Ok(Err(why))` when it cannot be built: a plane does
/// not decode, or there is no volume to build. [`Cancelled`] as
/// [`VolumeBuild::step`] says.
pub(crate) fn build_volume(
    tiff: &TiffStack,
    plan: &VolumePlan,
    cancel: &CancelToken,
) -> Result<Result<BuiltVolume, String>, Cancelled> {
    let mut build = match VolumeBuild::new(tiff, plan) {
        Ok(build) => build,
        Err(why) => return Ok(Err(why)),
    };
    loop {
        match build.step(tiff, cancel, StepBudget::All)? {
            Step::Working => continue,
            Step::Ready(built) => return Ok(Ok(built)),
            Step::Failed(why) => return Ok(Err(why)),
        }
    }
}

/// How many IFDs the jobs of `jobs` that `read` selects (by index) read: one
/// per distinct IFD, as [`decode_jobs`] reads the planes of one together.
fn ifds(jobs: &[ChannelJob], read: impl Fn(usize) -> bool) -> u64 {
    let read: Vec<&ChannelJob> = (0..jobs.len())
        .filter(|&i| read(i))
        .map(|i| &jobs[i])
        .collect();
    read.iter()
        .enumerate()
        .filter(|&(i, job)| !read[..i].iter().any(|j| j.ifd_idx == job.ifd_idx))
        .count() as u64
}

/// What one builder thread counted of the slices it built, added up across
/// threads at the end of the build into its [`BuildStats`].
#[derive(Clone, Copy, Default)]
struct Tally {
    ifd_reads: u64,
    bytes_decoded: u64,
    bytes_borrowed: u64,
    bytes_kept: u64,
    decode: std::time::Duration,
    reduce_encode: std::time::Duration,
}

impl std::ops::Add for Tally {
    type Output = Tally;
    fn add(self, other: Tally) -> Tally {
        Tally {
            ifd_reads: self.ifd_reads + other.ifd_reads,
            bytes_decoded: self.bytes_decoded + other.bytes_decoded,
            bytes_borrowed: self.bytes_borrowed + other.bytes_borrowed,
            bytes_kept: self.bytes_kept + other.bytes_kept,
            decode: self.decode + other.decode,
            reduce_encode: self.reduce_encode + other.reduce_encode,
        }
    }
}

/// A stopwatch over one task's phases, read at each change of phase.
///
/// Natively it reads [`std::time::Instant`], some tens of nanoseconds a read,
/// next to the milliseconds a plane's decode takes. In a browser it reads
/// nothing and every lap is zero: `Instant::now` panics on
/// `wasm32-unknown-unknown`, and the viewer has no clock of its own there
/// (the only time it sees is the playback clock the frontend passes in).
struct Lap {
    #[cfg(not(target_arch = "wasm32"))]
    at: std::time::Instant,
}

impl Lap {
    /// Whether the laps are real times; false where there is no clock.
    const CLOCKED: bool = cfg!(not(target_arch = "wasm32"));

    fn start() -> Self {
        Lap {
            #[cfg(not(target_arch = "wasm32"))]
            at: std::time::Instant::now(),
        }
    }

    /// The time since the last lap (or the start), starting the next.
    fn lap(&mut self) -> std::time::Duration {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let now = std::time::Instant::now();
            let since = now - self.at;
            self.at = now;
            since
        }
        #[cfg(target_arch = "wasm32")]
        std::time::Duration::ZERO
    }
}

/// One output slice being written: its slab of every packed texture, which
/// slice it is, and what the worker writing it keeps from slice to slice — a
/// row of values to store, and the brick maxima it folds every stored row
/// into ([`BrickMaxima::fold_row`]), while the row is at hand, instead of the
/// whole volume being read back for them after.
struct SliceOut<'a, 's> {
    layout: &'a VolumeLayout,
    slabs: &'a mut [&'s mut [u8]],
    z: u32,
    row: &'a mut Vec<f32>,
    bricks: &'a mut BrickMaxima,
    /// Per channel, the magnitude its finite stored values saturate at, where
    /// the format would otherwise hold them as infinite
    /// ([`SampleUnits::volume_limit`]). An infinity or a NaN of the file is
    /// stored as it is.
    limits: &'a [Option<f32>],
}

impl SliceOut<'_, '_> {
    /// Store [`row`](Self::row) into the first texels of row `y` of channel
    /// `c` — a value a texel, in texture units, saturated at the channel's
    /// [`limits`](Self::limits) entry — leaving in it what they read back
    /// as, read the rest of the row (left as it was, by a short
    /// decode) after them, and fold the whole row into the brick maxima: the
    /// values the GPU will hold, as [`PackedVolume::finish`] would have
    /// found them (to the bit once [`PackedVolume::finish_with`] has made
    /// every zero maximum +0.0, see [`SliceWork::bricks`]).
    fn store_row(&mut self, c: usize, y: u32) {
        let layout = self.layout;
        if let Some(&Some(limit)) = self.limits.get(c) {
            for v in self.row.iter_mut() {
                if v.is_finite() {
                    *v = v.clamp(-limit, limit);
                }
            }
        }
        let (t, k) = layout.place(c);
        let texel = layout.texel_bytes(t);
        let width = layout.dims.0 as usize;
        let line = width * texel;
        let at = y as usize * line;
        let dst = &mut self.slabs[t][at..at + line];
        let stored = self.row.len().min(width);
        layout
            .format
            .encode_row_read_back(&mut self.row[..stored], dst, texel, k);
        if stored < width {
            self.row.resize(width, 0.0);
            let rest = &dst[stored * texel..];
            layout
                .format
                .decode_row(rest, texel, k, &mut self.row[stored..]);
        }
        self.bricks.fold_row(c, y, self.z, &self.row[..width]);
    }
}

/// Store one source slice of channel `c`, at full size, into its slab of the
/// packed texture that holds it, a row at a time. A short decode leaves the
/// rest zero.
///
/// Samples go through the channel's `(scale, offset)`
/// ([`SampleUnits::volume_affine`]), the map
/// [`SampleUnits::to_unorm`](crate::units::SampleUnits::to_unorm) puts the
/// channel's window on the same scale with.
fn encode_slice(out: &mut SliceOut, c: usize, samples: Samples<'_>, (scale, offset): (f32, f32)) {
    fn rows<T: Copy>(out: &mut SliceOut, c: usize, src: &[T], unit: impl Fn(T) -> f32) {
        let (w, h) = (out.layout.dims.0 as usize, out.layout.dims.1);
        for y in 0..h {
            let from = (y as usize * w).min(src.len());
            let to = (from + w).min(src.len());
            out.row.clear();
            out.row.extend(src[from..to].iter().map(|&x| unit(x)));
            out.store_row(c, y);
        }
    }
    match samples {
        Samples::U8(v) => rows(out, c, v, |x| x as f32 * scale + offset),
        Samples::U16(v) => rows(out, c, v, |x| x as f32 * scale + offset),
        Samples::F32(v) => rows(out, c, v, |x| x * scale + offset),
    }
}

/// What one builder thread keeps from one output slice to the next, so that a
/// build allocates per thread rather than per slice: the channels' decode
/// buffers and scratch, the slice's job list, and — for a reduced volume —
/// the sums its boxes average. And what it counted of its slices, so the
/// counting takes no lock.
struct SliceWork {
    bufs: ChannelBufs,
    scratch: ReadScratch,
    jobs: Vec<ChannelJob>,
    boxes: SliceBoxes,
    /// A row of values on its way into a slab ([`SliceOut::row`]).
    row: Vec<f32>,
    /// The brick maxima of every row this thread stored: a grid of the whole
    /// volume, a 4096th of its voxels per channel, merged with the other
    /// threads' at the end of the build. Which slices a thread gets, and the
    /// order the grids are merged in, change from build to build; that can
    /// change only which zero a brick whose maximum is zero keeps (0.0 and
    /// -0.0 compare equal, and the first stays), and
    /// [`PackedVolume::finish_with`] stores every zero maximum as +0.0.
    bricks: BrickMaxima,
    tally: Tally,
}

impl SliceWork {
    /// Start an output slice: none of its source planes added to its sums.
    fn open_slice(&mut self, lap: &mut Lap) {
        self.boxes.clear();
        self.tally.reduce_encode += lap.lap();
    }

    /// Read source plane `k` of the depth, every channel's, for output
    /// slice `oz`, whose slab of every packed texture is `slabs`: stored
    /// straight into them at full size, added into the slice's sums when it
    /// is reduced ([`close_slice`](Self::close_slice) stores those).
    fn read_plane(
        &mut self,
        shape: &Shape,
        tiff: &TiffStack,
        slabs: &mut [&mut [u8]],
        oz: u32,
        k: u32,
        lap: &mut Lap,
    ) -> anyhow::Result<()> {
        let SliceWork {
            bufs,
            scratch,
            jobs,
            boxes,
            row,
            bricks,
            tally,
        } = self;
        // Depth index → (time, z): in 4D the depth is Z at the fixed
        // timepoint; otherwise the depth index *is* the frame (time = k,
        // z = 0). The IFD layout is time-major, then Z, then channel.
        let (t, z) = match shape.time {
            Some(time) => (time, k as usize),
            None => (k as usize, 0),
        };
        let (width, height) = shape.src;
        jobs.clear();
        jobs.extend(shape.kinds.iter().enumerate().map(|(c, &kind)| {
            let (ifd_idx, plane) = crate::dimensions::plane_index(shape.dims, shape.rgb, c, z, t);
            ChannelJob {
                channel: c,
                ifd_idx,
                plane,
                kind,
                rgb: shape.rgb,
                width,
                height,
            }
        }));
        // A plane the file already holds as its texture wants it is read
        // where it lies — in the mapping, for a file on disk — and the rest
        // are decoded into this worker's buffers, which the planes before
        // left the right size. A borrowed plane is not touched until it is
        // encoded or averaged below, so the file's pages behind it are read
        // in that lap, not this one. A whole plane the 2D view decoded
        // already is read from the plane cache, and not decoded again.
        let crop = shape.sampled.as_ref().map(|rows| &rows.crop);
        let have = match (&shape.planes, crop) {
            (Some(planes), None) => planes.have(jobs),
            _ => None,
        };
        let planes = match have {
            Some(have) => decode_having(tiff, jobs, have, bufs, scratch)?,
            None => decode_jobs(tiff, jobs, crop, bufs, scratch)?,
        };
        if let Some(rows) = &shape.sampled {
            // Every plane is cut as the first was planned on: one that is
            // stored otherwise would be averaged out of line.
            anyhow::ensure!(
                planes.height == rows.height,
                "plane {k} decoded to {} rows, not the {} its strips were planned at",
                planes.height,
                rows.height
            );
        }
        tally.decode += lap.lap();
        tally.ifd_reads += ifds(jobs, |i| !planes.kept(i));
        tally.bytes_decoded += planes.decoded_bytes(bufs) as u64;
        tally.bytes_borrowed += planes.borrowed_bytes() as u64;
        tally.bytes_kept += planes.kept_bytes() as u64;
        let mut out = SliceOut {
            layout: &shape.layout,
            slabs,
            z: oz,
            row,
            bricks,
            limits: &shape.limits,
        };
        for (c, samples) in planes.views(bufs).enumerate() {
            if shape.direct {
                encode_slice(&mut out, c, samples, shape.affines[c]);
            } else {
                boxes.add(c, samples);
            }
        }
        tally.reduce_encode += lap.lap();
        Ok(())
    }

    /// End output slice `oz`, every source plane behind it read: a reduced
    /// slice's averages stored into its `slabs`. Nothing to do at full size,
    /// where each plane was stored as it was read.
    fn close_slice(&mut self, shape: &Shape, slabs: &mut [&mut [u8]], oz: u32, lap: &mut Lap) {
        if shape.direct {
            return;
        }
        let (from, to) = shape.source_planes(oz);
        let SliceWork {
            boxes,
            row,
            bricks,
            tally,
            ..
        } = self;
        let mut out = SliceOut {
            layout: &shape.layout,
            slabs,
            z: oz,
            row,
            bricks,
            limits: &shape.limits,
        };
        boxes.write(&mut out, to - from, &shape.affines);
        tally.reduce_encode += lap.lap();
    }
}

/// A [`SliceWork`] lent to one rayon split, out of the ones not lent now, and
/// given back to them when the split ends.
#[cfg(feature = "threads")]
struct Lent<'p> {
    work: Option<SliceWork>,
    idle: &'p std::sync::Mutex<Vec<SliceWork>>,
}

#[cfg(feature = "threads")]
impl<'p> Lent<'p> {
    /// One of `idle`, or a new one when none is.
    fn from(idle: &'p std::sync::Mutex<Vec<SliceWork>>, new: impl Fn() -> SliceWork) -> Self {
        let work = idle.lock().unwrap_or_else(|e| e.into_inner()).pop();
        Lent {
            work: Some(work.unwrap_or_else(new)),
            idle,
        }
    }
}

#[cfg(feature = "threads")]
impl std::ops::Deref for Lent<'_> {
    type Target = SliceWork;
    fn deref(&self) -> &SliceWork {
        self.work.as_ref().expect("lent until dropped")
    }
}

#[cfg(feature = "threads")]
impl std::ops::DerefMut for Lent<'_> {
    fn deref_mut(&mut self) -> &mut SliceWork {
        self.work.as_mut().expect("lent until dropped")
    }
}

#[cfg(feature = "threads")]
impl Drop for Lent<'_> {
    fn drop(&mut self) {
        if let Some(work) = self.work.take() {
            self.idle
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(work);
        }
    }
}

/// The sums an output slice averages, per channel: one per output pixel, over
/// the `stride` box of source pixels behind it in every source slice added.
struct SliceBoxes {
    sums: Vec<Vec<f32>>,
    /// Per float channel, how many samples behind each sum were finite, and
    /// which infinities were seen (bit 0 `+inf`, bit 1 `-inf`). NaN and the
    /// infinities are left out of the average rather than making all of it
    /// NaN or infinite: a stack masked with NaN, or the log of one with
    /// zeros, would otherwise lose a box-wide rim around everything it kept.
    /// A box with no finite sample is `+inf` if it saw one, else `-inf` if it
    /// saw that, else NaN.
    counts: Vec<Option<(Vec<u32>, Vec<u8>)>>,
    src: (u32, u32),
    stride: (u32, u32),
    out: (u32, u32),
}

impl SliceBoxes {
    fn new(channels: usize, src: (u32, u32), stride: (u32, u32), out: (u32, u32)) -> Self {
        SliceBoxes {
            // Not `vec![vec![..]; channels]`, which makes the inner one even
            // for no channels at all — a slice's worth of sums, per task, at
            // full size, where nothing is summed.
            sums: (0..channels)
                .map(|_| vec![0.0; out.0 as usize * out.1 as usize])
                .collect(),
            counts: vec![None; channels],
            src,
            stride,
            out,
        }
    }

    /// Back to no source slice added, keeping the allocations: for the next
    /// output slice a worker builds.
    fn clear(&mut self) {
        for sums in &mut self.sums {
            sums.fill(0.0);
        }
        for (counts, seen) in self.counts.iter_mut().flatten() {
            counts.fill(0);
            seen.fill(0);
        }
    }

    /// Add one source slice of channel `c`, in texture units. The volume's
    /// normalization is applied to the average, in [`write`](Self::write): it
    /// is affine, so it commutes with averaging.
    fn add(&mut self, c: usize, samples: Samples<'_>) {
        match samples {
            Samples::U8(v) => self.add_samples(c, v, |x| x as f32),
            Samples::U16(v) => self.add_samples(c, v, |x| x as f32),
            Samples::F32(v) => self.add_floats(c, v),
        }
    }

    /// [`add_samples`](Self::add_samples) for a float slice: the finite
    /// samples summed and counted, the rest noted (see `counts`).
    fn add_floats(&mut self, c: usize, src: &[f32]) {
        let (w, h) = self.src;
        let (sx, sy) = self.stride;
        let (ow, _) = self.out;
        let sums = &mut self.sums[c];
        let (counts, seen) =
            self.counts[c].get_or_insert_with(|| (vec![0; sums.len()], vec![0; sums.len()]));
        let rows = (src.len() / w.max(1) as usize).min(h as usize);
        for y in 0..rows {
            let o = (y / sy as usize) * ow as usize;
            let row = &src[y * w as usize..(y + 1) * w as usize];
            // Output voxel `o + i` takes the `i`th run of `sx` samples.
            for (i, run) in row.chunks(sx as usize).enumerate() {
                let i = o + i;
                for &v in run {
                    if v.is_finite() {
                        sums[i] += v;
                        counts[i] += 1;
                    } else if v == f32::INFINITY {
                        seen[i] |= 1;
                    } else if v == f32::NEG_INFINITY {
                        seen[i] |= 2;
                    }
                }
            }
        }
    }

    fn add_samples<T: Copy>(&mut self, c: usize, src: &[T], unit: impl Fn(T) -> f32) {
        let (w, h) = self.src;
        let (sx, sy) = self.stride;
        let (ow, _) = self.out;
        let sums = &mut self.sums[c];
        // A short decode leaves the rest of the slice as zeros, as before.
        let rows = (src.len() / w.max(1) as usize).min(h as usize);
        for y in 0..rows {
            let oy = y / sy as usize;
            let row = &src[y * w as usize..(y + 1) * w as usize];
            let out_row = &mut sums[oy * ow as usize..(oy + 1) * ow as usize];
            match sx {
                1 => {
                    for (o, &v) in out_row.iter_mut().zip(row) {
                        *o += unit(v);
                    }
                }
                2 => add_runs::<2, T>(out_row, row, &unit),
                3 => add_runs::<3, T>(out_row, row, &unit),
                4 => add_runs::<4, T>(out_row, row, &unit),
                _ => {
                    for (o, run) in out_row.iter_mut().zip(row.chunks(sx as usize)) {
                        for &v in run {
                            *o += unit(v);
                        }
                    }
                }
            }
        }
    }

    /// Divide every sum by the number of source voxels behind it (`slices`
    /// source slices deep, the box clipped at the far edges), normalize it by
    /// its channel's `affines` entry, and store it into `out`, the output
    /// slice's slab of every packed texture, a row at a time.
    fn write(&self, out: &mut SliceOut, slices: u32, affines: &[(f32, f32)]) {
        let (w, h) = self.src;
        let (sx, sy) = self.stride;
        let (ow, oh) = self.out;
        let count = |o: u32, s: u32, n: u32| (n - o * s).min(s);
        for (c, sums) in self.sums.iter().enumerate() {
            let (scale, offset) = affines[c];
            let numbers = self.counts[c].as_ref();
            for oy in 0..oh {
                let ny = count(oy, sy, h);
                let at = oy as usize * ow as usize;
                let sums = &sums[at..at + ow as usize];
                out.row.clear();
                match numbers {
                    Some((n, seen)) => {
                        let (n, seen) = (&n[at..], &seen[at..]);
                        out.row.extend(sums.iter().enumerate().map(|(x, &sum)| {
                            let v = if n[x] > 0 {
                                sum / n[x] as f32
                            } else if seen[x] & 1 != 0 {
                                f32::INFINITY
                            } else if seen[x] & 2 != 0 {
                                f32::NEG_INFINITY
                            } else {
                                f32::NAN
                            };
                            v * scale + offset
                        }));
                    }
                    None => out.row.extend(sums.iter().enumerate().map(|(ox, &sum)| {
                        let nx = count(ox as u32, sx, w);
                        sum / (nx * ny * slices.max(1)) as f32 * scale + offset
                    })),
                }
                out.store_row(c, oy);
            }
        }
    }
}

/// Add each run of `S` samples of `row` to its output voxel's sum, the last
/// voxel taking what is left over: [`SliceBoxes::add_samples`] at the
/// strides that come up most, compiled for the run length as a constant.
/// Each sum takes its samples one at a time in order, as it always did, so
/// the sums are the same to the bit; with no division a sample to find the
/// voxel, the compiler is free to vectorize the runs.
#[inline]
fn add_runs<const S: usize, T: Copy>(out_row: &mut [f32], row: &[T], unit: impl Fn(T) -> f32) {
    let (runs, rest) = row.as_chunks::<S>();
    for (o, run) in out_row.iter_mut().zip(runs) {
        let mut sum = *o;
        for &v in run {
            sum += unit(v);
        }
        *o = sum;
    }
    if let Some(o) = out_row.get_mut(row.len() / S) {
        for &v in rest {
            *o += unit(v);
        }
    }
}

/// The background volume builder: a `LatestWorker` ([`crate::worker`]) keyed
/// by `(generation, time, level)`.
///
/// A newer request cancels the build in progress at its next plane (see
/// [`build_volume`]), and dropping the builder — closing the file, opening
/// another — does the same, so the thread lets go of the stack and its
/// half-built volume one plane after it is dropped rather than when the build
/// would have finished. A full volume it finishes is kept in the document's
/// kept volumes ([`crate::volumecache`]) before it is published, so one the
/// view has stopped waiting for, of a timepoint the movie has played on
/// from, is there when its timepoint comes back. What is published is a
/// second handle on it, dropped before the next build starts
/// (`Unclaimed::Discard`) where nobody took it: one builder never holds two
/// volumes of its own.
///
/// `new` returns `None` when the thread cannot start, and always without the
/// `threads` feature; the view then steps a [`VolumeBuild`] itself, a share
/// of it a sync.
pub(crate) struct VolumeBuilder(LatestWorker<BuildKey, VolumePlan, Result<Landed, String>>);

impl VolumeBuilder {
    /// Spawn a worker over `stack` — the window's own, shared, so a stack held
    /// in memory (a plugin's result, an import, every file in a browser) gets
    /// one as well as a mapped file does — that keeps the full volumes it
    /// builds in `kept`, while that is there: the builder does not keep it.
    /// Returns `None` if the thread fails to spawn — callers then build on
    /// their own thread instead.
    pub(crate) fn new(stack: Arc<TiffStack>, kept: &VolumeCache) -> Option<Self> {
        let kept = kept.weak();
        // A failed build is published with the reason, for the view to say
        // and not ask again; a cancelled one is not published at all.
        let build = move |key: &BuildKey, plan: VolumePlan, cancel: &CancelToken| {
            let built = build_volume(&stack, &plan, cancel).ok()?;
            Some(built.map(|built| kept.deposit(*key, built, plan.timepoints())))
        };
        LatestWorker::spawn("fasttiff-volume", Unclaimed::Discard, build).map(VolumeBuilder)
    }

    /// Queue a build of `plan`, of its timepoint and level, for `generation`.
    /// Asking again for the `(generation, time, level)` already queued or
    /// building does nothing; asking for another cancels it. Returns `false`
    /// when the worker is gone (a build panicked) — the caller should build
    /// synchronously instead.
    pub(crate) fn request(&self, generation: u64, plan: VolumePlan) -> bool {
        self.0.request((generation, plan.time, plan.level), plan)
    }

    /// Take the finished build iff it matches `key`; otherwise leave the
    /// slot untouched (a newer build will replace it) and return `None`. The
    /// `Result` is the build's own: the volume, or why there is none.
    pub(crate) fn take_matching(&self, key: BuildKey) -> Option<Result<Landed, String>> {
        self.0.take_if(|asked| *asked == key)
    }

    /// Stop the build asked for last, running or waiting, unless `spare`
    /// says it is worth finishing: for one nothing will show. A build that
    /// has finished is left to be taken. `spare` is asked only where a build
    /// is running or waiting, and off the worker's lock.
    pub(crate) fn cancel_unless(&self, spare: impl FnOnce(&BuildKey) -> bool) {
        self.0.cancel_unless(spare);
    }

    /// Whether a build is running or waiting to: for tests that wait for
    /// the builder to be done.
    #[cfg(all(test, feature = "threads"))]
    pub(crate) fn busy(&self) -> bool {
        self.0.busy()
    }
}

#[cfg(test)]
#[path = "volume_tests.rs"]
mod tests;
