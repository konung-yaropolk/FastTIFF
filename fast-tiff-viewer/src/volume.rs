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
//! no reassembly pass.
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
//! The builder is a `LatestWorker` ([`crate::worker`]) over the window's own
//! stack, shared. A request for another `(generation, time)` replaces the one
//! waiting and cancels the build under way at its next plane, so scrubbing a 4D
//! stack skips timepoints instead of building each one, and the wanted
//! timepoint waits for a plane of the stale build rather than all of it. The
//! finished volume is posted into a result slot the UI thread polls, and used
//! only on an exact `(generation, time)` match, so a stale build can cost work
//! but never show wrong data.

use crate::prefetch::{decode_jobs, ChannelBufs, ChannelJob, ReadScratch, Samples};
use crate::units::SampleUnits;
use crate::worker::{CancelToken, Cancelled, LatestWorker, Unclaimed};
use fast_tiff_lib::TiffStack;
#[cfg(feature = "threads")]
use rayon::prelude::*;
use scivis_render::pack::{self, PackedVolume, TexelFormat, VolumeLayout};
use scivis_render::{ChannelKind, MAX_CHANNELS};
use std::sync::Arc;

/// The GPU memory a volume may take when the frontend could not find out how
/// much there is. Every level of every packed texture counts against it.
pub(crate) const DEFAULT_VOLUME_BUDGET: usize = 768 << 20;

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

/// A built volume, packed for upload.
pub(crate) type BuiltVolume = PackedVolume;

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
    /// The GPU's per-axis 3D-texture size limit.
    pub max_dim: u32,
    /// How the renderer stores the volume's samples.
    pub format: TexelFormat,
    /// Bytes the volume may take on the GPU, every level of every texture.
    pub budget: usize,
    /// The physical size of a voxel along each axis (any unit, only the ratios
    /// matter), which decides the axis reduced first.
    pub scale: [f32; 3],
    /// The most voxels any axis keeps, however much budget is left: about
    /// what the screen can show, with room to zoom.
    pub detail_cap: u32,
}

impl VolumePlan {
    pub(crate) fn strides(&self, dims: (u32, u32, u32)) -> (u32, u32, u32) {
        choose_strides(
            dims,
            self.units.len().min(MAX_CHANNELS),
            self.format,
            self.budget,
            self.scale,
            self.max_dim,
            self.detail_cap,
        )
    }

    /// The smallest possible packed volume has one voxel and one mip level.
    pub(crate) fn can_fit_voxel(&self) -> bool {
        self.budget >= MAX_CHANNELS * 4
            || self.budget
                >= VolumeLayout::new((1, 1, 1), self.units.len(), self.format).total_bytes()
    }
}

/// How many source voxels per output voxel along each axis, for a volume of
/// `dims` voxels with `channels` channels stored as `format`.
///
/// Starts from the smallest strides the per-axis texture limit and the detail
/// cap allow, then grows one stride at a time until the packed volume, its mip
/// chain included, fits `budget`: always the stride of the axis whose output
/// voxels are physically finest (`stride × scale`), the larger output winning a
/// tie, and never one already down to a single voxel.
pub(crate) fn choose_strides(
    dims: (u32, u32, u32),
    channels: usize,
    format: TexelFormat,
    budget: usize,
    scale: [f32; 3],
    max_dim: u32,
    detail_cap: u32,
) -> (u32, u32, u32) {
    let limit = max_dim.max(64).min(detail_cap.max(64));
    let dims = [dims.0.max(1), dims.1.max(1), dims.2.max(1)];
    let mut stride = dims.map(|d| d.div_ceil(limit).max(1));
    let voxel_bytes = VolumeLayout::new((1, 1, 1), channels, format).total_bytes();
    let voxel_limit = (budget / voxel_bytes) as u128;
    if voxel_limit == 0 {
        return (dims[0], dims[1], dims[2]);
    }
    let scale = scale.map(|s| if s.is_finite() && s > 0.0 { s } else { 1.0 });
    loop {
        let out = [0, 1, 2].map(|i| dims[i].div_ceil(stride[i]));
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
    (stride[0], stride[1], stride[2])
}

/// Build the 3D volume for `plan`, packed for upload. The depth axis is the
/// whole frame axis in the ordinary case, or (4D, `slices > 1`) the Z axis at
/// timepoint `plan.time`. All channels share the same reduction, chosen by
/// [`choose_strides`]. `Ok(None)` when there's no volume to build (or a decode
/// failed).
///
/// `cancel` is asked before each source plane is read — once per output slice,
/// and per plane of the several a reduced slice averages — and before the mip
/// chain is built. Once it says stop, every task still running finishes the
/// plane it is on, the half-built volume is dropped, and the result is
/// [`Cancelled`]. Inline callers pass [`CancelToken::never`].
pub(crate) fn build_volume(
    tiff: &TiffStack,
    plan: &VolumePlan,
    cancel: &CancelToken,
) -> Result<Option<BuiltVolume>, Cancelled> {
    let Some(f0) = tiff.frames.first() else {
        return Ok(None);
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
    let time = if is_4d { plan.time } else { 0 };
    let n = plan.units.len().min(MAX_CHANNELS);
    if w == 0 || h == 0 || depth < 2 || n == 0 {
        return Ok(None);
    }
    let ckinds: Vec<ChannelKind> = plan.units[..n].iter().map(|u| u.kind()).collect();
    let affines: Vec<(f32, f32)> = plan.units[..n].iter().map(|u| u.volume_affine()).collect();

    let (sx, sy, sz) = plan.strides((w, h, depth));
    let out = |n: u32, s: u32| n.div_ceil(s);
    let (ow, oh, od) = (out(w, sx), out(h, sy), out(depth, sz));
    let layout = VolumeLayout::new((ow, oh, od), n, plan.format);
    if layout.total_bytes() > plan.budget {
        return Ok(None);
    }
    let mut packed = PackedVolume::new(layout.clone());

    // Parallel across output slices: hand each task its slab of every packed
    // texture — disjoint `chunks_mut` of level 0.
    let mut slab_iters: Vec<_> = packed
        .level0_mut()
        .into_iter()
        .enumerate()
        .map(|(t, level)| level.chunks_mut(layout.slice_bytes(t)))
        .collect();
    let mut tasks: Vec<(u32, Vec<&mut [u8]>)> = Vec::with_capacity(od as usize);
    for oz in 0..od {
        tasks.push((
            oz,
            slab_iters
                .iter_mut()
                .map(|it| it.next().expect("slab per slice"))
                .collect(),
        ));
    }
    drop(slab_iters);

    // Nothing to average at full size: samples go straight into the slab,
    // without a slice of sums per channel.
    let direct = (sx, sy, sz) == (1, 1, 1);
    let summed = if direct { 0 } else { n };
    let new_work = || SliceWork {
        bufs: ChannelBufs::default(),
        scratch: ReadScratch::default(),
        jobs: Vec::with_capacity(n),
        boxes: SliceBoxes::new(summed, (w, h), (sx, sy), (ow, oh)),
    };
    let slice =
        |work: &mut SliceWork, (oz, mut slabs): (u32, Vec<&mut [u8]>)| -> anyhow::Result<()> {
            // Every source slice this output slice averages over.
            let z_from = oz * sz;
            let z_to = (z_from + sz).min(depth);
            let SliceWork {
                bufs,
                scratch,
                jobs,
                boxes,
            } = work;
            boxes.clear();
            for k in z_from..z_to {
                // The step a superseded build still costs: one plane's decode per
                // task running. `try_for_each` stops handing out slices at the
                // first `Err`.
                cancel.check()?;
                // Depth index → (time, z): in 4D the depth is Z at the fixed
                // timepoint; otherwise the depth index *is* the frame (time = k,
                // z = 0). The IFD layout is time-major, then Z, then channel.
                let (t, z) = if is_4d {
                    (time, k as usize)
                } else {
                    (k as usize, 0)
                };
                jobs.clear();
                jobs.extend((0..n).map(|c| {
                    let (ifd_idx, plane) = crate::dimensions::plane_index(
                        crate::display::Dims {
                            channels,
                            slices,
                            frames: plan.frames.max(1),
                        },
                        plan.rgb,
                        c,
                        z,
                        t,
                    );
                    ChannelJob {
                        channel: c,
                        ifd_idx,
                        plane,
                        kind: ckinds[c],
                        rgb: plan.rgb,
                        width: w,
                        height: h,
                    }
                }));
                // A plane the file already holds as its texture wants it is read
                // where it lies — in the mapping, for a file on disk — and the
                // rest are decoded into this worker's buffers, which the slices
                // before left the right size.
                let planes = decode_jobs(tiff, jobs, None, bufs, scratch)?;
                for (c, samples) in planes.views(bufs).enumerate() {
                    if direct {
                        encode_slice(&layout, &mut slabs, c, samples, affines[c]);
                    } else {
                        boxes.add(c, samples);
                    }
                }
            }
            if !direct {
                boxes.write(&layout, &mut slabs, z_to - z_from, &affines);
            }
            Ok(())
        };
    // A `SliceWork` lent to each rayon split for every output slice it
    // builds and given back when it ends, so the build keeps one per thread
    // running however finely rayon splits the slices — which for a cheap
    // build is a split per slice, and so a `SliceWork` per slice if each
    // split made its own. One in all without threads, where the same closure
    // runs sequentially: identical output, just one core.
    #[cfg(feature = "threads")]
    let result = {
        let idle = std::sync::Mutex::new(Vec::new());
        tasks.into_par_iter().try_for_each_init(
            || Lent::from(&idle, new_work),
            |work, task| slice(work, task),
        )
    };
    #[cfg(not(feature = "threads"))]
    let result = {
        let mut work = new_work();
        tasks
            .into_iter()
            .try_for_each(|task| slice(&mut work, task))
    };
    if let Err(e) = result {
        if e.is::<Cancelled>() {
            return Err(Cancelled);
        }
        log::warn!("volume build failed: {e:#}");
        return Ok(None);
    }
    // The mip chain and brick maxima are a pass over the whole volume.
    cancel.check()?;
    packed.finish();
    Ok(Some(packed))
}

/// Store one source slice of channel `c`, at full size, into its slab of the
/// packed texture that holds it. A short decode leaves the rest zero.
///
/// Samples go through the channel's `(scale, offset)`
/// ([`SampleUnits::volume_affine`]), the map
/// [`SampleUnits::to_unorm`](crate::units::SampleUnits::to_unorm) puts the
/// channel's window on the same scale with.
fn encode_slice(
    layout: &VolumeLayout,
    slabs: &mut [&mut [u8]],
    c: usize,
    samples: Samples<'_>,
    (scale, offset): (f32, f32),
) {
    let (t, k) = layout.place(c);
    let texel = layout.texel_bytes(t);
    let fb = layout.format.bytes();
    let slab = &mut slabs[t];
    let voxels = slab.len() / texel;
    let mut put = |i: usize, v: f32| {
        let at = i * texel + k * fb;
        layout.format.encode(v, &mut slab[at..at + fb]);
    };
    match samples {
        Samples::U8(v) => v
            .iter()
            .take(voxels)
            .enumerate()
            .for_each(|(i, &x)| put(i, x as f32 * scale + offset)),
        Samples::U16(v) => v
            .iter()
            .take(voxels)
            .enumerate()
            .for_each(|(i, &x)| put(i, x as f32 * scale + offset)),
        Samples::F32(v) => v
            .iter()
            .take(voxels)
            .enumerate()
            .for_each(|(i, &x)| put(i, x * scale + offset)),
    }
}

/// What one builder thread keeps from one output slice to the next, so that a
/// build allocates per thread rather than per slice: the channels' decode
/// buffers and scratch, the slice's job list, and — for a reduced volume —
/// the sums its boxes average.
struct SliceWork {
    bufs: ChannelBufs,
    scratch: ReadScratch,
    jobs: Vec<ChannelJob>,
    boxes: SliceBoxes,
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
            for (x, &v) in src[y * w as usize..(y + 1) * w as usize].iter().enumerate() {
                let i = o + x / sx as usize;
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
            if sx == 1 {
                for (o, &v) in out_row.iter_mut().zip(row) {
                    *o += unit(v);
                }
            } else {
                for (x, &v) in row.iter().enumerate() {
                    out_row[x / sx as usize] += unit(v);
                }
            }
        }
    }

    /// Divide every sum by the number of source voxels behind it (`slices`
    /// source slices deep, the box clipped at the far edges), normalize it by
    /// its channel's `affines` entry, and store it into this output slice's
    /// slab of every packed texture.
    fn write(
        &self,
        layout: &VolumeLayout,
        slabs: &mut [&mut [u8]],
        slices: u32,
        affines: &[(f32, f32)],
    ) {
        let (w, h) = self.src;
        let (sx, sy) = self.stride;
        let (ow, oh) = self.out;
        let fb = layout.format.bytes();
        let count = |o: u32, s: u32, n: u32| (n - o * s).min(s);
        for (c, sums) in self.sums.iter().enumerate() {
            let (scale, offset) = affines[c];
            let (t, k) = layout.place(c);
            let texel = layout.texel_bytes(t);
            let slab = &mut slabs[t];
            let numbers = self.counts[c].as_ref();
            for oy in 0..oh {
                let ny = count(oy, sy, h);
                for ox in 0..ow {
                    let nx = count(ox, sx, w);
                    let i = oy as usize * ow as usize + ox as usize;
                    let v = match numbers {
                        Some((n, _)) if n[i] > 0 => sums[i] / n[i] as f32,
                        Some((_, seen)) if seen[i] & 1 != 0 => f32::INFINITY,
                        Some((_, seen)) if seen[i] & 2 != 0 => f32::NEG_INFINITY,
                        Some(_) => f32::NAN,
                        None => sums[i] / (nx * ny * slices.max(1)) as f32,
                    };
                    let at = i * texel + k * fb;
                    layout
                        .format
                        .encode(v * scale + offset, &mut slab[at..at + fb]);
                }
            }
        }
    }
}

/// The background volume builder: a `LatestWorker` ([`crate::worker`]) keyed
/// by `(generation, time)`.
///
/// A newer request cancels the build in progress at its next plane (see
/// [`build_volume`]), and dropping the builder — closing the file, opening
/// another — does the same, so the thread lets go of the stack and its
/// half-built volume one plane after it is dropped rather than when the build
/// would have finished. A finished volume nobody took is dropped before the
/// next build starts (`Unclaimed::Discard`): one builder never holds two.
///
/// `new` returns `None` when the thread cannot start, and always without the
/// `threads` feature; every build then runs synchronously through
/// [`build_volume`].
pub(crate) struct VolumeBuilder(LatestWorker<(u64, usize), VolumePlan, Option<BuiltVolume>>);

impl VolumeBuilder {
    /// Spawn a worker over `stack` — the window's own, shared, so a stack held
    /// in memory (a plugin's result, an import, every file in a browser) gets
    /// one as well as a mapped file does. Returns `None` if the thread fails
    /// to spawn — callers then build synchronously instead.
    pub(crate) fn new(stack: Arc<TiffStack>) -> Option<Self> {
        // A failed build is published as `None` (the app marks the timepoint
        // built anyway, so it doesn't retry every frame); a cancelled one is
        // not published at all.
        let build = move |_: &(u64, usize), plan: VolumePlan, cancel: &CancelToken| {
            build_volume(&stack, &plan, cancel).ok()
        };
        LatestWorker::spawn("fasttiff-volume", Unclaimed::Discard, build).map(VolumeBuilder)
    }

    /// Queue a build. Asking again for the `(generation, time)` already queued
    /// or building does nothing; asking for another cancels it. Returns
    /// `false` when the worker is gone (a build panicked) — the caller should
    /// build synchronously instead.
    pub(crate) fn request(&self, generation: u64, plan: VolumePlan) -> bool {
        self.0.request((generation, plan.time), plan)
    }

    /// Take the finished volume iff it matches `(generation, time)`; otherwise
    /// leave the slot untouched (a newer build will replace it) and return
    /// `None`. The outer `Option` is "is there a matching reply"; the inner one
    /// is the build's own success.
    #[allow(clippy::option_option)]
    pub(crate) fn take_matching(
        &self,
        generation: u64,
        time: usize,
    ) -> Option<Option<BuiltVolume>> {
        self.0.take_if(|key| *key == (generation, time))
    }
}

#[cfg(test)]
#[path = "volume_tests.rs"]
mod tests;
