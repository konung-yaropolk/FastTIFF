//! Assembling the window of an over-large frame that is resident on the GPU.
//!
//! A frame past the device's texture limit is shown through a window (see
//! [`crate::roi`]). Building one means deciding which pieces of the file to
//! decompress, decompressing them, and cutting the sampled rows and columns out
//! into a texture-sized buffer. That is all this module does; uploading the
//! result is [`crate::sync`]'s business.
//!
//! Separated because the work is substantial — on a gigapixel mosaic it is
//! tenths of a second at best — and because it therefore wants to happen
//! somewhere other than the thread drawing the interface.

use crate::bandcache::{self, BandCache};
use crate::display::Revision;
use crate::prefetch::{
    decode_band, decode_jobs, ChannelBufs, ChannelJob, Decoded, ReadScratch, Samples,
};
use crate::roi::{self, Roi};
use crate::units::Window;
use crate::worker::{CancelToken, Cancelled, LatestWorker, Unclaimed};
use fast_tiff_lib::{Coverage, Crop, FrameInfo, TiffStack};
use scivis_render::{ChannelKind, MAX_CHANNELS};
use std::sync::{Arc, Mutex, PoisonError, TryLockError};

/// How many strips to step over when sampling at `stride`, or `None` when
/// stepping does not apply and the band must be read contiguously.
///
/// Each output row needs two source rows. Skipping strips only saves work
/// when the stride spans more than two strips and repeats at a fixed offset.
///
/// Never for a tiled frame: a tile row is several consecutive table entries, so
/// stepping would skip columns as well as rows. Tiled frames narrow by cropping,
/// which is better anyway.
pub(crate) fn step_for(frame: &FrameInfo, stride: u32) -> Option<u32> {
    if frame.is_tiled() {
        return None;
    }
    let per = frame.rows_per_strip.max(1);
    if stride / per <= 2 || !stride.is_multiple_of(per) {
        return None;
    }
    Some(stride / per)
}

/// Cut a window out of a decoded plane, whatever its format.
pub(crate) fn cut(data: Samples<'_>, width: u32, height: u32, roi: &Roi) -> Decoded {
    match data {
        Samples::U8(v) => Decoded::U8(roi::extract(v, width, height, roi)),
        Samples::U16(v) => Decoded::U16(roi::extract(v, width, height, roi)),
        Samples::F32(v) => Decoded::F32(roi::extract(v, width, height, roi)),
    }
}

/// The two sampled sets of strips use different source row origins. Let
/// each crop translate its own rows. Columns still use the full source stride.
fn cut_sampled(
    top: Samples<'_>,
    bottom: Samples<'_>,
    upper: &Coverage,
    lower: &Coverage,
    width: u32,
    roi: &Roi,
) -> Decoded {
    let width = width as usize;
    let locate = |y| {
        upper
            .decoded_row_of(y)
            .map(|i| (true, i))
            .or_else(|| lower.decoded_row_of(y).map(|i| (false, i)))
    };
    macro_rules! cut_pair {
        ($kind:ident, $a:expr, $b:expr) => {
            Decoded::$kind(roi::extract_rows(roi, |y| {
                let Some((above, i)) = locate(y) else {
                    return &[];
                };
                let src = if above { $a } else { $b };
                let at = i as usize * width;
                src.get(at..at + width).unwrap_or_default()
            }))
        };
    }
    match (top, bottom) {
        (Samples::U8(a), Samples::U8(b)) => cut_pair!(U8, a, b),
        (Samples::U16(a), Samples::U16(b)) => cut_pair!(U16, a, b),
        (Samples::F32(a), Samples::F32(b)) => cut_pair!(F32, a, b),
        _ => unreachable!("both crops come from the same channel"),
    }
}

/// An all-zero plane of `n` samples in `kind`'s format.
fn empty_plane(kind: ChannelKind, n: usize) -> Decoded {
    match kind {
        ChannelKind::Int8 => Decoded::U8(vec![0; n]),
        ChannelKind::Int16 => Decoded::U16(vec![0; n]),
        ChannelKind::Float => Decoded::F32(vec![0.0; n]),
    }
}

/// Copy `src` into `dst` starting at sample `at`. Mismatched formats cannot
/// happen — both come from the same channel — so a mismatch is ignored rather
/// than given an error path nothing can reach.
fn blit(dst: &mut Decoded, src: &Decoded, at: usize) {
    match (dst, src) {
        (Decoded::U8(d), Decoded::U8(s)) => copy_into(d, s, at),
        (Decoded::U16(d), Decoded::U16(s)) => copy_into(d, s, at),
        (Decoded::F32(d), Decoded::F32(s)) => copy_into(d, s, at),
        _ => {}
    }
}

fn copy_into<T: Copy>(dst: &mut [T], src: &[T], at: usize) {
    let end = (at + src.len()).min(dst.len());
    if at < end {
        dst[at..end].copy_from_slice(&src[..end - at]);
    }
}

/// Trim decoded planes covering `actual` down to `want`, which it contains.
///
/// By value, so the usual case — the pieces happening to line up with the grid —
/// hands the planes straight back rather than copying a band to prove it did not
/// need copying.
fn trim_to(
    decoded: Vec<Decoded>,
    width: u32,
    actual: &std::ops::Range<u32>,
    want: &std::ops::Range<u32>,
) -> Vec<Decoded> {
    if actual == want {
        return decoded;
    }
    let keep = Roi {
        x: 0,
        y: want.start - actual.start,
        w: width,
        h: want.end - want.start,
        stride: 1,
    };
    let h = actual.end - actual.start;
    decoded
        .iter()
        .map(|d| cut(d.view(), width, h, &keep))
        .collect()
}

/// Cut the window's texel rows starting at `t0` out of one contiguous band.
#[expect(
    clippy::too_many_arguments,
    reason = "all of it is one geometric mapping"
)]
fn blit_band(
    planes: &mut [Decoded],
    band: &[Decoded],
    roi: &Roi,
    band_w: u32,
    col0: u32,
    rows: &std::ops::Range<u32>,
    t0: u32,
    tw: u32,
    stride: u32,
) {
    let first = roi.y + t0 * stride;
    // The band holds columns from `col0`, so the window's x is relative to it.
    let sub = Roi {
        x: roi.x.saturating_sub(col0),
        y: first - rows.start,
        w: roi.w,
        h: rows.end.min(roi.y + roi.h) - first,
        stride,
    };
    let band_h = rows.end - rows.start;
    for (plane, data) in planes.iter_mut().zip(band) {
        blit(
            plane,
            &cut(data.view(), band_w, band_h, &sub),
            (t0 * tw) as usize,
        );
    }
}

/// Build the texture-sized planes for `roi`, one per job, in `jobs` order.
///
/// Bands come off a grid fixed to the frame rather than to the window (see
/// [`crate::bandcache`]), which is what lets a moving view re-use what it has
/// already decompressed. Peak memory is a band, not the frame.
///
/// `layout` is the [`Revision::layout`](crate::display::Revision::layout) the
/// `jobs` were built under: `bands` is emptied first if it holds bands of
/// another one (see [`BandCache::hold_layout`]), since a band is keyed by
/// display channel and the channel may now read another IFD.
///
/// `cancel` is asked before each band, and once it says stop the build ends
/// with a [`Cancelled`] error (the bands already decoded stay cached). Inline
/// callers pass [`CancelToken::never`].
///
/// `scratch` is the decoding thread's: the window worker's own, or on the
/// interface thread its view's.
#[expect(
    clippy::too_many_arguments,
    reason = "the window, its caches and the thread's scratch"
)]
pub(crate) fn assemble(
    tiff: &TiffStack,
    bands: &mut BandCache,
    layout: u64,
    jobs: &[ChannelJob],
    roi: &Roi,
    frame_index: usize,
    cancel: &CancelToken,
    scratch: &mut ReadScratch,
) -> anyhow::Result<Vec<Decoded>> {
    bands.hold_layout(layout);
    let (frame_w, frame_h) = tiff.frames.first().map_or((0, 0), |f| (f.width, f.height));
    let (tw, th) = roi.texture_size();
    let stride = roi.stride.max(1);
    let channels: Vec<usize> = jobs.iter().map(|j| j.channel).collect();

    let mut planes: Vec<Decoded> = jobs
        .iter()
        .map(|j| empty_plane(j.kind, tw as usize * th as usize))
        .collect();

    let per_sample: usize = jobs.iter().map(|j| j.kind.bytes_per_sample()).sum();
    let rows_per_band = bandcache::band_rows(frame_w, per_sample.max(1));
    let grid = bandcache::bands_covering(roi.y..roi.y + roi.h, rows_per_band);

    // Caching only pays when a later view can hit it. A window spanning more
    // bands than the cache holds — the zoomed-out overview, which covers every
    // row and never moves — would evict each band before it could be re-used.
    // Judged against all a cache asks for, not what it may hold just now: a
    // tiled frame's bands are narrowed to the window's columns, so a cut share
    // can still hold them, and `put` turns away whatever it cannot. Two u32
    // dimensions fit in a u64; the channels' cost on top may not.
    let span_bytes = u64::from(grid.end - grid.start)
        .saturating_mul(u64::from(rows_per_band))
        .saturating_mul(u64::from(frame_w))
        .saturating_mul(per_sample.max(1) as u64);
    let worth_caching = span_bytes <= bandcache::MAX_CACHE_BYTES;

    // The columns the window wants. On a tiled frame these narrow the decode to
    // the intersecting tile columns; on a stripped one a strip cannot be split,
    // so the crop hands back the full width and this has no effect.
    let want_cols = roi.x..roi.x + roi.w;
    let probe = tiff.frame(jobs.first().map_or(0, |j| j.ifd_idx)).ok();
    // The sampled path's planes go no further than the texture, so they are
    // decoded into the same buffers band after band.
    let mut top_bufs = ChannelBufs::default();
    let mut bottom_bufs = ChannelBufs::default();

    for band in grid {
        // The step a superseded window still costs: one band's decode.
        cancel.check()?;
        let rows = bandcache::band_range(band, rows_per_band, frame_h);
        if rows.is_empty() {
            continue;
        }
        // Texel rows of the window this band supplies. `roi.y` is aligned to the
        // stride and the grid is not, so round up to the first texel at or after
        // the band start.
        let t0 = rows.start.saturating_sub(roi.y).div_ceil(stride);
        let t1 = rows.end.saturating_sub(roi.y).div_ceil(stride).min(th);
        if t0 >= t1 {
            continue;
        }

        // What the file will actually hand over — asked without decoding,
        // because the answer is the cache key. Keying on the *request* would
        // miss every time the window moved by a pixel.
        let (region, covered) = match &probe {
            Some(f) => f.crop(Crop::Region {
                cols: want_cols.clone(),
                rows: rows.clone(),
            })?,
            None => continue,
        };
        let cols = (covered.cols.start, covered.cols.end);
        let cut_w = region.info().width;

        // Each of the two rows in a filter footprint repeats every stride.
        // A partial last cell can need a different pair. Decode that band
        // contiguously so the image edge never reads a skipped strip.
        let first = roi.y + t0 * stride;
        let height = rows.end.min(roi.y + roi.h) - first;
        if let Some(step) =
            step_for(region.info(), stride).filter(|_| height.is_multiple_of(stride))
        {
            let [top, bottom] = roi::pair(stride);
            let crop = |dy| Crop::Sampled {
                rows: first + dy..first + height,
                step,
            };
            let a = decode_jobs(tiff, jobs, Some(&crop(top)), &mut top_bufs, scratch)?;
            let b = decode_jobs(tiff, jobs, Some(&crop(bottom)), &mut bottom_bufs, scratch)?;
            let upper = a.coverage.as_ref().expect("a crop's coverage");
            let lower = b.coverage.as_ref().expect("a crop's coverage");
            let last = first + height - stride;
            debug_assert!(upper
                .decoded_row_of(last + top)
                .is_some_and(|y| y < a.height));
            debug_assert!(lower
                .decoded_row_of(last + bottom)
                .is_some_and(|y| y < b.height));
            let sub = Roi {
                x: roi.x.saturating_sub(covered.cols.start),
                y: first,
                w: roi.w,
                h: height,
                stride,
            };
            for (i, plane) in planes.iter_mut().enumerate() {
                let cut = cut_sampled(
                    a.view(i, &top_bufs),
                    b.view(i, &bottom_bufs),
                    upper,
                    lower,
                    cut_w,
                    &sub,
                );
                blit(plane, &cut, (t0 * tw) as usize);
            }
            continue;
        }

        if bands.get(frame_index, &channels, band, cols).is_none() {
            // Kept in the band cache, so owned, in buffers of its own.
            let mut fresh = ChannelBufs::default();
            let got = decode_band(
                tiff,
                jobs,
                want_cols.clone(),
                rows.clone(),
                &mut fresh,
                scratch,
            )?;
            got.own(&mut fresh);
            let covered = got.coverage.clone().expect("a crop's coverage");
            let (got_cols, got_rows) = (covered.cols, covered.rows);
            let decoded: Vec<Decoded> = jobs.iter().map(|j| fresh.take(j.channel)).collect();
            debug_assert_eq!(
                (got_cols.start, got_cols.end),
                cols,
                "probe and decode disagree"
            );
            // A band is keyed by its grid slot, so what is stored has to be the
            // slot's rows. The crop snaps outward to piece boundaries, so trim
            // back to the grid, or the next hit would be offset by up to a whole
            // piece.
            let trimmed = trim_to(decoded, cut_w, &got_rows, &rows);
            // Drawn first: the cache may turn it away.
            blit_band(
                &mut planes,
                &trimmed,
                roi,
                cut_w,
                cols.0,
                &rows,
                t0,
                tw,
                stride,
            );
            if worth_caching {
                bands.put(frame_index, channels.clone(), band, cols, trimmed);
            }
            continue;
        }
        let Some(band_planes) = bands.get(frame_index, &channels, band, cols) else {
            continue;
        };
        blit_band(
            &mut planes,
            band_planes,
            roi,
            cut_w,
            cols.0,
            &rows,
            t0,
            tw,
            stride,
        );
    }

    Ok(planes)
}

// ---------------------------------------------------------------------------
// Building windows off the interface thread
// ---------------------------------------------------------------------------

/// A finished window, ready to upload.
pub(crate) struct Built {
    pub frame_index: usize,
    pub roi: Roi,
    /// Which display channels it holds, in order: the texture each plane goes
    /// to. Whether they are still the channels wanted is the display
    /// revision's question (see [`WindowWorker::take_matching`]).
    pub channels: Vec<usize>,
    pub planes: Vec<Decoded>,
    /// The finite range of each plane, by plane, when the window worker
    /// folded it while it held the planes ([`WindowWorker::request`]'s
    /// `fold`): `Some(None)` when no value of it is finite. `None`, or no
    /// entry, for a plane not folded: of a channel whose track does not grow,
    /// or of a window built on the interface thread, which folds what it
    /// uploads.
    pub ranges: Vec<Option<Option<Window>>>,
}

impl Built {
    /// What [`ranges`](Self::ranges) holds of plane `i`.
    pub(crate) fn range(&self, i: usize) -> Option<Option<Window>> {
        self.ranges.get(i).copied().flatten()
    }
}

/// The most RAM a retained overview may occupy.
///
/// Tiled mode keeps only a small CPU copy even when VRAM is plentiful.
/// This is sized instead at ten times the ~6 MB a fit view of a gigapixel
/// mosaic costs on an ordinary panel, which leaves room for a HiDPI one and
/// refuses the combinations (4K, several float channels) where holding it would
/// cost more than the stall it saves.
pub(crate) const OVERVIEW_MAX_BYTES: usize = 64 << 20;

/// The retention budget for `mode` — see [`Overview::capture`].
pub(crate) fn overview_budget(mode: roi::LargeImageMode, bytes: usize) -> usize {
    match mode {
        roi::LargeImageMode::Preload => roi::preload_budget(bytes),
        roi::LargeImageMode::Tiled => OVERVIEW_MAX_BYTES.min(bytes),
    }
}

/// A frame-spanning window kept in RAM, with everything needed to tell whether
/// it still describes the stack as it is now.
///
/// The point of retaining one is that a view leaving the resident window has
/// *correct* pixels to show at once — coarse, but the right picture — instead of
/// the interface stopping while a new window is cut. Zooming out is the case
/// that needs it: a fine window covers too little ground to be stretched over a
/// wider view, so without a fallback there is nothing to draw and the rebuild
/// has to be waited for.
///
/// It is also the one whole view of such a frame held in memory, so it is what
/// the frame's histograms are binned from ([`crate::histogram`]): the frame
/// itself is never decoded whole.
///
/// Validated where it is *used*, never invalidated where its inputs are written
/// — the same contract as [`WindowWorker::take_matching`]. It is one view's,
/// held in that view's residency, which at the top of every sync drops one
/// that no longer [`matches`](Self::matches): which frame is showing is checked
/// against the frame index, and everything else it depends on against the
/// display [`Revision`] it was captured under: the channel-to-IFD mapping and
/// each channel's texture format (its `layout`), and which channels are on
/// (its `enabled`), since the planes are those of the channels that were on.
/// Those revisions are moved by the only methods that can change what they
/// cover, so nothing has to remember to drop this.
/// Getting it wrong would show pixels from another frame or another channel
/// mapping — or, for a channel whose format changed, upload a buffer of the
/// wrong length, a failed validation that takes the process with it.
pub(crate) struct Overview {
    /// The window itself.
    pub built: Built,
    /// The display revision when this was captured.
    pub revision: Revision,
}

impl Overview {
    /// Retain `built` as the overview, or decline it.
    ///
    /// Declined when it does not span the frame — a window of part of the frame
    /// cannot serve a view of another part — or when its planes are past
    /// `budget`.
    ///
    /// The budget is the mode's, not a constant, and the difference is the
    /// difference between the two modes. Under
    /// [`LargeImageMode::Tiled`](roi::LargeImageMode::Tiled) an overview is a
    /// lucky by-product of a fit-to-window view, worth keeping only while it is
    /// small ([`OVERVIEW_MAX_BYTES`]). Under
    /// [`Preload`](roi::LargeImageMode::Preload) it *is* the mode, and refusing
    /// it would leave the planner asking every frame for a level nothing holds.
    pub(crate) fn capture(
        built: Built,
        width: u32,
        height: u32,
        revision: Revision,
        budget: usize,
    ) -> Option<Overview> {
        if !built.roi.spans_whole_frame(width, height) {
            return None;
        }
        let bytes: usize = built.planes.iter().map(Decoded::bytes).sum();
        if bytes > budget {
            return None;
        }
        Some(Overview { built, revision })
    }

    /// Bytes the retained planes occupy.
    pub(crate) fn bytes(&self) -> usize {
        self.built.planes.iter().map(Decoded::bytes).sum()
    }

    /// Whether this still describes the stack as it is now: the same frame,
    /// under the same display revision — the same channel mapping and
    /// formats, the same channels on.
    pub(crate) fn matches(&self, frame_index: usize, revision: Revision) -> bool {
        self.built.frame_index == frame_index && self.revision == revision
    }

    /// Whether these planes can be uploaded as they stand for `roi`.
    ///
    /// Stricter than [`matches`](Self::matches): the planes were cut to one
    /// window's texture size, so they are the right bytes only for that exact
    /// window. A mismatch is a buffer that does not fit the texture it is
    /// going into. (Which channels they fill is fixed by the revision.)
    pub(crate) fn can_upload(&self, roi: &Roi, frame_index: usize, revision: Revision) -> bool {
        self.matches(frame_index, revision) && self.built.roi == *roi
    }
}

/// What a window is asked for by: the frame, the window, and the display
/// revision it was asked under.
///
/// The whole [`Revision`]: a window is built from the planes of the channels
/// that are on, through the channel-to-IFD mapping in effect, so one asked for
/// before a dimension override is another mapping's pixels and one asked for
/// before a channel was switched on lacks that channel.
type WindowKey = (usize, Roi, Revision);

/// What the window worker is asked for, besides its [`WindowKey`].
struct Job {
    jobs: Vec<ChannelJob>,
    /// Whether the requester decodes in parallel: the worker decodes the
    /// window the way the view would have.
    parallel: bool,
    /// The display channels whose planes' finite range to fold once built
    /// ([`Built::ranges`]).
    fold: [bool; MAX_CHANNELS],
}

/// Builds windows on a thread of its own, so the interface keeps drawing while
/// a new one is prepared.
///
/// Assembling a window is tenths of a second at best on a gigapixel mosaic, and
/// seconds when the view is coarse enough to span most of the file. Doing it
/// inline means the whole interface stops for that long every time the zoom
/// crosses a sampling level — which is exactly when the user is moving fastest.
/// Off-thread, the previous window keeps being drawn, scaled, until the new one
/// is ready: the picture goes momentarily soft instead of the program going
/// momentarily dead.
///
/// A `LatestWorker` ([`crate::worker`]): a request for another window cancels
/// the one being built at its next band, so the window the view has settled on
/// starts as soon as one band allows rather than after a whole stale build. A
/// finished window nobody has taken is kept (`Unclaimed::Keep`) — the view may
/// come back to it.
///
/// Only ever used when there *is* something to keep showing. The first view of a
/// file has nothing to fall back on, so that one is built inline and waited for.
/// `new` returns `None` without the `threads` feature, and every window is then
/// built inline.
pub(crate) struct WindowWorker {
    worker: LatestWorker<WindowKey, Job, Built>,
    /// The worker's bands, which it holds for as long as it builds a
    /// window: what the interface thread holds to a limit that has come
    /// down meanwhile ([`trim`](Self::trim)).
    bands: Arc<Mutex<BandCache>>,
}

impl WindowWorker {
    /// Spawn a worker over `tiff` — the window's own, shared. `None` if the
    /// thread fails to spawn, in which case the caller builds windows inline
    /// as before.
    ///
    /// `bands` is a cache of the worker's own, so the two threads never contend
    /// over one: the interface thread only trims it, and only while no window
    /// is being built ([`trim`](Self::trim)). It is `assemble` that empties it
    /// when a request arrives under another channel layout.
    pub(crate) fn new(tiff: Arc<TiffStack>, bands: BandCache) -> Option<Self> {
        let bands = Arc::new(Mutex::new(bands));
        let held = Arc::clone(&bands);
        // A scratch of its own too, kept from window to window.
        let mut scratch = ReadScratch::default();
        let build =
            move |(frame_index, roi, revision): &WindowKey, job: Job, cancel: &CancelToken| {
                fast_tiff_lib::set_thread_parallel_decode(Some(job.parallel));
                // Nothing is left half written in the bands by a panic, which
                // ends this thread anyway.
                let mut bands = held.lock().unwrap_or_else(PoisonError::into_inner);
                match assemble(
                    &tiff,
                    &mut bands,
                    revision.layout,
                    &job.jobs,
                    roi,
                    *frame_index,
                    cancel,
                    &mut scratch,
                ) {
                    Ok(planes) => {
                        // Folded here, while the planes are in hand, rather
                        // than by the interface thread as it uploads them: a
                        // window is up to twice the view across each axis,
                        // some 33 million samples a channel at full
                        // resolution on a 4K panel, about 12 ms of folding.
                        let ranges = job
                            .jobs
                            .iter()
                            .zip(&planes)
                            .map(|(j, plane)| match plane {
                                Decoded::F32(values) if job.fold.get(j.channel) == Some(&true) => {
                                    Some(crate::channels::shown_range(values))
                                }
                                _ => None,
                            })
                            .collect();
                        Some(Built {
                            frame_index: *frame_index,
                            roi: *roi,
                            channels: job.jobs.iter().map(|j| j.channel).collect(),
                            planes,
                            ranges,
                        })
                    }
                    Err(e) if e.is::<Cancelled>() => None,
                    Err(e) => {
                        log::warn!("window worker: {e:#}");
                        None
                    }
                }
            };
        let worker = LatestWorker::spawn("fasttiff-window", Unclaimed::Keep, build)?;
        Some(WindowWorker { worker, bands })
    }

    /// Whether a window is being built or waiting to be: for tests that
    /// have to wait for the worker to be done.
    #[cfg(test)]
    pub(crate) fn busy(&self) -> bool {
        self.worker.busy()
    }

    /// Hold the worker's bands to their account again, for a limit that has
    /// come down since its last window (the total lowered, or another cache
    /// opened an account): its next window may be a long way off, never while
    /// frames are shown whole. Not while it builds one, which honours the
    /// limit as it keeps bands, and nothing is waited on.
    pub(crate) fn trim(&self) {
        match self.bands.try_lock() {
            Ok(mut bands) => bands.trim(),
            Err(TryLockError::Poisoned(bands)) => bands.into_inner().trim(),
            Err(TryLockError::WouldBlock) => {}
        }
    }

    /// Ask for a window of `jobs`, built under display `revision`, and the
    /// finite range of each plane of the display channels `fold` selects
    /// folded with it ([`Built::ranges`]): those whose slider track grows, so
    /// that the interface thread, which widens the track, does not pass over
    /// every value of the window. Fire and forget: a request for a different
    /// window (or under another revision) cancels the one in progress, and the
    /// same one again is ignored while it is still pending, `fold` included.
    pub(crate) fn request(
        &self,
        frame_index: usize,
        roi: Roi,
        revision: Revision,
        jobs: Vec<ChannelJob>,
        fold: [bool; MAX_CHANNELS],
    ) {
        self.worker.request(
            (frame_index, roi, revision),
            Job {
                jobs,
                parallel: fast_tiff_lib::parallel_decode_enabled(),
                fold,
            },
        );
    }

    /// Take a finished window if it can serve a view needing `required`,
    /// leaving anything else in place.
    ///
    /// The test is [`Roi::serves`] — right sampling, covers the ground — and
    /// deliberately *not* equality with the window that was asked for. The
    /// window asked for is recomputed from the pan and zoom every frame, so
    /// during a gesture no two frames ask for the same rectangle; demanding the
    /// answer match the question meant that by the time a window was built the
    /// question had changed and the work was thrown away. Measured on a
    /// 40000x12788 mosaic, one zoom in and out: 15 windows built, 4 ever shown,
    /// and every one of the other 11 would have served the view that discarded
    /// it.
    ///
    /// The frame and the display revision, though, must be exactly the ones
    /// the view is under: a window built before a dimension override, or a
    /// channel toggle, is refused however well it covers.
    ///
    /// A result that has not been asked about is still not discarded — the view
    /// may be about to want it, and building it again is the expensive thing.
    pub(crate) fn take_matching(
        &self,
        frame_index: usize,
        required: &Roi,
        revision: Revision,
    ) -> Option<Built> {
        self.worker.take_if(|(frame, roi, built_under)| {
            *frame == frame_index && *built_under == revision && roi.serves(required)
        })
    }
}

#[cfg(test)]
#[path = "window_assembly_tests.rs"]
mod assembly_tests;
#[cfg(test)]
#[path = "window_overview_tests.rs"]
mod overview_tests;
#[cfg(test)]
#[path = "window_tests.rs"]
mod tests;
#[cfg(test)]
#[path = "window_worker_tests.rs"]
mod worker_tests;
