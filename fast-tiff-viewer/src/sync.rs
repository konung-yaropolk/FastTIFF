//! Per-frame GPU synchronization: decoding the current frame's channels
//! (inline or via the prefetcher), uploading textures/LUTs, and assembling the
//! 3D volume plan + ray-march uniforms.
//!
//! This is the heart of the viewer and the main reason a `core` crate exists:
//! everything here — which IFD a display channel maps to, when a prefetch is
//! still valid, how the contrast window is rescaled per texture format, when
//! the volume needs rebuilding — is domain logic a second frontend would
//! otherwise have to duplicate.
//!
//! Generic over scivis-render's [`ImageRenderer`] and [`VolumeRenderer`]
//! rather than written for one backend: the frontend's renderer is handed in,
//! and the sync is compiled for it, so a call costs what a call on the
//! backend's own type does. It is what lets this crate build with no backend,
//! and what lets the tests (`sync_tests.rs`) hand it a renderer that keeps
//! what it is sent (`recorder.rs`). What the sync asks of the device it hands
//! on as plain values, so the residency plan, the volume plan and the budget
//! are worked out from numbers, not from a GPU: the 2D limit on every sync and
//! the [`VolumeCaps`] on every volume plan (both fields a backend set when it
//! was made, so a read costs nothing). Free memory is queried once per
//! image layout and once per volume generation, and once more where the 2D
//! textures are given back for the volume.

use crate::camera::{build_volume_params, VolumeChannel};
use crate::display::{ChannelMasks, Display, Revision};
use crate::document::{Document, Window};
use crate::frame::{FrameInputs, ImageInputs, VolumeInputs};
use crate::histogram::{self, Binning, HistogramSource};
use crate::notice::{Notice, Notices, VolumeNote};
use crate::planecache::{DecodeTimer, LayoutPlanes, Pace, PlaneKey};
use crate::prefetch::{build_jobs, ChannelJob, Decoded, PrefetchResult, Samples};
use crate::residency::{InlineBuild, Planned, Residency, VolumeResidency};
use crate::roi::{self, Roi, Serving};
use crate::viewer::{DecodeMode, ViewMode, Viewer, VolumeSettings};
use crate::volume::{
    let_go, BuildKey, Landed, Level, ReductionCause, Step, StepBudget, VolumeBuild, VolumePlan,
};
use crate::volumecache::VolumeUse;
use crate::window;
use crate::worker::{CancelToken, Cancelled};
use scivis_render::budget::{Class, GpuLedger};
use scivis_render::{
    ChannelKind, ChannelUniform, ImageRenderer, Meanwhile, UploadProgress, VolumeCaps,
    VolumeRenderer, MAX_CHANNELS,
};
use std::cell::OnceCell;

/// What the frontend must do after a [`Viewer::sync`] call, beyond drawing.
///
/// What the sync found that the frontend shows — the 2D frame's sampling
/// stride, whether it is past the texture limit, the window resident, whether
/// the volume is built, and the [notices](Viewer::notices) — stays on the
/// [`Viewer`], to be read through its getters: a frontend lays its chrome out
/// before the frame's sync, and so reads what the last one found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncOutcome {
    /// Work the sync started is still to land — a volume build, a finer
    /// window, the histograms it changed — and nothing else will ask for the
    /// frame that shows it: schedule another.
    pub needs_repaint: bool,
}

impl Viewer {
    /// Bring `renderer` up to date with the current state and this frame's
    /// `inputs`: allocate textures for the frame size and channel layout,
    /// upload LUTs and this frame's pixels (2D) or the volume (3D), and push
    /// the window/level + camera uniforms.
    ///
    /// Call once per rendered frame, *before* the draw. In the 3D view the 2D
    /// per-frame decode is skipped entirely — the volume already holds every
    /// slice.
    pub fn sync<R: VolumeRenderer>(
        &mut self,
        renderer: &mut R,
        inputs: &FrameInputs,
    ) -> SyncOutcome {
        let mut outcome = SyncOutcome::default();
        // Which part of the image is on screen, which is the frontend's
        // business: what the residency of the 2D frame is planned against.
        let image = inputs.image;
        // The playback clock, while a movie plays: what the histograms'
        // throttle on this thread is measured against.
        let clock = if self.playback.playing {
            self.playback.last_time
        } else {
            None
        };
        let histograms_wanted = inputs.histograms;
        let pace = self.playback.pace();
        let Some(loaded) = &mut self.document else {
            return outcome;
        };
        // What the renderer holds that no longer describes the document as it
        // stands goes first, all of it in one place: the frame after a scrub,
        // a toggle or an override, the LUTs after a pick, the volume after an
        // override or a new file. Nothing that changes the display model
        // touches what is resident; it moves a revision, and this compares.
        // Everything below may take what is still recorded as current, and
        // what is to be sent first is what it returns.
        let residency = &mut self.residency;
        let pending = residency.begin_sync(&loaded.display, loaded.plane_key(loaded.frame()));
        // While a movie plays with its decode taking more than half the
        // frame interval, a plane left is kept only in exchange for one let
        // go of: a fresh buffer for the next decode would cost it frames.
        let keeping = pace.keeping(residency.decode_took);
        loaded.services.planes.set_keeping(keeping);
        // The volumes kept of a generation the residency has left (another
        // layout, a VRAM limit or an upload out of memory that planned the
        // volume again) will never be shown: let go of. While a movie plays,
        // a volume built is kept only where there is room for it, and out of
        // the 3D view the volumes give way to the decoded planes.
        let volumes = &loaded.services.volumes;
        volumes.retire_before(residency.volume.generation);
        volumes.set_use(match (self.view_mode, pace.interval) {
            (ViewMode::Volume, None) => VolumeUse::Browsing,
            (ViewMode::Volume, Some(_)) => VolumeUse::Playing,
            _ => VolumeUse::Away,
        });
        // A volume of another document, or of the axes before an override, is no
        // use to this one: its GPU memory goes back now, this being the first
        // call that has the renderer.
        if pending.release_volume {
            renderer.release_volume();
        }
        let_go_given_up(&mut residency.volume);
        // Nor does what was said of it.
        if pending.new_volume {
            self.notices.volume_replaced();
        }
        // Whatever below changes the histograms, the frontend drew this
        // repaint's plot before this call and needs another to show them.
        let histograms_before = loaded.services.histograms.version();

        // The display model as of this call, read once: every cache consulted
        // and every request made below is keyed on this revision, so they all
        // agree on which version of the model they serve. Nothing in this call
        // changes the model; the frontend's toggles and overrides have already
        // moved it, at the moment they were made.
        //
        // With it, each channel's GPU texture kind (R8Uint / R16Uint / R32F),
        // picked from the source format at load time — drives both texture
        // allocation and the decode path below — and which channels are on.
        // Held by the display and copied out, so no repaint collects them.
        let current = Current {
            revision: loaded.display.revision(),
            masks: loaded.display.masks(),
            histograms: HistogramDemand {
                wanted: histograms_wanted,
                inline: histograms_wanted && loaded.services.histograms.may_bin_inline(clock),
            },
        };
        let kinds = current.masks.kinds();
        let n_channels = current.masks.len();
        if n_channels == 0 {
            return outcome;
        }

        // Work out what should be resident for this view, and size the textures
        // to it. Keep the whole frame at full resolution when it fits both
        // the device dimensions and the combined channel budget.
        let (frame_w, frame_h) = loaded
            .tiff
            .frames
            .first()
            .map_or((0, 0), |f| (f.width, f.height));
        let large_mode = self.large_image_mode;
        let max_2d = renderer.max_2d_texture_size();
        // Whether the 2D textures were given back in this sync.
        let mut released = false;
        if self.vram_share != residency.vram_share && residency.volume.planned.is_some() {
            let caps = renderer.volume_caps();
            // Of what the driver said when the generation was planned, or
            // since: not asked again. The ledger adds what is held to it, so
            // the volume up does not count against itself.
            let ledger = renderer.gpu_ledger();
            set_gpu_total(ledger, self.vram_share);
            // A lower limit can leave the volume beside the 2D textures
            // smaller than in their place: planned there, and in the 3D
            // view they go below.
            let mut planned = plan_with_2d(
                loaded,
                caps,
                ledger,
                residency.volume.budget_cap,
                &self.volume,
                &inputs.volume,
            );
            let volume = &mut residency.volume;
            let fits = fits_a_voxel(loaded, caps, planned.budget);
            let kept = loaded.services.volumes.holds(volume.generation);
            if volume_still_fits(volume, &planned, fits, kept) {
                // The same generation: previews given up in it stay given up.
                if volume.planned.is_some_and(|old| old.preview.is_none()) {
                    planned.preview = None;
                }
            } else {
                // Invalidate even a completed result waiting on the worker.
                // Its old generation must never override the new ceiling.
                // Part of one being handed over goes back as all of one does.
                if volume.holds_volume() {
                    renderer.release_volume();
                }
                volume.uploaded_generation = None;
                volume.uploaded_dims = None;
                volume.rebuild();
                let_go_given_up(volume);
                if self.view_mode != ViewMode::Volume {
                    loaded.services.volume_builder = None;
                }
                self.notices.volume_replaced();
            }
            // Said of the new plan, before its build lands, as of the first:
            // a lower limit can subsample a volume that fitted, and a higher
            // one undo it.
            if fits {
                self.notices.volume_planned(planned.reduction);
            }
            volume.planned = Some(planned);
        }
        // The volume contains every slice, and the 2D textures are not
        // drawn in the 3D view. They are kept, for an instant way back to
        // the 2D view, where the volume keeps its detail beside them, and
        // given back where it would not (see `settle_2d_textures`):
        // textures nothing was shown in yet included, still waiting on
        // WebGPU's word or sized for a frame whose decode failed. Nothing is
        // asked of the driver here, nor waited on: nothing is sized in their
        // place. A generation still to be planned decides it as it is
        // planned (see `plan_volume_generation`).
        if self.view_mode == ViewMode::Volume {
            released |=
                settle_2d_textures(renderer, loaded, residency, &self.volume, &inputs.volume);
        }
        if residency.image_budget.is_none() || self.vram_share != residency.vram_share {
            if residency.image_budget.is_none() {
                // Asked once a layout; a change of the limit is worked out
                // of what the driver said last. The old layout's textures
                // hold planes this one cannot show: given back first, so the
                // driver counts them free, as the ledger does, and they are
                // never on the GPU beside the ones made in their place.
                if !released {
                    renderer.release_image();
                }
                renderer
                    .gpu_ledger()
                    .observe_driver(renderer.gpu_headroom());
            }
            let ledger = renderer.gpu_ledger();
            set_gpu_total(ledger, self.vram_share);
            let bpt = texel_bytes(kinds);
            let bytes = image_grant(ledger, self.vram_share).max(bpt);
            if residency.image_budget.is_some_and(|old| bytes < old) {
                // An older worker result or retained overview can bypass the
                // new plan. Keep the current pixels if they still fit.
                discard_image_work(loaded, residency, true);
                if residency.roi.is_some_and(|r| r.texture_bytes(bpt) > bytes) {
                    residency.roi = None;
                    residency.frame = None;
                }
                if residency
                    .overview
                    .as_ref()
                    .is_some_and(|o| o.built.roi.texture_bytes(bpt) > bytes)
                {
                    residency.overview = None;
                }
            }
            residency.vram_share = self.vram_share;
            residency.image_budget = Some(bytes);
            log::debug!(
                "2D texture ceiling {bytes} bytes; GPU memory {}",
                renderer.gpu_ledger().report()
            );
        }
        // Size only the window being shown. A finer one may still be under
        // construction. A failed allocation lowers the budget before we
        // plan again, so even the first decode stays within the new limit.
        let target = loop {
            if residency.image_budget == Some(0) {
                if self.view_mode == ViewMode::Volume {
                    break None;
                }
                return outcome;
            }
            let Some(r) = plan_residency(loaded, residency, max_2d, current, &image, large_mode)
            else {
                break None;
            };
            if self.view_mode == ViewMode::Volume {
                // The histogram still needs the full-frame limit above.
                break None;
            }
            match size_image(renderer, loaded, residency, r.show, kinds) {
                Ok(ImageSize::Ready) => break Some(r),
                Ok(ImageSize::Retry) => continue,
                Ok(ImageSize::Pending) => {
                    outcome.needs_repaint = true;
                    return outcome;
                }
                Err(e) => self.notices.decode_failed(&e),
            }
        };

        if pending.upload_luts {
            for (c, lut) in loaded.display.luts().iter().enumerate().take(n_channels) {
                renderer.upload_lut(c, lut);
            }
            residency.luts_uploaded(&loaded.display);
        }

        if self.view_mode == ViewMode::Volume {
            // Nothing will consult the overview until the 2D view comes back,
            // and a volume build wants every byte it can get. Same argument as
            // cutting the band-cache budget once the window worker starts.
            residency.overview = None;
            // The clock moving the frame on, rather than the user's hand.
            let playing = self.playback.playing && !self.playback.scrubbing;
            outcome.needs_repaint = sync_volume(
                loaded,
                &self.volume,
                &inputs.volume,
                self.vram_share,
                playing,
                residency,
                renderer,
                &mut self.notices,
            );
            // The volume holds no 2D frame to bin, so the frame's histograms
            // are decoded for, as the 2D view does for a channel switched off:
            // during 4D playback once a throttle interval, as nothing else
            // starts them.
            if current.histograms.inline {
                histogram::complete(loaded, residency, true);
                // Into the buffers the 2D view decodes into, which it keeps
                // with its textures: with none held here (given back for the
                // volume, or never made), they go again once binned, so a
                // frame moved on in this view, a timepoint of a movie played
                // in it included, keeps no plane of each channel in the RAM
                // the volume is built in beyond what the plane cache's
                // account allows, where they go, so that coming back to a
                // timepoint decodes nothing for its histograms. Not where
                // that RAM is what limits the volume: they are dropped.
                if renderer.gpu_ledger().used(Class::Frame2d) == 0 {
                    let short_of_ram = residency
                        .volume
                        .planned
                        .is_some_and(|p| p.reduction.cause == ReductionCause::HostMemory);
                    let planes = &loaded.services.planes;
                    residency.decode.give_up((!short_of_ram).then_some(planes));
                }
            }
            loaded.services.trim_caches();
            outcome.needs_repaint |= note_histograms(loaded, histograms_before, current, clock);
            return outcome;
        }

        // The decode-parallelism choice for this thread's decodes: Auto follows
        // the playback-keeping-up latch, Serial/Threaded force it off/on. This
        // thread's own, so a save or a volume build running elsewhere keeps its
        // own; the workers serving this view are handed it with each request.
        // A frame too large for one texture is decoded a band at a time, with
        // the user waiting on each one — a second of wall clock that threads cut
        // to a fraction. `Auto` is otherwise driven by the playback latch, which
        // never fires here because nobody plays back a gigapixel stack; an
        // explicit Serial is still honoured, since that is a deliberate choice
        // about CPU use.
        let windowed = target.is_some_and(|r| !r.show.covers_whole_frame(frame_w, frame_h));
        let parallel = self.decode_mode.parallel(self.decode_parallel)
            || (windowed && self.decode_mode == DecodeMode::Auto);
        fast_tiff_lib::set_thread_parallel_decode(Some(parallel));

        if let Some(r) = target {
            let read_ahead = self.playback.playing && !self.decode_parallel;
            let moving = inputs.moving;
            match sync_movie(
                loaded, residency, renderer, current, pace, read_ahead, r, large_mode, moving,
            ) {
                Ok(movie) => {
                    outcome.needs_repaint |= movie.pending || movie.widened;
                    if movie.shown {
                        self.notices.frame_shown();
                    }
                }
                Err(e) => self.notices.decode_failed(&e),
            }
            // What showing the frame did not bin: the channels switched off,
            // a frame already on screen when the histograms were first asked
            // for, or for a frame past the texture limit, its overview. While
            // a movie plays, only the channels switched off, of a frame whose
            // histograms showing it started: a repaint between two frames
            // decodes nothing, and a frame shown while the throttle was shut
            // leaves its histograms to a later one.
            if current.histograms.inline {
                histogram::complete(loaded, residency, clock.is_none());
            }
            // An account comes down when another cache opens one, or the
            // total is lowered: the window worker's bands, the first time
            // the view works in bands, cut the plane cache's. Every cache
            // honours a cut here, at every sync, rather than when next used,
            // which for the plane cache of a view working in bands, or the
            // worker's bands while frames are shown whole, is never.
            loaded.services.trim_caches();
        }
        outcome.needs_repaint |= note_histograms(loaded, histograms_before, current, clock);

        // Window/level goes to the shader in the units its texture actually
        // holds: the file's own for 8-bit (R8Uint holds the raw bytes) and
        // float (R32F holds the raw values), the decoder's 16-bit display scale
        // for everything on R16Uint. The window is held in file units, so that
        // conversion is [`crate::units::SampleUnits::to_texture`], shared with
        // the CPU compositor so the two cannot drift. `is_float` tells the
        // shader which texture to sample; the two integer formats share one
        // sampler. Bounded by MAX_CHANNELS, so built on the stack: this runs
        // every repaint.
        let blank = ChannelUniform {
            min: 0.0,
            max: 0.0,
            enabled: false,
            is_float: false,
        };
        let mut uniforms = [blank; MAX_CHANNELS];
        for (slot, s) in uniforms.iter_mut().zip(loaded.display.settings()) {
            let (min, max) = s.units.to_texture(s.window);
            *slot = ChannelUniform {
                min,
                max,
                enabled: s.enabled,
                is_float: s.kind() == ChannelKind::Float,
            };
        }
        let uniforms = &uniforms[..n_channels];
        // The frontend asked in units of the whole image; the shader has to be
        // told where that lands on whatever is actually resident.
        //
        // The resident window rather than `target.show`, because a finer
        // window may have landed from the worker during the call just made —
        // every path that uploads records the window in the same breath
        // (`Residency::uploaded`), so it is what the textures hold, and
        // mapping from the window that was merely *planned* would draw one
        // frame with the wrong corner of the image.
        let shown = residency.roi.or_else(|| target.map(|r| r.show));
        let (off, scale) = match (shown, loaded.tiff.frames.first()) {
            (Some(r), Some(f)) => r.map_uv(f.width, f.height, image.uv_offset, image.uv_scale),
            _ => (image.uv_offset, image.uv_scale),
        };
        renderer.set_params(uniforms, n_channels as u32, off, scale);
        outcome
    }
}

/// The display model as one [`Viewer::sync`] call sees it, read once at the
/// top: the revision every cache and request is keyed on, and the per-channel
/// formats and flags that go with it. And what the frontend wants of the
/// frame's histograms.
#[derive(Clone, Copy)]
struct Current {
    revision: Revision,
    masks: ChannelMasks,
    histograms: HistogramDemand,
}

/// What a sync does for the histograms of the frame it shows (see
/// [`crate::histogram`]).
#[derive(Clone, Copy)]
struct HistogramDemand {
    /// The frontend shows them
    /// ([`FrameInputs::histograms`](crate::FrameInputs::histograms)): keep
    /// what the read-ahead binned.
    wanted: bool,
    /// And this thread may bin, and decode, for them now: wanted, and not
    /// within the playback throttle of the last time it did.
    inline: bool,
}

/// Close a sync's work on the histograms: when it changed them, start the
/// playback throttle if this thread did the binning, and say whether the
/// frontend needs another frame to draw them. Not while a movie plays: the
/// next frame of it is already scheduled and draws them, a frame later, where
/// asking for one more would draw every frame of the movie twice.
fn note_histograms(
    loaded: &mut Document,
    before: u64,
    current: Current,
    clock: Option<f64>,
) -> bool {
    let histograms = &mut loaded.services.histograms;
    let changed = histograms.version() != before;
    if changed && current.histograms.inline {
        histograms.binned_inline(clock);
    }
    changed && clock.is_none()
}

/// Disabled channels also have allocated textures.
fn texel_bytes(kinds: &[ChannelKind]) -> usize {
    kinds
        .iter()
        .map(|k| k.bytes_per_sample())
        .sum::<usize>()
        .max(1)
}

enum ImageSize {
    Ready,
    Pending,
    Retry,
}

/// Drop the 2D view's work under way, the window worker and the read-ahead
/// with their buffers, and the buffers this thread decodes into: for a plan
/// they may not fit, or a 3D volume that needs what they hold. With
/// `keep_planes`, the planes decoded into those buffers go to the plane
/// cache, as they would when their frame is left; without, they are
/// dropped, and the RAM they held is free.
fn discard_image_work(loaded: &mut Document, residency: &mut Residency, keep_planes: bool) {
    residency.pending_window = None;
    let planes = &loaded.services.planes;
    residency.decode.give_up(keep_planes.then_some(planes));
    loaded.services.window_worker = None;
    loaded.services.prefetch = None;
}

/// Make room in RAM for a 3D volume that what is free there reduces: the 2D
/// view's work under way and its buffers go ([`discard_image_work`]), and
/// the planes the plane cache kept, which a volume built at the detail the
/// screen asks for matters more than, and any volume kept of another
/// generation's. The 2D textures, and the frame in them, stay.
fn make_room_in_ram(loaded: &mut Document, residency: &mut Residency) {
    discard_image_work(loaded, residency, false);
    loaded.services.planes.clear();
    loaded.services.volumes.clear();
}

/// Size the 2D textures for `roi` of the frame, in channels of `kinds`: ready,
/// still waiting on the device's word, or to be planned again and retried,
/// where the GPU refused them.
///
/// The textures are sized in the place of the volume the 2D view keeps for
/// a quick return to the 3D view ([`image_grant`]), and the two can hold up
/// to about twice the VRAM limit together: a driver that pages (DX12's, GL's)
/// moves the volume it does not draw out of the way. One that refuses the
/// textures instead (Vulkan's) gets the volume back first, and is asked for
/// the same textures again: the 2D view, which is on screen, keeps its
/// detail, and the 3D view builds the volume again, to the plan it has,
/// when it comes back. Refused with no volume held, they are asked for at
/// half the size, and the 2D view's budget lowered to that for the rest of
/// the layout.
fn size_image<R: VolumeRenderer>(
    renderer: &mut R,
    loaded: &mut Document,
    residency: &mut Residency,
    roi: Roi,
    kinds: &[ChannelKind],
) -> anyhow::Result<ImageSize> {
    use std::task::Poll;
    let (w, h) = roi.texture_size();
    let why = match renderer.try_ensure_size(w, h, kinds) {
        Poll::Ready(Ok(())) => return Ok(ImageSize::Ready),
        Poll::Pending => return Ok(ImageSize::Pending),
        Poll::Ready(Err(why)) => why,
    };
    // What the textures held is not known to be there any more.
    residency.roi = None;
    residency.frame = None;
    // The budget stands where the volume goes, and with it the work under
    // way and the overview, which fit it.
    if residency.volume.holds_volume() {
        log::warn!(
            "GPU refused {w}x{h} textures beside the 3D volume kept for the way back to the 3D \
             view ({why}); giving the volume back"
        );
        renderer.release_volume();
        residency.volume.volume_given_back();
        return Ok(ImageSize::Retry);
    }
    // Neither the retained overview nor an in-flight decode is guaranteed
    // to fit the smaller budget. Discard them before planning another view.
    residency.overview = None;
    discard_image_work(loaded, residency, true);
    if w == 1 && h == 1 {
        residency.image_budget = Some(0);
        anyhow::bail!("GPU could not allocate even a 1x1 image texture: {why}");
    }
    // A crop may be much smaller than the budget. Halve the failed size
    // itself so every retry asks for strictly fewer bytes.
    let bpt = texel_bytes(kinds);
    let bytes = roi.texture_bytes(bpt);
    let reduced = (bytes / 2).max(bpt);
    log::warn!("GPU refused {w}x{h} textures ({why}), retrying with {reduced} bytes");
    residency.image_budget = Some(reduced);
    Ok(ImageSize::Retry)
}

/// Decide which window to show and record its stride and limits.
/// Frames beyond either the axis limit or the texture memory budget use
/// the large-image planner, which can still show a crop at full resolution.
fn plan_residency(
    loaded: &Document,
    residency: &mut Residency,
    max_axis: u32,
    current: Current,
    image: &ImageInputs,
    mode: roi::LargeImageMode,
) -> Option<Serving> {
    let first = loaded.tiff.frames.first()?;
    let (w, h) = (first.width, first.height);

    // The ordinary case: it fits, so keep doing exactly what was done before.
    // Nothing below this line runs for an image of ordinary size — no planning,
    // no cropping, no extra copy — which is what keeps the machinery for huge
    // frames from costing anything on the frames that do not need it.
    let budget = roi::Budget::new(max_axis, texel_bytes(current.masks.kinds()), mode)
        .with_bytes(residency.image_budget.unwrap_or(roi::DEFAULT_IMAGE_BUDGET));
    residency.over_texture_limit = budget.needs_window(w, h);
    if !residency.over_texture_limit {
        residency.gpu_stride = 1;
        let full = Roi::full(w, h);
        return Some(Serving {
            show: full,
            want: full,
            required: full,
            ready: true,
        });
    }

    let plan = roi::plan(
        w,
        h,
        image.uv_offset,
        image.uv_scale,
        image.viewport,
        budget,
    );

    // An overview held here is of this frame under this revision: the
    // reconcile at the top of the sync dropped any other. A stale one let
    // through would steer `show` at a window whose pixels nobody holds — and
    // the upload site, finding nothing to upload, would fall through to
    // assembling that frame-spanning window synchronously, which is slower
    // than the case this exists to avoid.
    let overview = residency.overview.as_ref().map(|o| o.built.roi);

    // Which of the four cases applies is decided in `roi`, away from the GPU,
    // so it can be tested without one.
    let serving = roi::serve(residency.roi, overview, &plan);
    residency.gpu_stride = serving.show.stride;
    Some(serving)
}

/// What [`sync_movie`] did, when nothing it decoded failed.
struct MovieSync {
    /// A finer window is still being built: keep the frames coming until it
    /// lands.
    pending: bool,
    /// The textures were filled with the frame on screen: a decode failure
    /// said of an earlier one no longer applies.
    shown: bool,
    /// A float channel's slider track, or its measured range, grew to hold
    /// what was shown: the frontend draws it, and the histograms are binned
    /// again over the shared track it moved (the union of the measured
    /// ranges with "Show active range only" on, of the tracks with it off);
    /// during playback once the throttle allows, those held being laid out
    /// over it until then.
    widened: bool,
}

/// The finite range of the planes a sync uploads of each channel whose slider
/// track grows ([`SampleUnits::track_grows`](crate::SampleUnits::track_grows)),
/// every value of them ([`crate::channels::shown_range`]): what the track is
/// widened to hold once they are up ([`Display::widen_bounds`]), and before
/// anything is binned of them, so that the histograms of a frame that widens
/// the track are binned once, over the track it leaves, from the planes in
/// hand. Folded by the read-ahead's worker for the frames it reads ahead,
/// decoded or read in place, and by the window worker for the windows it
/// builds of a frame past the texture limit; here only for the planes
/// decoded or assembled here without either. Nothing is folded of the other
/// channels.
struct Seen {
    grows: [bool; MAX_CHANNELS],
    ranges: [Option<Window>; MAX_CHANNELS],
}

impl Seen {
    /// Nothing seen yet of `display`'s channels.
    fn of(display: &Display) -> Self {
        let mut grows = [false; MAX_CHANNELS];
        for (slot, s) in grows.iter_mut().zip(display.settings()) {
            *slot = s.units.track_grows();
        }
        Seen {
            grows,
            ranges: [None; MAX_CHANNELS],
        }
    }

    /// Note `data`, a plane of channel `channel` being uploaded: by `folded`,
    /// its range as the read-ahead found it, when it folded it (`Some(None)`:
    /// no value of it is finite), or else by folding it here.
    fn note(&mut self, channel: usize, data: Samples<'_>, folded: Option<Option<Window>>) {
        let Samples::F32(values) = data else {
            return;
        };
        if !self.grows.get(channel).is_some_and(|&g| g) {
            return;
        }
        let range = match folded {
            Some(range) => range,
            None => crate::channels::shown_range(values),
        };
        if let Some(range) = range {
            let slot = &mut self.ranges[channel];
            *slot = Some(slot.map_or(range, |had| had.union(range)));
        }
    }

    /// Widen each channel's track to what was noted of it since this was last
    /// asked; whether any moved.
    fn widen(&mut self, display: &mut Display) -> bool {
        let mut widened = false;
        for (c, seen) in self.ranges.iter_mut().enumerate() {
            if let Some(seen) = seen.take() {
                widened |= display.widen_bounds(c, seen);
            }
        }
        widened
    }
}

/// 2D path: decode and upload this frame's enabled channels (from the prefetch
/// worker when its result matches, else inline), then queue the read-ahead for
/// the next frame when `read_ahead` is set.
#[allow(clippy::too_many_arguments)]
fn sync_movie<R: VolumeRenderer>(
    loaded: &mut Document,
    residency: &mut Residency,
    renderer: &mut R,
    current: Current,
    pace: Pace,
    read_ahead: bool,
    plan: Serving,
    mode: roi::LargeImageMode,
    view_moving: bool,
) -> anyhow::Result<MovieSync> {
    let roi = plan.show;
    let revision = current.revision;
    let (kinds, enabled) = (current.masks.kinds(), current.masks.enabled());
    // Whether showing the frame binned anything, by the time the read-ahead
    // is asked for the next one.
    let histograms_before = loaded.services.histograms.version();
    let mut result = Ok(());
    let mut shown = false;
    let mut seen = Seen::of(&loaded.display);
    let mut widened = false;
    let frame_index = loaded.plane_key(loaded.frame());
    let (fw, fh) = loaded
        .tiff
        .frames
        .first()
        .map_or((0, 0), |f| (f.width, f.height));
    // Skip disabled channels (the shader multiplies them out). Re-upload when
    // the textures do not hold this frame as the display now stands — the
    // reconcile dropped the record when the frame or the display revision
    // moved: a channel switched on has nothing in its texture yet, and after a
    // reinterpretation of the axes every channel may read another IFD. A
    // window smaller than the frame also has to be re-cut when the view
    // leaves it. Both are [`Residency::needs_upload`].
    let partial = !roi.covers_whole_frame(fw, fh);
    if residency.needs_upload(&roi) {
        let jobs = build_jobs(loaded, loaded.frame(), enabled);

        let channels: Vec<usize> = jobs.iter().map(|j| j.channel).collect();
        // The window asked for is the overview already held, cut to exactly
        // this texture size. Upload it and skip the decode — this is the arm
        // that makes zooming out cost an upload instead of a rebuild, and
        // without it `show` being the coarse whole-frame window would send the
        // interface thread off to assemble that window synchronously, which is
        // more work than not having an overview at all.
        let from_overview = residency
            .overview
            .as_ref()
            .is_some_and(|o| o.can_upload(&roi, frame_index, revision));
        if from_overview {
            let (tw, th) = roi.texture_size();
            let o = residency.overview.as_ref().expect("checked");
            // Not noted: it was when it was first shown, under this revision,
            // and a track only grows.
            for (channel, plane) in o.built.channels.iter().zip(&o.built.planes) {
                write_texture(renderer, *channel, tw, th, plane);
            }
        } else if partial {
            // Decode only the strips the window covers, a band at a time. This
            // is what keeps a gigapixel frame affordable: the cost follows what
            // is on screen, and neither the frame nor the window has to be held
            // whole in memory.
            //
            // The prefetcher is bypassed here — it decodes whole frames, which
            // is exactly the work being avoided, and a stack of frames this
            // large is not something anyone plays back anyway.
            let assembled = window::assemble(
                &loaded.tiff,
                &mut loaded.services.bands,
                revision.layout,
                &jobs,
                &roi,
                frame_index,
                &CancelToken::never(),
                &mut residency.decode.scratch,
            );
            // A band's worth of scratch, for a frame nobody plays back: not
            // worth holding until the next window.
            residency.decode.scratch.release();
            match assembled {
                Ok(planes) => {
                    let (tw, th) = roi.texture_size();
                    for (job, plane) in jobs.iter().zip(&planes) {
                        upload_texture(renderer, job.channel, tw, th, plane, &mut seen, None);
                    }
                    widened |= seen.widen(&mut loaded.display);
                    // If that was the whole frame, keep it: it is what the next
                    // view leaving its window will fall back on.
                    let built = window::Built {
                        frame_index,
                        roi,
                        channels,
                        planes,
                        ranges: Vec::new(),
                    };
                    let bin = current.histograms.inline;
                    capture_overview(loaded, residency, built, fw, fh, revision, mode, bin);
                }
                Err(e) => result = Err(e),
            }
        } else {
            // The whole frame is wanted, so take the ordinary path — including
            // the prefetched frame when one is ready and matches exactly
            // (display revision, frame index, and channel layout). A mismatch
            // only costs a little redundant work; it can never upload the
            // wrong frame.
            let mut used_prefetch = false;
            // Of a frame read ahead in place, what the worker folded of it:
            // the frame itself is read below, as it is shown.
            let mut folded = Vec::new();
            let ready = loaded
                .services
                .prefetch
                .as_ref()
                .and_then(|p| p.take_matching(revision, frame_index));
            if let Some(mut ready) = ready {
                if ready.channels.is_empty() {
                    folded = std::mem::take(&mut ready.folded);
                } else if prefetch_matches(&ready, &jobs) {
                    for ch in &ready.channels {
                        let data = ch.data.view();
                        seen.note(ch.channel, data, ch.range);
                        upload(renderer, ch.channel, ch.width, ch.height, &roi, data);
                    }
                    used_prefetch = true;
                    widened |= seen.widen(&mut loaded.display);
                    if current.histograms.wanted {
                        // While it goes on reading ahead, a frame it did not
                        // bin is left to it: the next is asked for binned.
                        // One that moved the track too: what is held is laid
                        // out again over the new one meanwhile (see the end).
                        let bin_here = current.histograms.inline && !read_ahead;
                        keep_read_ahead_histograms(loaded, &mut ready, bin_here);
                    }
                }
                // Uploaded and binned, or of no use: either way its buffers
                // are the worker's to decode a later frame into. Of a frame
                // shown, the planes it had to decode are the plane cache's
                // instead, and the worker gets what that gives back: only
                // planes let go of, where the worker took more than half the
                // frame interval over this one.
                if used_prefetch {
                    residency.decode_took = ready.took.or(residency.decode_took);
                    let keeping = pace.keeping(residency.decode_took);
                    loaded.services.planes.set_keeping(keeping);
                }
                if let Some(p) = &loaded.services.prefetch {
                    let keys = used_prefetch.then(|| PlaneKey::of_jobs(revision.layout, &jobs));
                    let cache = &loaded.services.planes;
                    p.recycle(ready, keys.as_deref().map(|keys| (cache, keys)));
                }
            }
            if !used_prefetch {
                // One call decodes every enabled channel; RGB planes share a
                // single decompression pass. Into this view's buffers, which
                // last frame's decode left the right size; and borrowed where
                // the file holds a plane as it is, so an uncompressed plane
                // goes from the mapping straight into its texture. A plane of
                // a frame left and come back to is the plane cache's, and is
                // not decoded again.
                let inline = &mut residency.decode;
                let keys = PlaneKey::of_jobs(revision.layout, &jobs);
                let timer = DecodeTimer::start();
                match inline.read(&loaded.tiff, &jobs, &keys, &loaded.services.planes) {
                    Ok(planes) => {
                        // Timed where it decoded: a frame found kept says
                        // nothing of what the next decode costs.
                        if (0..jobs.len()).any(|i| planes.decoded(i)) {
                            residency.decode_took = timer.took().or(residency.decode_took);
                        }
                        for (job, data) in jobs.iter().zip(planes.views(&inline.bufs)) {
                            let range = folded.iter().find(|(c, _)| *c == job.channel);
                            seen.note(job.channel, data, range.map(|&(_, r)| r));
                            let (w, h) = (job.width, job.height);
                            upload(renderer, job.channel, w, h, &roi, data);
                        }
                        widened |= seen.widen(&mut loaded.display);
                        // The channels to bin, under the key of the stack as
                        // the planes leave it. Keyed here rather than by
                        // `prepare`, which would borrow the file they borrow.
                        let missing = if current.histograms.inline {
                            let key = histogram::HistogramKey::of(loaded);
                            let n = loaded.display.channel_count();
                            let histograms = &mut loaded.services.histograms;
                            histograms.prepare(key, HistogramSource::Frame, n)
                        } else {
                            [false; MAX_CHANNELS]
                        };
                        // Binned from the planes just uploaded, which is all
                        // a histogram of them costs.
                        let binned = histogram::bin_shown(
                            loaded,
                            &missing,
                            jobs.iter()
                                .map(|job| job.channel)
                                .zip(planes.views(&inline.bufs)),
                        );
                        loaded.services.histograms.put(binned);
                    }
                    Err(e) => result = Err(e),
                }
            }
        }
        // Recorded even when the decode failed, so a frame that cannot be
        // decoded is not retried on every repaint.
        residency.uploaded(roi, frame_index, revision);
        shown = result.is_ok();
    }

    // Read-ahead: while playing and keeping up (serial regime), ask the worker
    // to prepare the next frame — decode it, or touch its pages when the view
    // reads it straight from the file — so reaching it costs only the upload.
    // Skipped when behind (parallel decode handles that).
    let n = loaded.frame_count();
    // The window path never consumes whole-frame decodes. Preparing one
    // anyway would defeat the memory bound as soon as playback starts.
    if !partial && read_ahead && n > 1 {
        // Started on the first frame read ahead: a stack that is never played
        // needs no thread for it.
        loaded.services.start_prefetch(&loaded.tiff);
        let next = (loaded.frame() + 1) % n;
        let next_jobs = build_jobs(loaded, next, enabled);
        // Nothing to read ahead of a frame whose planes are all decoded
        // already: the second time round a loop that fits the plane cache.
        // Looked at when the frame or the channels move, not at every
        // repaint between two frames.
        let keys = PlaneKey::of_jobs(revision.layout, &next_jobs);
        let decoded = match &residency.next_held {
            Some((asked, held)) if *asked == keys => *held,
            _ => {
                let held = loaded.services.planes.holds_all(&keys)
                    || residency.decode.holds_all(&next_jobs, &keys);
                residency.next_held = Some((keys, held));
                held
            }
        };
        if let Some(p) = loaded.services.prefetch.as_ref().filter(|_| !decoded) {
            // The worker bins the next frame when this thread could have
            // binned this one and did not: once a throttle interval, and
            // with the binning off this thread. Not every frame, since a
            // frame it bins is published that much later (see
            // `histogram::PLAYBACK_INTERVAL`). A repeat of a request in
            // flight keeps what it asked, so a throttle that opens between
            // two frames bins the one after the next.
            let binned = loaded.services.histograms.version() != histograms_before;
            let binning = (current.histograms.inline && !binned).then(|| Binning::of(loaded));
            // And folds the range of each channel whose track grows, which
            // this thread would otherwise fold as it uploads the frame.
            p.request(
                revision,
                loaded.plane_key(next),
                next_jobs,
                binning,
                seen.grows,
            );
        }
    }

    // A finer window was asked for and what is on screen is the older, coarser
    // one. Take the finished article if it has landed, otherwise ask for it and
    // keep drawing until it does. All of it under this call's revision: a
    // window built, or still being built, before an override or a toggle is
    // neither taken nor counted as in flight.
    let mut pending = false;
    if !plan.ready && plan.want != plan.show {
        let jobs = build_jobs(loaded, loaded.frame(), enabled);

        // Started on first need: a thread is only worth it for a frame too
        // large to upload whole, which is a small minority of what gets
        // opened.
        loaded.services.start_window_worker(&loaded.tiff);

        // Asked against what the view *needs*, not against the rectangle that
        // was requested: the request moves with every frame of a gesture, so
        // insisting the answer match it threw away most of what was built.
        let ready = loaded
            .services
            .window_worker
            .as_ref()
            .and_then(|w| w.take_matching(frame_index, &plan.required, revision));
        match ready {
            Some(built) => {
                // The built window's own geometry, which may be a little larger
                // than what is now wanted — that is what made it usable.
                let roi = built.roi;
                let (tw, th) = roi.texture_size();
                residency.pending_window = None;
                if !matches!(
                    size_image(renderer, loaded, residency, roi, kinds)?,
                    ImageSize::Ready
                ) {
                    return Ok(waiting(loaded, widened));
                }
                // Noted by the ranges the worker folded of the planes as it
                // built them, so this thread passes over none of their values.
                for (i, (channel, plane)) in built.channels.iter().zip(&built.planes).enumerate() {
                    let folded = built.range(i);
                    upload_texture(renderer, *channel, tw, th, plane, &mut seen, folded);
                }
                widened |= seen.widen(&mut loaded.display);
                residency.uploaded(roi, frame_index, revision);
                shown = true;
                let bin = current.histograms.inline;
                capture_overview(loaded, residency, built, fw, fh, revision, mode, bin);
            }
            None => match &loaded.services.window_worker {
                Some(worker) => {
                    // Only ask when what is already being built would not do.
                    // A gesture re-plans every frame, so without this the queue
                    // fills with near-identical requests — 240 of them for 19
                    // distinct windows, measured — and the worker spends the
                    // whole gesture starting over. A window still recorded as
                    // asked for is of this frame under this revision: one asked
                    // for before a scrub, an override or a toggle went at the
                    // reconcile, and no longer counts as in flight.
                    let in_flight = residency
                        .pending_window
                        .is_some_and(|(_, r, _)| r.serves(&plan.required));
                    // While the view is still moving, whatever were started now
                    // would be planned against a zoom that has moved on before
                    // it finished. An animated step passes through every
                    // sampling level between the two rungs, and is at each of
                    // them for a few frames; only the one it lands on is worth
                    // decoding.
                    if !in_flight && !view_moving {
                        worker.request(frame_index, plan.want, revision, jobs, seen.grows);
                        residency.pending_window = Some((frame_index, plan.want, revision));
                    }
                    // Keep the frames coming until it lands; nothing else would
                    // wake the interface once the user stops moving.
                    pending = true;
                }
                None => {
                    // No worker — no threads, or the thread could not start.
                    // Take the stall rather than never sharpening.
                    if !matches!(
                        size_image(renderer, loaded, residency, plan.want, kinds)?,
                        ImageSize::Ready
                    ) {
                        return Ok(waiting(loaded, widened));
                    }
                    // A resize discards the previous pixels, even if the
                    // following synchronous decode fails.
                    residency.frame = None;
                    residency.roi = None;
                    let assembled = window::assemble(
                        &loaded.tiff,
                        &mut loaded.services.bands,
                        revision.layout,
                        &jobs,
                        &plan.want,
                        frame_index,
                        &CancelToken::never(),
                        &mut residency.decode.scratch,
                    );
                    residency.decode.scratch.release();
                    let planes = assembled?;
                    let (tw, th) = plan.want.texture_size();
                    for (job, plane) in jobs.iter().zip(&planes) {
                        upload_texture(renderer, job.channel, tw, th, plane, &mut seen, None);
                    }
                    widened |= seen.widen(&mut loaded.display);
                    // Its twin above records this; leaving it out here
                    // means the next sync re-decodes a window already
                    // uploaded.
                    residency.uploaded(plan.want, frame_index, revision);
                    shown = true;
                    let built = window::Built {
                        frame_index,
                        roi: plan.want,
                        channels: jobs.iter().map(|j| j.channel).collect(),
                        planes,
                        ranges: Vec::new(),
                    };
                    let bin = current.histograms.inline;
                    capture_overview(loaded, residency, built, fw, fh, revision, mode, bin);
                }
            },
        }
    }
    // What showing the frame widened and did not bin over (the throttle on
    // this thread shut, or the read-ahead binning the next frame instead):
    // the histograms held go on being plotted, laid out again over the wider
    // track, until the throttle lets a frame be binned.
    if widened {
        histogram::follow_track(loaded);
    }
    result.map(|()| MovieSync {
        pending,
        shown,
        widened,
    })
}

/// A sync that is waiting on the GPU for the window's textures (see
/// `size_image`): what it widened before it had to wait is still drawn, the
/// histograms held laid out over the wider track meanwhile.
fn waiting(loaded: &mut Document, widened: bool) -> MovieSync {
    if widened {
        histogram::follow_track(loaded);
    }
    MovieSync {
        pending: true,
        shown: false,
        widened,
    }
}

/// Keep the histograms of a frame taken from the read-ahead: the ones its
/// worker binned, and when this thread is to bin (`bin_here`), the channels
/// it did not, from the planes the result holds. The planes stay in `ready`,
/// to go back to the worker.
fn keep_read_ahead_histograms(loaded: &mut Document, ready: &mut PrefetchResult, bin_here: bool) {
    let mut histograms = std::mem::take(&mut ready.histograms);
    // A range change can land while the worker is binning the next frame:
    // the active range switched on or off, or a track a frame shown since has
    // widened.
    if let Some(first) = histograms.first() {
        let track = histogram::shared_track(loaded);
        if (first.lo, first.hi) != (track.lo, track.hi) {
            histograms.clear();
        }
    }
    let channels = &ready.channels;
    if histograms.is_empty() && !bin_here {
        return;
    }
    let mut missing = histogram::prepare(loaded, HistogramSource::Frame);
    if bin_here {
        for h in &histograms {
            if let Some(m) = missing.get_mut(h.channel) {
                *m = false;
            }
        }
        histograms.extend(histogram::bin_shown(
            loaded,
            &missing,
            channels.iter().map(|ch| (ch.channel, ch.data.view())),
        ));
    }
    loaded.services.histograms.put(histograms);
}

/// Keep a frame-spanning build as the overview, so a view leaving the resident
/// window has correct pixels to show at once.
///
/// Moves the planes rather than copying them: [`Decoded`] is deliberately not
/// `Clone`, and copying tens of megabytes on the very path this exists to speed
/// up would give back most of what it saves.
///
/// A build that does not span the frame, or is too large to hold, leaves
/// whatever is already there — an older, coarser overview is still usable, and
/// it is checked against the current frame and display revision on every read
/// anyway (see [`Residency::reconcile`]).
///
/// `revision` is the one `built` was decoded under, which is this sync's: the
/// window worker's results are only taken under the revision they were asked
/// for under.
///
/// With `bin`, a build spanning the frame is also binned for the frame's
/// histograms, kept or not: it is the view of the whole frame they are made
/// from, and one too large to keep can be binned only now. Without this, a
/// frame whose overview is never kept (4K, several float channels) would have
/// no histogram however far it was zoomed out.
#[allow(clippy::too_many_arguments)]
fn capture_overview(
    loaded: &mut Document,
    residency: &mut Residency,
    built: window::Built,
    fw: u32,
    fh: u32,
    revision: Revision,
    mode: roi::LargeImageMode,
    bin: bool,
) {
    if bin
        && built.frame_index == loaded.plane_key(loaded.frame())
        && built.roi.spans_whole_frame(fw, fh)
    {
        histogram::bin_whole_view(loaded, &built);
    }
    let budget = window::overview_budget(
        mode,
        residency.image_budget.unwrap_or(roi::DEFAULT_IMAGE_BUDGET),
    );
    if let Some(o) = window::Overview::capture(built, fw, fh, revision, budget) {
        let (tw, th) = o.built.roi.texture_size();
        log::debug!(
            "overview retained: {}x{} at 1/{}, {} MB",
            tw,
            th,
            o.built.roi.stride,
            o.bytes() / (1 << 20)
        );
        residency.overview = Some(o);
    }
}

/// Send one channel's window to whichever texture its format lives in.
///
/// The common case — the whole frame, full resolution — hands the decoded plane
/// straight to the GPU with no copy, which is what it did before any of this
/// existed. Only a real window pays for the cut.
fn upload<R: ImageRenderer>(
    renderer: &mut R,
    channel: usize,
    width: u32,
    height: u32,
    roi: &Roi,
    data: Samples<'_>,
) {
    if roi.covers_whole_frame(width, height) {
        match data {
            Samples::U8(v) => renderer.upload_channel_u8(channel, width, height, v),
            Samples::U16(v) => renderer.upload_channel_u16(channel, width, height, v),
            Samples::F32(v) => renderer.upload_channel_f32(channel, width, height, v),
        }
        return;
    }
    let (tw, th) = roi.texture_size();
    write_texture(
        renderer,
        channel,
        tw,
        th,
        &window::cut(data, width, height, roi),
    );
}

/// Write an already-sized plane to its texture, noting it in `seen`, by
/// `folded` when its range was folded where it was built (see [`Seen::note`]).
fn upload_texture<R: ImageRenderer>(
    renderer: &mut R,
    channel: usize,
    w: u32,
    h: u32,
    data: &Decoded,
    seen: &mut Seen,
    folded: Option<Option<Window>>,
) {
    seen.note(channel, data.view(), folded);
    write_texture(renderer, channel, w, h, data);
}

/// Write an already-sized plane to its texture.
fn write_texture<R: ImageRenderer>(
    renderer: &mut R,
    channel: usize,
    w: u32,
    h: u32,
    data: &Decoded,
) {
    match data {
        Decoded::U8(v) => renderer.upload_channel_u8(channel, w, h, v),
        Decoded::U16(v) => renderer.upload_channel_u16(channel, w, h, v),
        Decoded::F32(v) => renderer.upload_channel_f32(channel, w, h, v),
    }
}

/// A percentage change only requires decoding again if it changes the
/// actual resolution. A worker result from the old plan must be replaced.
///
/// What is up must be of this generation and of the new plan's size; a
/// build under way, on the thread or on this one (paused there included),
/// or a volume built and being handed to the GPU, must be to the same
/// strides as the new plan's, or it would land a volume of the old one.
/// Built to the same strides it is the same volume, and kept: thrown away,
/// a build without threads loses every sync it has had (a whole volume's in
/// a browser is some seconds). So are the document's volumes kept of the
/// generation (`kept`, [`crate::volumecache`]) where nothing is up (given
/// back for the 2D view's textures, say), when the new plan builds them to
/// the same strides: they are what a build would make again. With nothing
/// up, nothing under way and nothing kept there is nothing to keep, and the
/// generation moves, as a failure is then tried again under the new limit.
fn volume_still_fits(res: &VolumeResidency, planned: &Planned, fits: bool, kept: bool) -> bool {
    let building = res.requested.is_some() || res.inline.is_some() || res.uploading.is_some();
    let same = |old: &Planned| {
        old.reduction.strides == planned.reduction.strides
            && old.reduction.dims == planned.reduction.dims
    };
    let same_plan = res.planned.as_ref().is_some_and(same);
    let up = match res.uploaded_generation {
        // A preview up is a placeholder for the full volume being built, of
        // its own size whatever the plan: it is the full one that has to be
        // the same.
        Some(generation) if res.preview_up => generation == res.generation && building,
        Some(generation) => {
            generation == res.generation && res.uploaded_dims == Some(planned.reduction.dims)
        }
        None => building || (kept && same_plan),
    };
    let under_way = !building || same_plan;
    fits && up && under_way
}

/// 3D path: make sure the volume textures hold the current timepoint, then push
/// the camera + per-channel window params. Returns whether a build is in flight
/// (so the frontend keeps polling).
///
/// The build itself runs on a background thread (`volume::VolumeBuilder`) so
/// neither the initial build nor a 4D timepoint step blocks the UI: until the
/// result lands, the frontend's loading state (initial) or the previous
/// timepoint's volume (4D) stays on screen, and we poll each frame. In the 4D
/// case (`slices > 1`) the volume depth is Z at the current frame_index (time),
/// so playback animates the volume through time; otherwise the frame axis *is*
/// the depth and `time` stays 0.
///
/// Where there is no thread to build on (a browser), or it has died, the build
/// is stepped here instead, [`VolumeInputs::build_units`] of it a sync, and
/// lands the same way some syncs later. While the movie is `playing` it
/// moves on faster than a timepoint is built here: see [`step_inline`].
///
/// A volume that lands into new textures is handed to the renderer
/// [`VolumeInputs::upload_bytes`] of it a sync ([`continue_upload`]), and is
/// built, and drawn, once all of it is up. No other timepoint's build is
/// taken, asked for or stepped meanwhile, with threads or without: the
/// one on show then refills it in one call. Without threads a sync hands a
/// share over or steps a build, not both.
///
/// A stack whose planes take more than [`VolumeInputs::preview_from`] bytes
/// is shown coarse first: each timepoint's [`Level::Preview`] is asked for
/// before its full volume, and drawn until that is up (see
/// [`upload_volume`] for what is drawn while the full volume is handed
/// over). A step through time asks for the new timepoint's preview, latest
/// wins, and the full build of the one left goes. A movie playing over a
/// whole volume asks for the next timepoint's full volume first, refilled
/// in place while full builds keep up with the clock. Once one lags, given
/// up as the clock left its timepoint before it landed, previews follow: a
/// preview under way is finished first and shown as the timepoint it is
/// of, and a full build the movie has played on from goes. The movie moves
/// through time a preview at a time while full volumes cannot keep up, and
/// the timepoint it rests on is built whole. Where no preview is planned, a
/// full build under way of a timepoint the movie has played on from is
/// finished first instead, and shown as the timepoint it is of, with
/// threads as without: asked for afresh at every step, none would land.
///
/// A full volume built is kept, per timepoint, in the document's kept
/// volumes ([`crate::volumecache`]), by the build that made it, and a
/// timepoint whose volume is up neither whole nor being handed over is
/// looked for there before anything is asked for: once a time change, not
/// once a sync ([`kept_volume`]). Found, it lands as a build of it would,
/// with no build and no preview first, refilling the textures there or
/// handed over a share a sync into new ones, and the build under way, which
/// nothing will show then, goes unless it is worth keeping. A 4D movie
/// played round again builds only the timepoints the kept volumes had no
/// room for.
#[allow(clippy::too_many_arguments)]
fn sync_volume<R: VolumeRenderer>(
    loaded: &mut Document,
    view: &VolumeSettings,
    inputs: &VolumeInputs,
    share: roi::VramShare,
    playing: bool,
    residency: &mut Residency,
    renderer: &mut R,
    notices: &mut Notices,
) -> bool {
    let mut needs_repaint = false;
    // Whether a volume built widened a track or a measured range.
    let mut widened = false;
    let time = volume_time(loaded);
    let res = &mut residency.volume;

    let generation = res.generation;
    // In a browser the GPU can refuse a volume after its upload returned (see
    // `take_late_upload_error`): handled as if the upload had failed — when it
    // is the volume still wanted. One of a document since closed is already being
    // replaced, and the new one owes it nothing.
    if let Some((error, bytes)) = renderer.take_late_upload_error() {
        // A volume being handed over is always of the residency's generation
        // (a new one drops it): one the renderer has let go of, part handed
        // over or not, and as one whose upload failed, not handed over again.
        if res.uploaded_generation == Some(res.generation) || res.uploading.is_some() {
            let up = res.uploading.take();
            match &up {
                // Refused beside the volume drawn meanwhile, which went with
                // it: handed over again, alone.
                Some(up) if up.held => retry_alone(res, up),
                Some(up) if up.key.2 == Level::Preview => no_room_for_preview(res, &error),
                None if res.preview_up => no_room_for_preview(res, &error),
                _ => {
                    let beside_2d = renderer.gpu_ledger().used(Class::Frame2d) > 0;
                    out_of_memory(res, notices, &error, bytes, beside_2d);
                    if let Some(up) = &up {
                        if res.generation == generation {
                            res.built_frame = Some(up.key.1);
                            res.preview_up = false;
                        }
                    }
                }
            }
            if let Some(mut up) = up {
                if up.held {
                    up.held = false;
                    res.uploading = Some(up);
                } else {
                    // The renderer has let go of its part already.
                    let_go(up.volume);
                }
            }
        }
    }
    // The next share of a volume being handed over, before anything is
    // built or asked for: once it is all up, it is built for the rest of
    // this sync to see.
    let handed = res.uploading.is_some();
    if let Some(of) = res.uploading.as_ref().map(|up| up.key.1) {
        let more = continue_upload(renderer, res, notices, inputs.upload_bytes);
        // A timepoint the movie has played on from: the one on show is
        // built next.
        needs_repaint |= more || of != time;
    }
    // Whether some of it is still to be handed over after this sync's share.
    let handing = res.uploading.is_some();
    // Until the GPU has said there was room for the volume, it is not drawn,
    // and nothing else may ask for the frame that will draw it.
    if renderer.volume_pending() {
        needs_repaint = true;
    }

    // A failure is of the timepoint it was on show for: another timepoint is
    // built as usual, and the failed one is tried again, once, when it is
    // back on show, as any timepoint left and come back to is built again.
    if res.failed.is_some_and(|failed| failed != time) {
        res.failed = None;
    }
    // Not wanted while it is up, or being handed over, or while its build
    // has failed (said once, and not asked for again on every frame).
    let handing_this = res
        .uploading
        .as_ref()
        .is_some_and(|up| (up.key.0, up.key.1) == (res.generation, time));
    let whole_up = res.built_frame == Some(time) && !res.preview_up;
    if whole_up || res.failed == Some(time) || handing_this {
        // Back on such a timepoint before the build of the one left for it
        // landed: that build is not waited for, or a frontend waiting for
        // builds to end (an animation) would wait for ever. The thread
        // finishes it and keeps it, a full volume among the volumes kept,
        // for when its timepoint is back. Here it is let go of, and its
        // memory with it, unless the movie is playing on to its timepoint,
        // where it goes on from where it stopped (see `step_inline`).
        if res.requested.is_some_and(|(_, of, _)| of != time) {
            res.requested = None;
        }
        if !playing {
            res.inline = None;
        }
        // A timepoint looked for and not found may be kept meanwhile (by the
        // build of it the thread finishes): looked for again when it is back.
        res.kept_missed = None;
    } else {
        // Planned once a generation, not once a frame or a build: the driver
        // is asked what is free (it can cost a system call or two), and the
        // reduction worked out, before the first build is asked for. Every
        // timepoint is then built to it, whatever the view's scale or the
        // screen do meanwhile, and what the view will show is said before
        // it lands. A change of the VRAM limit plans it again (see `sync`).
        let caps = renderer.volume_caps();
        let planned = match res.planned {
            Some(planned) => planned,
            None => {
                plan_volume_generation(renderer, loaded, residency, share, view, inputs, notices)
            }
        };
        let res = &mut residency.volume;
        if !fits_a_voxel(loaded, caps, planned.budget) {
            notices.set(Notice::Volume(VolumeNote::NoRoom(
                "no memory available for a volume".into(),
            )));
            return false;
        }
        // The preview of the timepoint on show, first, where one is planned
        // and it is not up; else its full volume. A full build of it under
        // way is not given up for a preview. Nor, while the movie plays
        // over a whole volume of this generation, is the full volume of the
        // timepoint on show asked for after a preview: it refills the
        // textures there in one call, as a stack without previews does,
        // and a preview at every step would show the movie coarse and sharp
        // in turn. Previews follow once the full volumes lag: a full build
        // under way is of a timepoint the clock has left before it landed,
        // or a preview is under way already.
        let full = (res.generation, time, Level::Full);
        let full_under_way =
            res.requested == Some(full) || res.inline.as_ref().is_some_and(|i| i.key == full);
        let whole_drawn = res.uploaded_generation == Some(res.generation)
            && res.built_frame.is_some()
            && !res.preview_up;
        let lagging = res.requested.is_some_and(|(generation, of, level)| {
            generation == res.generation && (level == Level::Preview || of != time)
        });
        let full_first = playing && whole_drawn && !lagging;
        let want = match planned.preview {
            Some(_) if res.built_frame != Some(time) && !full_under_way && !full_first => {
                (res.generation, time, Level::Preview)
            }
            _ => full,
        };
        // What was built, and the key it was built under.
        let mut landed = None;
        let mut handled = false;
        // Started on first 3D use, over the same stack as the window — so a
        // stack held in memory gets one too.
        loaded.services.start_volume_builder(&loaded.tiff);
        if handing {
            // The volume of another timepoint is still being handed over (the
            // movie has played on from it, or the time was moved): it is
            // finished first, with threads as without, and the one on show
            // asked for once it is all up, to refill it in one call. Taken
            // now, a newer build would replace it from its first share, and
            // a movie whose timepoints build sooner than a new volume is
            // handed over would never show one; asked for now, it would be a
            // second whole volume in memory beside the first.
            needs_repaint = true;
            handled = true;
        } else if let Some(kept) = kept_volume(loaded, res, time) {
            // Built before, and kept: handed over as a build of it would
            // be, with no build, and no preview first.
            landed = Some((Ok(kept), full));
            handled = true;
        } else if let Some(builder) = &loaded.services.volume_builder {
            // While the movie plays, a preview under way of a timepoint it
            // has played on from is finished first, and shown as the one it
            // is of: asked for afresh at every step, none would land. So is
            // a full build, where no preview is planned, as on this thread
            // (see `step_inline`): it is the only build there is, and is kept
            // for when its timepoint comes round again.
            let finished_first = |level| level == Level::Preview || planned.preview.is_none();
            let key = match res.requested {
                Some(asked @ (generation, of, level))
                    if playing
                        && generation == res.generation
                        && of != time
                        && finished_first(level) =>
                {
                    asked
                }
                _ => want,
            };
            if let Some(built) = builder.take_matching(key) {
                landed = Some((built, key));
                handled = true;
            } else if builder.request(res.generation, plan_for(loaded, caps, &planned, key)) {
                // Asked every frame until it is answered: a repeat of the
                // request in flight is one lock and changes nothing, and it is
                // what notices the worker has died.
                res.requested = Some(key);
                // In flight: poll again next frame (the previous volume /
                // loading screen stays up meanwhile).
                needs_repaint = true;
                handled = true;
            }
            // Refused: the worker died (a build panicked, this one included),
            // so fall through to building it here.
        }
        if !handled && handed {
            // A sync hands a share of one volume over or builds a share of
            // the next, not both: either is a frame's worth.
            needs_repaint = true;
        } else if !handled {
            let units = inputs.build_units;
            let (step, key, overtaken) =
                step_inline(loaded, res, caps, &planned, want, playing, units);
            // A newer timepoint's volume was shown while it was built: it
            // is not shown after that one, but on its own timepoint only.
            let shown = !overtaken || key.1 == time;
            match step {
                Step::Working => {
                    res.requested = Some(key);
                    needs_repaint = true;
                }
                Step::Ready(volume) => {
                    // Kept as the background builder keeps what it builds.
                    let timepoints = loaded.volume_timepoints();
                    let landing = loaded.services.volumes.deposit(key, volume, timepoints);
                    match shown {
                        true => landed = Some((Ok(landing), key)),
                        false => let_go(landing.packed),
                    }
                }
                Step::Failed(why) if shown => landed = Some((Err(why), key)),
                // Tried again when its timepoint is on show.
                Step::Failed(_) => {}
            }
            if !shown {
                // The timepoint on show is built next.
                res.requested = None;
                needs_repaint = true;
            }
        }
        if let Some((built, key)) = landed {
            let display = &mut loaded.display;
            let (wider, more) = land(renderer, display, built, key, res, notices, inputs);
            widened |= wider;
            // Still being handed over, a timepoint the movie has played on
            // from, or a preview: the one on show, or its full volume, is
            // built next.
            needs_repaint |= more || key.1 != time || key.2 == Level::Preview;
        }
    }

    // The frontend draws the wider track, and the histograms held go on
    // being plotted over it until the 2D frame is binned again (see
    // `histogram::complete`), as the 2D view does (see `sync_movie`).
    if widened {
        histogram::follow_track(loaded);
        needs_repaint = true;
    }

    renderer.set_volume_interp(view.interp);
    let [vw, vh] = inputs.viewport.whole();
    renderer.set_volume_target(vw, vh, inputs.downscale);
    renderer.set_volume_params(ray_march_params(loaded, view, inputs));
    // A rebuild started this frame (the GPU ran out of memory): its loading
    // and its result need frames of their own, wherever the view is.
    needs_repaint || residency.volume.generation != generation
}

/// The full volume of timepoint `time` the document's kept volumes hold
/// ([`crate::volumecache`]), of the residency's generation, for the view to
/// hand over in the place of a build of it. Looked for once while the
/// timepoint is on show and not up, not at every sync while its build is
/// under way: a look that found nothing is not made again until another
/// timepoint is looked for, a volume lands, or the timepoint whose volume
/// is up is back on show ([`VolumeResidency::kept_missed`]).
///
/// Found, it lands in the place of the build under way, which will not be
/// shown now: the volume landing is newer, and that build's request is let
/// go of. The build goes on only where it is worth finishing: a full volume
/// of another timepoint, of this generation, that the kept volumes have
/// room for, or, where they have none, of the next timepoint a movie
/// playing on from this one would ask to be built, every one between being
/// kept, where its timepoint takes it when it is on show. Any other is
/// stopped: run to its end, kept nowhere and taken by nobody, it was a
/// build's time and a volume's memory for nothing, at every step of a movie
/// the kept volumes were full for. A build that goes on with threads is
/// finished on the builder's, kept, and taken only if its timepoint is on
/// show first; one on this thread is marked overtaken, and lands only on
/// its own timepoint (see [`sync_volume`]): finished at any other, it would
/// land after the newer volume, and the movie would go back in time.
///
/// Whether there is room, and which timepoint is the next lacking, are asked
/// only where a full build of another timepoint of this generation is under
/// way, and then once: not at every timepoint found while nothing is built,
/// as in a movie whose volumes are all kept. The next lacking is a pass over
/// the stack's timepoints.
fn kept_volume(loaded: &Document, res: &mut VolumeResidency, time: usize) -> Option<Landed> {
    let key = (res.generation, time);
    if res.kept_missed == Some(key) {
        return None;
    }
    let volumes = &loaded.services.volumes;
    let Some(packed) = volumes.get(key.0, time) else {
        res.kept_missed = Some(key);
        return None;
    };
    let (room, next) = (OnceCell::new(), OnceCell::new());
    let timepoints = loaded.volume_timepoints();
    let worth = |&(generation, of, level): &BuildKey| {
        generation == key.0
            && of != time
            && level == Level::Full
            && (*room.get_or_init(|| volumes.would_keep())
                || *next.get_or_init(|| volumes.next_missing_after(key.0, time, timepoints))
                    == Some(of))
    };
    if let Some(builder) = &loaded.services.volume_builder {
        // A finished build of it the builder holds is this same volume, a
        // second handle on it: let go of, not left to be taken later.
        drop(builder.take_matching((key.0, time, Level::Full)));
        builder.cancel_unless(worth);
    }
    match &mut res.inline {
        Some(inline) if worth(&inline.key) => inline.overtaken = true,
        slot => *slot = None,
    }
    Some(Landed {
        packed,
        stats: None,
    })
}

/// The timepoint `loaded`'s volume is of: the one on screen of a 4D stack,
/// whose depth is Z, and `0` otherwise, where the depth is the frame axis.
pub(crate) fn volume_time(loaded: &Document) -> usize {
    if loaded.display.dims().slices > 1 {
        loaded.frame()
    } else {
        0
    }
}

/// `units` more of a volume build on this thread, and the key it is built
/// under: of the build the residency holds when it is the one wanted, else
/// of a new one of `want`, to the strides `planned` gives its level, on a
/// renderer with `caps`, in its place. A step through time leaves the last
/// timepoint's half-built volume, as the background builder does (latest
/// wins).
///
/// Except while the movie is `playing`. The clock moves on faster than a
/// timepoint is built here (at least a depth of every channel a sync), and
/// a build replaced at every step would never land: the view would stay on
/// the last timepoint built while the frame counter ran on. So a preview
/// under way is finished first, whichever timepoint is on show by then, and
/// lands as the one it is of; the timepoint then on show is built next. The
/// view moves through time a preview at a time, as it did a full volume at
/// a time when each was built in one sync, but without the page freezing
/// for each. A full build the movie has played on from is given up for the
/// preview of the timepoint on show (`want`, see [`sync_volume`]), unless
/// no preview is planned: then it is finished first, as a preview is.
///
/// Also says whether the build was overtaken ([`InlineBuild::overtaken`]):
/// a newer timepoint's volume, found among the volumes kept, was shown
/// while it was under way.
fn step_inline(
    loaded: &Document,
    res: &mut VolumeResidency,
    caps: VolumeCaps,
    planned: &Planned,
    want: BuildKey,
    playing: bool,
    units: u32,
) -> (Step, BuildKey, bool) {
    let generation = res.generation;
    let finished_first = playing && planned.preview.is_none();
    let resume = |key: BuildKey| {
        key.0 == generation
            && (key == want || (playing && key.2 == Level::Preview) || finished_first)
    };
    let inline = match &mut res.inline {
        Some(inline) if resume(inline.key) => inline,
        slot => {
            // Let go of the one it replaces first: both at once would be
            // twice the memory.
            *slot = None;
            let plan = plan_for(loaded, caps, planned, want);
            match VolumeBuild::new(&loaded.tiff, &plan) {
                Ok(build) => slot.insert(InlineBuild {
                    key: want,
                    build,
                    overtaken: false,
                }),
                Err(why) => return (Step::Failed(why), want, false),
            }
        }
    };
    let (key, overtaken) = (inline.key, inline.overtaken);
    let step = inline.build.step(
        &loaded.tiff,
        &CancelToken::never(),
        StepBudget::Units(units),
    );
    let done = match step {
        Ok(Step::Working) => return (Step::Working, key, overtaken),
        Ok(done) => done,
        Err(Cancelled) => Step::Failed("the volume build was cancelled".into()),
    };
    // Done with, either way.
    res.inline = None;
    (done, key, overtaken)
}

/// What the build `key` asks for is planned to: its timepoint of `loaded`,
/// on a renderer with `caps`, to the strides `planned` gives its level.
fn plan_for(
    loaded: &Document,
    caps: VolumeCaps,
    planned: &Planned,
    (_, time, level): BuildKey,
) -> VolumePlan {
    let strides = match (level, planned.preview) {
        (Level::Preview, Some(strides)) => strides,
        _ => planned.reduction.strides,
    };
    plan_volume(loaded, caps, time, strides, level)
}

/// The build `key` asks for has finished: start uploading what it built
/// ([`upload_volume`]), or say why there is nothing, and record that, so
/// that it is not asked for again until something changes. Returns whether
/// the volume's brightest voxels widened a channel's slider track, a change
/// the panels have to be drawn again to show, and whether there is more of
/// it to hand over.
///
/// A preview widens the tracks too, to values the data holds: each of its
/// voxels is an average of samples. A preview that could not be built is
/// not said, nor tried again this generation. The full volume is built
/// next, and says why if it cannot be.
fn land<R: VolumeRenderer>(
    renderer: &mut R,
    display: &mut Display,
    built: Result<Landed, String>,
    key: BuildKey,
    res: &mut VolumeResidency,
    notices: &mut Notices,
    inputs: &VolumeInputs,
) -> (bool, bool) {
    res.requested = None;
    // A volume up may go again (given back for the 2D view's textures, say)
    // with its timepoint on show: the kept volumes are looked at again then.
    res.kept_missed = None;
    let (_, time, level) = key;
    match built {
        Ok(volume) => {
            log_build(&volume, key);
            let widened = widen_to_volume(display, &volume.packed);
            let more = upload_volume(
                renderer,
                volume.packed,
                key,
                res,
                notices,
                inputs.upload_bytes,
            );
            (widened, more)
        }
        Err(why) if level == Level::Preview => {
            log::warn!("no 3D preview of timepoint {time}: {why}");
            no_preview(res);
            (false, false)
        }
        Err(why) => {
            notices.set(Notice::Volume(VolumeNote::Failed(why)));
            res.failed = Some(time);
            (false, false)
        }
    }
}

/// No more previews this generation: the full volume is asked for at once.
fn no_preview(res: &mut VolumeResidency) {
    if let Some(planned) = res.planned.as_mut() {
        planned.preview = None;
    }
}

/// The GPU had no room for a preview (`why`), and let go of every volume it
/// held: none is up, and the full volume is asked for next, without one.
fn no_room_for_preview(res: &mut VolumeResidency, why: &scivis_render::VolumeUploadError) {
    log::warn!("3D preview not shown: {why}");
    no_preview(res);
    res.uploaded_generation = None;
    res.uploaded_dims = None;
    res.built_frame = None;
    res.preview_up = false;
}

/// The GPU had no room for the volume `up` beside the one drawn while it
/// was handed over, and let go of both: neither is up, and `up` is handed
/// over again from its first share, alone, on the next sync.
fn retry_alone(res: &mut VolumeResidency, up: &crate::residency::Uploading) {
    log::warn!(
        "no room for the {:?} 3D volume beside the one drawn; handing it over alone",
        up.volume.layout.dims
    );
    res.uploaded_generation = None;
    res.uploaded_dims = None;
    res.built_frame = None;
    res.preview_up = false;
}

/// This frame's ray-march params: the camera, and each channel's window,
/// switch and isosurface colour, from the display and the view.
///
/// Apart from [`sync_volume`], because it asks nothing of the renderer. Not
/// generic, it is compiled once, in this crate, beside the helpers it calls,
/// as it was when the sync took one concrete backend. Left inside the generic
/// sync, it is compiled in the frontend's crate, where those helpers are
/// across a crate boundary: so built, a 3D sync measured some 55 ns (a tenth)
/// slower than with the concrete backend, under the release profile's fat
/// LTO, and apart it is within 10 ns of that.
fn ray_march_params(
    loaded: &Document,
    view: &VolumeSettings,
    inputs: &VolumeInputs,
) -> scivis_render::VolumeParams {
    // Per-channel window/level, in the sampled texture's units: normalized the
    // way the volume builder normalized the voxels (integers as unorm, floats
    // over the channel's span), which is
    // [`crate::units::SampleUnits::to_unorm`].
    // Bounded by MAX_CHANNELS, so it lives on the stack — this runs every 3D
    // frame and has no business calling the allocator.
    let blank = VolumeChannel {
        min: 0.0,
        max: 0.0,
        is_float: false,
        enabled: false,
        albedo_t: 1.0,
    };
    let mut windows = [blank; MAX_CHANNELS];
    let n = loaded.display.channel_count().min(MAX_CHANNELS);
    for (c, (slot, s)) in windows
        .iter_mut()
        .zip(loaded.display.settings())
        .enumerate()
    {
        let is_float = s.kind() == ChannelKind::Float;
        let (min, max) = s.units.to_unorm(s.window);
        // The isosurface paints one fixed colour, taken from the LUT's
        // brightest point rather than its top entry — a contrast-stretched
        // palette ends black, and sampling the top would render nothing at all.
        let albedo_t = loaded
            .display
            .lut(c)
            .map_or(1.0, scivis_render::brightest_lut_t);
        *slot = VolumeChannel {
            min,
            max,
            is_float,
            enabled: s.enabled,
            albedo_t,
        };
    }
    let windows = &windows[..n];

    let (w, h) = loaded.dimensions().unwrap_or((1, 1));
    let cam = view.camera((w, h, loaded.volume_depth()), inputs.pose.as_ref());
    // The gain, decided here rather than in the shader because which of the
    // three answers applies depends on the mode — see [`crate::brightness`].
    let brightness = match view.render {
        scivis_render::VolumeRender::Mip => view.mip_brightness,
        scivis_render::VolumeRender::Alpha if view.volume_autolevel => {
            crate::brightness::autolevel(view.density)
        }
        scivis_render::VolumeRender::Alpha => view.volume_brightness,
        // Surface returns a shaded hit rather than an accumulation, and has its
        // own shading constants.
        scivis_render::VolumeRender::Surface => 1.0,
    };
    let mut params = build_volume_params(
        &cam,
        windows,
        inputs.aspect(),
        view.render,
        view.density,
        view.iso,
        brightness,
    );
    // However large the volume and the panel, a frame stays a bounded amount
    // of GPU work: see `scivis_render::FRAME_SAMPLE_BUDGET`.
    params.max_steps = inputs.max_steps(windows.len(), view.interp);
    params
}

/// Snapshot everything the volume builder needs (see [`VolumePlan`]): the
/// dimensions come from the stack's (possibly manually overridden) metadata so a
/// channels/frames swap is honored, `time` is the 4D timepoint to build,
/// `caps` how the renderer stores it, `strides` the reduction planned for
/// the generation ([`plan_reduction`]), or for its previews, and `level`
/// which of the two it is.
pub(crate) fn plan_volume(
    loaded: &Document,
    caps: VolumeCaps,
    time: usize,
    strides: (u32, u32, u32),
    level: Level,
) -> VolumePlan {
    let dims = loaded.display.dims();
    VolumePlan {
        format: volume_format(loaded, caps),
        units: loaded.display.settings().iter().map(|s| s.units).collect(),
        rgb: loaded.display.layout().shown_as_rgb(),
        channels: dims.channels,
        slices: dims.slices,
        frames: dims.frames,
        time,
        strides,
        level,
        planes: Some(LayoutPlanes::new(
            &loaded.services.planes,
            loaded.display.revision().layout,
        )),
    }
}

/// How the full volume of `loaded` is reduced in a generation of `budget`
/// bytes on a renderer with `caps` ([`plan_reduction`]), and the strides of
/// its preview, where it has one ([`plan_preview`]), of `view`'s voxel
/// scale, for the screen `inputs` gives.
///
/// A preview is on the GPU beside the full volume while that is handed over
/// ([`upload_volume`]), so where there is one the full volume is planned to
/// the budget less the room a preview may take
/// ([`crate::volume::preview_room`]): the two together take no more than the
/// budget, which is the VRAM limit's. That gives up detail only where the
/// budget reduces the full volume, and then an eighth of the budget at most,
/// or 32 MiB.
pub(crate) fn plan_levels(
    loaded: &Document,
    caps: VolumeCaps,
    budget: usize,
    view: &VolumeSettings,
    inputs: &VolumeInputs,
) -> (crate::volume::VolumeReduction, Option<(u32, u32, u32)>) {
    if previewed(loaded, caps, inputs) {
        let room = crate::volume::preview_room(budget);
        let full = plan_reduction(loaded, caps, budget - room, view, inputs);
        if let Some(strides) = plan_preview(loaded, caps, budget, &full, view, inputs) {
            return (full, Some(strides));
        }
    }
    (plan_reduction(loaded, caps, budget, view, inputs), None)
}

/// Whether `loaded`'s volume is shown as a preview first: whether the planes
/// of the timepoint on show take more than [`VolumeInputs::preview_from`]
/// bytes of the file ([`crate::volume::source_bytes`]), every one of which
/// the full volume reads, whatever its strides.
fn previewed(loaded: &Document, caps: VolumeCaps, inputs: &VolumeInputs) -> bool {
    let plan = plan_volume(loaded, caps, volume_time(loaded), (1, 1, 1), Level::Full);
    crate::volume::source_bytes(&loaded.tiff, &plan) > inputs.preview_from
}

/// The strides of the preview of `loaded`'s volume, shown while each
/// timepoint's full volume, reduced as `full`, builds
/// ([`crate::volume::preview_strides`]), in a generation of `budget` bytes on
/// a renderer with `caps`, of `view`'s voxel scale, for the screen `inputs`
/// gives. `None` when a preview would be no smaller than the full volume.
fn plan_preview(
    loaded: &Document,
    caps: VolumeCaps,
    budget: usize,
    full: &crate::volume::VolumeReduction,
    view: &VolumeSettings,
    inputs: &VolumeInputs,
) -> Option<(u32, u32, u32)> {
    let (w, h) = loaded.dimensions().unwrap_or((0, 0));
    crate::volume::preview_strides(
        (w, h, loaded.volume_depth()),
        loaded.display.channel_count().min(MAX_CHANNELS),
        volume_format(loaded, caps),
        budget,
        view.scale,
        (caps.max_3d_size, crate::volume::detail_cap(inputs.screen)),
        full,
    )
}

/// How the volume of `loaded` is reduced to fit, and why (see
/// [`crate::volume::choose_strides`]): in `budget` bytes on a renderer with
/// `caps`, giving up first the axis `view`'s voxel scale says is finest,
/// and keeping no more detail than the screen `inputs` gives can use. Of the
/// volume [`crate::volume::build_volume`] builds: the frame's width and
/// height, the volume's depth, and a channel per display channel, up to
/// [`MAX_CHANNELS`].
pub(crate) fn plan_reduction(
    loaded: &Document,
    caps: VolumeCaps,
    budget: usize,
    view: &VolumeSettings,
    inputs: &VolumeInputs,
) -> crate::volume::VolumeReduction {
    let (w, h) = loaded.dimensions().unwrap_or((0, 0));
    crate::volume::choose_strides(
        (w, h, loaded.volume_depth()),
        loaded.display.channel_count().min(MAX_CHANNELS),
        volume_format(loaded, caps),
        budget,
        view.scale,
        caps.max_3d_size,
        crate::volume::detail_cap(inputs.screen),
    )
}

/// The texel format a volume of `loaded`'s channels is stored in on a
/// renderer with `caps`: the one every channel's kind fits.
fn volume_format(loaded: &Document, caps: VolumeCaps) -> scivis_render::pack::TexelFormat {
    // The volume kind of each channel's units (a channel of 64-bit integers
    // is one of its own), on the stack: bounded by MAX_CHANNELS, and asked
    // for on every 3D frame a build is outstanding.
    let settings = loaded.display.settings();
    let n = settings.len().min(MAX_CHANNELS);
    let mut volume_kinds = [scivis_render::VolumeKind::U8; MAX_CHANNELS];
    for (slot, s) in volume_kinds.iter_mut().zip(&settings[..n]) {
        *slot = s.units.volume_kind();
    }
    caps.texel_format(scivis_render::pack::common_kind(&volume_kinds[..n]))
}

/// Widen the slider track of each channel whose track grows
/// ([`SampleUnits::track_grows`](crate::SampleUnits::track_grows)) to the
/// largest finite value its volume `packed` holds, as the 2D view widens it
/// to each frame it shows (see `Seen`): a slice far brighter than the first
/// can then be reached from the 3D view too. Read off the volume's brick
/// maxima, one for every 4096 voxels, and put back into file units through
/// the map the builder stored the values with: of a value a half-float
/// volume saturated, the value it shows as. Returns whether a track moved.
fn widen_to_volume(display: &mut Display, packed: &scivis_render::pack::PackedVolume) -> bool {
    let mut widened = false;
    for (c, maxima) in packed.bricks.max.iter().enumerate() {
        let Some(s) = display.settings().get(c) else {
            break;
        };
        if !s.units.track_grows() {
            continue;
        }
        let (scale, offset) = s.units.volume_affine();
        let top = maxima
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let top = (top - offset) / scale;
        widened |= display.widen_bounds(c, Window::new(top, top));
    }
    widened
}

/// Say at debug level what building `volume` (under `key`) took: where
/// entering 3D spends its time, for whoever runs with the log on. Or that it
/// was kept from before, and took nothing.
fn log_build(volume: &Landed, (_, time, level): BuildKey) {
    let Some(stats) = &volume.stats else {
        log::debug!(
            "3D {level:?} volume {:?} (timepoint {time}) kept from before: no build",
            volume.packed.layout.dims
        );
        return;
    };
    log::debug!(
        "3D {level:?} volume {:?} (timepoint {time}) built: {} IFD reads, {} bytes decoded, \
         {} borrowed from the file, {} from the plane cache, {:?}",
        volume.packed.layout.dims,
        stats.ifd_reads,
        stats.bytes_decoded,
        stats.bytes_borrowed,
        stats.bytes_kept,
        stats.phases
    );
}

/// Plan the generation of `residency`'s volume ([`VolumeResidency::planned`])
/// on its first sync in the 3D view, and say what it will show: of what the
/// driver says is free now, with the 2D textures still there, and beside
/// them where that keeps the volume the detail it would have in their place
/// ([`plan_with_2d`]). A volume that fits beside them leaves them, so the 2D
/// view comes back at once, with nothing to upload.
///
/// Where the VRAM limit would reduce it beside them and their room buys it
/// detail, they are given back first ([`give_back_image`]), and the driver
/// asked again: what is about to be replaced is given back before the
/// driver is asked, and freed by then, so it counts it free, as the ledger
/// does (a small frame wgpu carved out of memory it held already would
/// otherwise count twice). So the generation's first plan, the one every
/// build of it is built to, is made in their place, and no build is asked
/// for at a size the next plan replaces. The 2D view then sizes the
/// textures and uploads the frame again when it comes back.
///
/// Where the GPU refused the last generation's volume beside the 2D textures
/// ([`VolumeResidency::give_back_2d`]), they are given back before the
/// driver is asked, and the volume planned in their place. Where the RAM it
/// is built in reduces it, what the 2D view holds on this side goes first
/// (the buffers this thread decodes into, the read-ahead's, the window's
/// work, and the planes the plane cache kept: [`make_room_in_ram`]), and it
/// is planned again of what is free then; the textures, and the frame in
/// them, stay.
///
/// The driver is asked once a generation, and once more where the 2D
/// textures are given back for it; it can cost a system call or two, and on
/// wgpu a wait on the GPU.
fn plan_volume_generation<R: VolumeRenderer>(
    renderer: &mut R,
    loaded: &mut Document,
    residency: &mut Residency,
    share: roi::VramShare,
    view: &VolumeSettings,
    inputs: &VolumeInputs,
    notices: &mut Notices,
) -> Planned {
    let caps = renderer.volume_caps();
    let cap = residency.volume.budget_cap;
    if std::mem::take(&mut residency.volume.give_back_2d)
        && renderer.gpu_ledger().used(Class::Frame2d) > 0
    {
        give_back_image(renderer, loaded, residency);
    }
    ask_the_driver(renderer, share);
    let mut planned = plan_with_2d(loaded, caps, renderer.gpu_ledger(), cap, view, inputs);
    let mut room_made = false;
    if planned.reduction.cause == ReductionCause::HostMemory {
        make_room_in_ram(loaded, residency);
        room_made = true;
        planned = plan_with_2d(loaded, caps, renderer.gpu_ledger(), cap, view, inputs);
    }
    if wants_2d_room(renderer.gpu_ledger(), &planned) {
        give_back_image(renderer, loaded, residency);
        ask_the_driver(renderer, share);
        planned = plan_with_2d(loaded, caps, renderer.gpu_ledger(), cap, view, inputs);
        // In the textures' place, it is the RAM that limits it now.
        if planned.reduction.cause == ReductionCause::HostMemory && !room_made {
            make_room_in_ram(loaded, residency);
            planned = plan_with_2d(loaded, caps, renderer.gpu_ledger(), cap, view, inputs);
        }
    }
    log::debug!(
        "3D volume ceiling {} bytes, {:?} voxels; GPU memory {}",
        planned.budget,
        planned.reduction.dims,
        renderer.gpu_ledger().report()
    );
    notices.volume_planned(planned.reduction);
    *residency.volume.planned.insert(planned)
}

/// Note what the driver says is free now in `renderer`'s GPU memory ledger,
/// and hold it to the VRAM limit `share` of what that makes
/// ([`set_gpu_total`]).
fn ask_the_driver<R: ImageRenderer>(renderer: &R, share: roi::VramShare) {
    let ledger = renderer.gpu_ledger();
    ledger.observe_driver(renderer.gpu_headroom());
    set_gpu_total(ledger, share);
}

/// What a volume generation of `loaded` is built to on a renderer with
/// `caps`, whose GPU memory `ledger` holds the 2D textures it holds: beside
/// them ([`GpuLedger::grantable`]), unless the VRAM limit reduces it there
/// ([`ReductionCause::Budget`]) and it keeps more voxels in their place
/// ([`volume_grant`]), which [`Planned::beside_2d`] then says, as none.
/// Neither a volume that fits beside them nor one reduced for another
/// reason (the RAM it is built in, the cap an upload that ran out of memory
/// left, the screen, the texture limit) is any larger without them: they
/// stay, and the 2D view comes back at once.
///
/// Planned in their place, the volume takes them as the 2D view's textures
/// take the volume's in the 2D view ([`image_grant`]): what both views
/// share is held to the limit with either.
fn plan_with_2d(
    loaded: &Document,
    caps: VolumeCaps,
    ledger: &GpuLedger,
    cap: Option<usize>,
    view: &VolumeSettings,
    inputs: &VolumeInputs,
) -> Planned {
    let frame = ledger.used(Class::Frame2d);
    let beside = Planned {
        beside_2d: frame,
        ..plan_generation(loaded, caps, beside_grant(ledger), cap, view, inputs)
    };
    if frame == 0 || beside.reduction.cause != ReductionCause::Budget {
        return beside;
    }
    let in_place = plan_generation(loaded, caps, volume_grant(ledger), cap, view, inputs);
    if in_place.reduction.dims == beside.reduction.dims {
        return beside;
    }
    log::debug!(
        "3D volume of {:?} voxels in the place of the 2D textures ({frame} bytes), {:?} beside \
         them",
        in_place.reduction.dims,
        beside.reduction.dims
    );
    in_place
}

/// What a volume may take of `ledger` beside the 2D textures it holds, under
/// the VRAM limit whose total it is held to ([`set_gpu_total`]): what is
/// free, and what the volume textures hold, which a new volume takes the
/// place of ([`GpuLedger::grantable`]).
fn beside_grant(ledger: &GpuLedger) -> usize {
    usize::try_from(ledger.grantable(Class::Volume)).unwrap_or(usize::MAX)
}

/// Whether the 2D textures `ledger` holds are more than the volume `planned`
/// is known to keep its detail beside ([`Planned::beside_2d`]). For a plan
/// just made ([`plan_with_2d`]), whether it was made in their place: they
/// are given back ([`give_back_image`]). For one made before, whether they
/// are to be looked at again ([`settle_2d_textures`]): it was planned in
/// their place, or with none held, or they have grown since (the window of
/// a frame past the texture limit, cut larger in the 2D view).
fn wants_2d_room(ledger: &GpuLedger, planned: &Planned) -> bool {
    ledger.used(Class::Frame2d) > planned.beside_2d
}

/// In the 3D view, keep the 2D textures where the volume planned
/// ([`VolumeResidency::planned`]) keeps its detail beside them, and give them
/// back where it would not ([`costs_detail`]). Looked at only where they
/// hold more than it is known to keep its detail beside ([`wants_2d_room`]):
/// kept, that figure is raised to what they hold, so the next entry to the
/// 3D view with them as they are looks at nothing. The volume is not planned
/// again: what it would be beside them is worked out of the ledger, of what
/// the driver said last, so nothing is asked of the driver, nor waited on.
///
/// So a volume planned with no 2D textures held (the document opened in the
/// 3D view, a layout changed in it, the textures given back for an upload
/// the GPU refused) keeps those the 2D view makes later wherever it fits
/// beside them, and the way between the views stays instant. Returns
/// whether they were given back.
fn settle_2d_textures<R: VolumeRenderer>(
    renderer: &mut R,
    loaded: &mut Document,
    residency: &mut Residency,
    view: &VolumeSettings,
    inputs: &VolumeInputs,
) -> bool {
    let Some(planned) = residency.volume.planned else {
        return false;
    };
    let ledger = renderer.gpu_ledger();
    if !wants_2d_room(ledger, &planned) {
        return false;
    }
    let caps = renderer.volume_caps();
    let cap = residency.volume.budget_cap;
    if costs_detail(loaded, caps, ledger, cap, view, inputs, &planned) {
        give_back_image(renderer, loaded, residency);
        return true;
    }
    let frame = ledger.used(Class::Frame2d);
    if let Some(planned) = residency.volume.planned.as_mut() {
        planned.beside_2d = frame;
    }
    false
}

/// Whether the 2D textures `ledger` holds cost the volume `planned` detail:
/// beside them ([`beside_grant`]) the VRAM limit would leave a volume of
/// `loaded` fewer voxels than it was planned with. Not where something else
/// would (the RAM it is built in, the `cap` an upload that ran out of
/// memory left): they would be given back for nothing.
fn costs_detail(
    loaded: &Document,
    caps: VolumeCaps,
    ledger: &GpuLedger,
    cap: Option<usize>,
    view: &VolumeSettings,
    inputs: &VolumeInputs,
    planned: &Planned,
) -> bool {
    let voxels = |(w, h, d): (u32, u32, u32)| u64::from(w) * u64::from(h) * u64::from(d);
    let beside = plan_generation(loaded, caps, beside_grant(ledger), cap, view, inputs).reduction;
    beside.cause == ReductionCause::Budget && voxels(beside.dims) < voxels(planned.reduction.dims)
}

/// Give the 2D textures back ([`ImageRenderer::release_image`]), and with
/// them what was kept to fill them: the record of the frame and the window
/// they held, so the 2D view sizes them and uploads the frame again when it
/// comes back, and the work under way for them, with the buffers this
/// thread decodes into ([`InlineDecode`](crate::residency::InlineDecode))
/// and the read-ahead's. Those are dropped, not given to the plane cache:
/// the volume they are given back for is built in RAM too.
fn give_back_image<R: ImageRenderer>(
    renderer: &mut R,
    loaded: &mut Document,
    residency: &mut Residency,
) {
    renderer.release_image();
    residency.roi = None;
    residency.frame = None;
    discard_image_work(loaded, residency, false);
}

/// What a volume generation of `loaded` is built to on a renderer with
/// `caps`: the budget ([`volume_budget`]) of `vram`, what the GPU memory
/// ledger grants a volume under the VRAM limit ([`plan_with_2d`]), and the
/// reductions of its full volumes and of their previews that fit it
/// together ([`plan_levels`]). A reduction the budget forced says which of
/// its limits did ([`budget_cause`]). Planned beside no 2D textures.
fn plan_generation(
    loaded: &Document,
    caps: VolumeCaps,
    vram: usize,
    cap: Option<usize>,
    view: &VolumeSettings,
    inputs: &VolumeInputs,
) -> Planned {
    let ram = ram_for_volume(loaded);
    let budget = volume_budget(vram, ram, cap);
    let (mut reduction, preview) = plan_levels(loaded, caps, budget, view, inputs);
    if reduction.cause == ReductionCause::Budget {
        reduction.cause = budget_cause(vram, ram, cap);
    }
    Planned {
        budget,
        reduction,
        preview,
        beside_2d: 0,
    }
}

/// The RAM a volume of `loaded` can be built in: what is free
/// ([`available_ram`]), and what the volumes kept ([`crate::volumecache`])
/// hold, which the system does not count but a volume can have. Those of a
/// generation left are on their way out, and those of the generation
/// planned again are of the size it builds.
fn ram_for_volume(loaded: &Document) -> Option<u64> {
    let kept = loaded.services.volumes.held_bytes();
    available_ram().map(|free| free.saturating_add(kept))
}

/// The RAM free to build a volume in: what the system says
/// ([`crate::available_memory`]), and the volumes being freed on threads of
/// their own, which it does not count yet ([`crate::volume::letting_go`]),
/// those of a generation just left among them. In this module's tests, what
/// the test on this thread says, where it says.
fn available_ram() -> Option<u64> {
    #[cfg(test)]
    if let Some(ram) = tests::RAM.with(std::cell::Cell::get) {
        return ram;
    }
    let freeing = crate::volume::letting_go();
    crate::available_memory().map(|free| free.saturating_add(freeing))
}

/// Which of [`volume_budget`]'s limits a volume over it was reduced to fit,
/// the tightest one: the cap left by an upload that ran out of GPU memory,
/// the RAM the volume is built in, or `vram`, what the VRAM limit leaves it
/// of the GPU ([`volume_grant`]).
fn budget_cause(vram: usize, ram: Option<u64>, cap: Option<usize>) -> ReductionCause {
    let ram = crate::volume::ram_limit(ram);
    match cap {
        Some(cap) if cap < vram.min(ram) => ReductionCause::OutOfMemory,
        _ if ram < vram => ReductionCause::HostMemory,
        _ => ReductionCause::Budget,
    }
}

/// Whether `budget` holds the smallest volume of `loaded`'s channels there
/// is, as a renderer with `caps` stores them ([`crate::volume::fits_a_voxel`]).
fn fits_a_voxel(loaded: &Document, caps: VolumeCaps, budget: usize) -> bool {
    let channels = loaded.display.channel_count().min(MAX_CHANNELS);
    crate::volume::fits_a_voxel(budget, channels, volume_format(loaded, caps))
}

/// `vram`, what the VRAM limit leaves a volume of the GPU
/// ([`volume_grant`]), limited by host staging space and any smaller retry
/// after an allocation failure. Never round a low limit up.
fn volume_budget(vram: usize, ram: Option<u64>, cap: Option<usize>) -> usize {
    vram.min(crate::volume::ram_limit(ram))
        .min(cap.unwrap_or(usize::MAX))
}

/// Hold `ledger`, the renderer's GPU memory ledger, to the VRAM limit
/// `share` of what the driver last said this process could have of the
/// GPU's memory ([`GpuLedger::capacity`]): the limit is the ledger's total.
/// Each view's textures are sized to it less what else is leased (the LUTs,
/// a reduced render, anything else on the device): the 2D view's in the
/// place of the volume ([`image_grant`]), and a volume beside the 2D
/// textures, or in their place where the limit would reduce it beside them
/// ([`plan_with_2d`]). So what both views share is held to it with either,
/// and the volume with the 2D textures the 3D view keeps, but a volume kept
/// for the way back to the 3D view and the 2D textures beside it may hold
/// up to about twice it together, where the GPU does not refuse the
/// textures beside it ([`size_image`]). Where the driver cannot say (in a
/// browser, on Metal, on most GL drivers), of [`DEFAULT_VOLUME_BUDGET`] at
/// the default limit, as much less at a lower one.
///
/// [`DEFAULT_VOLUME_BUDGET`]: crate::volume::DEFAULT_VOLUME_BUDGET
pub(crate) fn set_gpu_total(ledger: &GpuLedger, share: roi::VramShare) {
    let total = share.budget(ledger.capacity(), crate::volume::DEFAULT_VOLUME_BUDGET);
    ledger.set_total(total as u64);
}

/// What the 2D view's textures may take of `ledger` under the VRAM limit
/// `share`, whose total it is held to ([`set_gpu_total`]): what is free, and
/// what the 2D textures and the volume hold, which the textures made next
/// take the place of. At a new layout the 2D textures there were given back
/// before the driver was asked; at a change of the limit they are made
/// again at another size. The volume is not drawn while the 2D view is; it
/// is kept, for a way back to the 3D view, and given back with the layout it
/// was built for, or where the GPU refuses the textures beside it
/// ([`size_image`]). Where the driver cannot say how much memory there is,
/// no more than [`DEFAULT_IMAGE_BUDGET`](roi::DEFAULT_IMAGE_BUDGET) at the
/// default limit.
fn image_grant(ledger: &GpuLedger, share: roi::VramShare) -> usize {
    let grant = ledger.grantable_in_place_of(Class::Frame2d, Class::Volume);
    let grant = usize::try_from(grant).unwrap_or(usize::MAX);
    match ledger.capacity() {
        Some(_) => grant,
        None => grant.min(share.image_budget(None)),
    }
}

/// What a volume may take of `ledger` under the VRAM limit whose total it is
/// held to ([`set_gpu_total`]) in the place of the 2D textures: what is
/// free, and what the volume textures and the 2D textures hold, which a new
/// volume takes the place of. Planned so, the 2D textures are given back in
/// the 3D view, and before the driver is asked for the plan
/// ([`plan_volume_generation`]); the volume textures, those of one written
/// beside the volume drawn included, are made again or refilled. With no
/// 2D textures held, what a volume may take beside them too
/// ([`plan_with_2d`]).
fn volume_grant(ledger: &GpuLedger) -> usize {
    let grant = ledger.grantable_in_place_of(Class::Volume, Class::Frame2d);
    usize::try_from(grant).unwrap_or(usize::MAX)
}

/// Start uploading `volume`, the build `key` asked for, `max_bytes` of it
/// this sync. Never while another is under way: [`sync_volume`] lands no
/// build until the one being handed over is all up. See
/// [`continue_upload`] for the rest, and what it returns.
///
/// A volume of another size than the complete one up — the full volume
/// after its preview, or a timepoint's preview after the full volume of
/// another — goes into new textures, a share a sync. The one up is drawn
/// meanwhile ([`Meanwhile::Previous`]) when the two fit together in the
/// generation's budget, the VRAM limit's ([`Planned::budget`]), so the view
/// never goes blank between them. Planned to it, they do
/// ([`plan_levels`]), unless the limit was lowered under the volume up.
/// When they do not, a preview up is given back first, and the loading
/// state shown until the full volume is up. A full volume up is not given
/// back for a preview: the preview goes, and with it this generation's
/// previews, each timepoint's the same size, and the full volume asked for
/// next refills the textures there in one call.
fn upload_volume<R: VolumeRenderer>(
    renderer: &mut R,
    volume: std::sync::Arc<scivis_render::pack::PackedVolume>,
    key: BuildKey,
    res: &mut VolumeResidency,
    notices: &mut Notices,
    max_bytes: u64,
) -> bool {
    debug_assert!(res.uploading.is_none(), "one upload at a time");
    let resized = res.uploaded_generation == Some(res.generation)
        && res.uploaded_dims != Some(volume.layout.dims);
    let held = resized
        && res.planned.is_some_and(|planned| {
            let both = res
                .uploaded_bytes
                .saturating_add(volume.layout.total_bytes());
            both <= planned.budget
        });
    if resized && !held {
        if key.2 == Level::Preview && res.built_frame.is_some() && !res.preview_up {
            log::debug!(
                "no room for a 3D preview beside the volume drawn; the full volume follows"
            );
            no_preview(res);
            let_go(volume);
            return false;
        }
        renderer.release_volume();
        res.uploaded_generation = None;
        res.uploaded_dims = None;
        res.built_frame = None;
        res.preview_up = false;
    }
    res.uploading = Some(crate::residency::Uploading { volume, key, held });
    continue_upload(renderer, res, notices, max_bytes)
}

/// Hand the renderer the next `max_bytes` or so of the volume being
/// uploaded ([`VolumeResidency::uploading`]): all of it, when it refills the
/// textures there. Returns whether there is more of it to hand over.
///
/// Once it is all up it is built, and drawn. When the GPU ran out of memory,
/// it is rebuilt at no more than half the size that failed (and that is
/// said), unless that is below the smallest budget there is. Built, unless
/// the upload started that smaller rebuild, a new generation: an upload that
/// failed another way, or for want of the smallest budget, is marked built
/// all the same, so it is not retried every frame; what was said of it
/// stands.
fn continue_upload<R: VolumeRenderer>(
    renderer: &mut R,
    res: &mut VolumeResidency,
    notices: &mut Notices,
    max_bytes: u64,
) -> bool {
    let Some(mut up) = res.uploading.take() else {
        return false;
    };
    let layout = &up.volume.layout;
    let (generation, time, level) = up.key;
    let meanwhile = if up.held {
        Meanwhile::Previous
    } else {
        Meanwhile::Nothing
    };
    let shown = match renderer.upload_packed_volume_sliced(&up.volume, max_bytes, meanwhile) {
        Ok(UploadProgress::More) => {
            res.uploading = Some(up);
            return true;
        }
        Ok(UploadProgress::Done) => {
            res.uploaded_generation = Some(res.generation);
            res.uploaded_dims = Some(layout.dims);
            res.uploaded_bytes = layout.total_bytes();
            notices.volume_uploaded();
            // A note that this volume is subsampled, said when it was planned,
            // may since have given way to one that another timepoint could not
            // be built, which the upload just cleared: said again.
            if let Some(planned) = res.planned {
                notices.volume_planned(planned.reduction);
            }
            true
        }
        Err(scivis_render::VolumeUploadError::OutOfMemory(_)) if up.held => {
            // No room beside the volume drawn meanwhile, which went with it:
            // handed over again, alone, from the next sync.
            retry_alone(res, &up);
            up.held = false;
            res.uploading = Some(up);
            return true;
        }
        Err(e @ scivis_render::VolumeUploadError::OutOfMemory(_)) if level == Level::Preview => {
            no_room_for_preview(res, &e);
            false
        }
        Err(e) if level == Level::Preview => {
            log::warn!("3D preview not shown: {e}");
            no_preview(res);
            false
        }
        Err(e @ scivis_render::VolumeUploadError::OutOfMemory(_)) => {
            let beside_2d = renderer.gpu_ledger().used(Class::Frame2d) > 0;
            out_of_memory(res, notices, &e, layout.total_bytes(), beside_2d);
            true
        }
        Err(e) => {
            notices.set(Notice::Volume(VolumeNote::Failed(e.to_string())));
            true
        }
    };
    if shown && res.generation == generation {
        res.built_frame = Some(time);
        res.preview_up = level == Level::Preview;
    }
    let_go(up.volume);
    false
}

/// Let go of the volumes given up while they were being handed over
/// ([`VolumeResidency::given_up`]), the renderer having let go of its part
/// of them by now.
fn let_go_given_up(res: &mut VolumeResidency) {
    for volume in res.given_up.drain(..) {
        let_go(volume);
    }
}

/// A volume of `bytes` did not fit in GPU memory: rebuild it at no more than
/// half that, and say so, unless that is below the smallest budget there is.
///
/// Half of what failed, not half the budget: a volume smaller than its budget
/// (the stack is that small) or than the ceiling would otherwise come back
/// the same size and fail the same way.
///
/// Not halved where it was refused `beside_2d`, the 2D textures the 3D view
/// keeps for the way back to the 2D view held, which it does not draw: they
/// go first, and the volume is planned again in their place, the driver
/// asked once they are given back, with no cap set
/// ([`VolumeResidency::give_back_2d`]). What crowded it out may have been
/// them, and a cap would stay for the rest of the document. Halved only
/// where that is refused too.
fn out_of_memory(
    res: &mut VolumeResidency,
    notices: &mut Notices,
    why: &scivis_render::VolumeUploadError,
    bytes: usize,
    beside_2d: bool,
) {
    if beside_2d {
        log::warn!(
            "3D volume upload ran out of GPU memory ({why}) beside the 2D textures; giving them \
             back and planning it in their place"
        );
        res.rebuild();
        res.give_back_2d = true;
        return;
    }
    let cap = bytes / 2;
    if cap < crate::volume::MIN_VOLUME_BUDGET {
        notices.set(Notice::Volume(VolumeNote::NoRoom(why.to_string())));
        return;
    }
    log::warn!("3D volume upload ran out of GPU memory ({why}); rebuilding smaller");
    notices.set(Notice::Volume(VolumeNote::Reduced));
    res.budget_cap = Some(cap);
    res.rebuild();
}

/// Whether a prefetched result still matches the wanted jobs (same channels, in
/// order, with matching kind + dimensions). The revision/frame check happens
/// first; this guards against any residual layout mismatch before upload.
pub(crate) fn prefetch_matches(result: &PrefetchResult, jobs: &[ChannelJob]) -> bool {
    result.channels.len() == jobs.len()
        && result.channels.iter().zip(jobs).all(|(ch, job)| {
            ch.channel == job.channel
                && ch.kind == job.kind
                && ch.width == job.width
                && ch.height == job.height
        })
}

#[cfg(test)]
#[path = "sync_tests.rs"]
mod tests;
