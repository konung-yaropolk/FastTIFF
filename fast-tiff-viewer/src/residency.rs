//! [`Residency`]: what one renderer holds of the document it shows.
//!
//! The document, a [`Document`](crate::Document), is what is shown: the file, the
//! display model, the frame on screen, and the services every view of it
//! shares — the background workers and the caches that hold for any view. This
//! is one view's side of it: which frame its textures hold, the window of the
//! frame they are cut to, the LUTs it has uploaded, the overview it kept for
//! zooming out, the window it is waiting for, and the 3D volume.
//!
//! Kept apart from the document for two reasons. A second view of the same
//! document holds a residency of its own, rather than both fighting over one
//! record of what is on "the" GPU. And a new document starts from a fresh one:
//! the [`Viewer`](crate::Viewer) replaces its residency whenever its document
//! changes, so nothing one file left behind can be taken for another's.
//!
//! # Reconciled, not invalidated
//!
//! Nothing that changes the display model touches this. A channel toggle, a
//! dimension override, an RGB or CMYK setup, a LUT pick: each only edits the
//! [`Display`], which moves a counter as it does (see [`crate::display`]).
//! Once per sync, before anything is read or uploaded, [`Residency::reconcile`]
//! compares what was recorded here against what the display now publishes and
//! the frame on screen, and drops whatever no longer matches:
//!
//! | What moved | What goes |
//! |---|---|
//! | the frame | the frame's pixels, the overview and the window asked for (each of one frame) |
//! | which channels are on ([`Revision::enabled`]) | the same three: each is made of the channels that were on |
//! | the channel layout ([`Revision::layout`]) | everything: the pixels and the window they were cut to, the LUTs, the overview, the window asked for, and the volume, whose GPU memory goes back, with the build of it under way on this thread, the upload of it under way, the record of a build that failed, and, with the generation it moves, the volumes the document kept of the layout before ([`crate::volumecache`]) |
//! | the LUTs | the LUTs |
//!
//! A contrast window moves nothing: it goes to the shader with every frame.
//! A 4D timepoint is not here either: the previous one's volume stays on
//! screen until the next lands, so it is replaced rather than dropped. A
//! build of another timepoint under way on this thread is the sync's to
//! settle: replaced by the build of the timepoint on show, or finished first
//! while the movie plays, and let go of once the timepoint on show is up.
//! Nor are the full volumes the document keeps a timepoint each: they are
//! of the volume's generation, and stay while it does.
//!
//! What this replaced was a flag at every site that could change the model,
//! each resetting its own subset; a site that forgot showed a stale texture
//! with nothing to say so. Something added later records the key it was made
//! under and gets a rule here instead.
//!
//! The sync reaches the reconcile only through [`Residency::begin_sync`],
//! whose [`Pending`] says what is to be sent to the renderer before anything
//! else, and asks [`Residency::needs_upload`] whether the frame's textures are
//! to be filled again; it acts on nothing it reads here by itself. So what a
//! change asks of the renderer is answered without one, and tested so.

use crate::display::{Display, Revision};
use crate::planecache::{PlaneCache, PlaneKey};
use crate::prefetch::{decode_having, ChannelBufs, ChannelJob, Have, Planes};
use crate::roi::{Roi, VramShare};
use crate::volume::{BuildKey, VolumeBuild, VolumeReduction};
use crate::window::Overview;
use fast_tiff_lib::TiffStack;
use scivis_render::pack::PackedVolume;
use scivis_render::MAX_CHANNELS;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// What one renderer holds of the document on show, and what it is waiting
/// for. See the [module docs](self).
pub(crate) struct Residency {
    /// The channel layout ([`Revision::layout`]) everything below was made
    /// under. `None` until the first reconcile; a different one drops it all.
    layout: Option<u64>,
    /// Subsampling applied on the way to the GPU: `1` when what is on screen
    /// is the file's own resolution, higher when the view had to be coarsened
    /// to fit a texture. Worked out on every sync.
    pub(crate) gpu_stride: u32,
    /// Whether the full frame exceeds the device's per-axis limit or the
    /// texture memory budget across all channels. Worked out on every sync.
    pub(crate) over_texture_limit: bool,
    /// The VRAM limit [`image_budget`](Self::image_budget) was worked out
    /// under: a change of it works it out again, of what the driver said
    /// last, which the renderer's GPU memory ledger keeps.
    pub(crate) vram_share: VramShare,
    /// Effective ceiling after any allocation failures. Zero means even
    /// a 1x1 texture failed. None asks the driver afresh on the next sync:
    /// the ledger adds what the renderer holds to what it says is free, so
    /// the image on show does not count against its own budget.
    pub(crate) image_budget: Option<usize>,
    /// The window of the frame the 2D textures are cut to. `None` until a
    /// frame has been uploaded under this layout.
    ///
    /// Kept across a frame change or a channel toggle, unlike the pixels: the
    /// textures are still that shape, and what the view should show next is
    /// planned from what they cover.
    pub(crate) roi: Option<Roi>,
    /// The frame whose pixels the textures hold, and the display revision they
    /// were decoded under. A disabled channel is skipped during upload (the
    /// shader multiplies it out anyway), so a channel switched on has nothing
    /// in its texture yet: its `enabled` moving is what forces a re-upload of
    /// the frame on screen, as the frame moving is for any other.
    pub(crate) frame: Option<(usize, Revision)>,
    /// The LUT revision ([`Display::lut_revision`]) whose LUTs the renderer
    /// holds.
    pub(crate) luts: Option<u64>,
    /// The whole frame at a coarse sampling, decoded and held in RAM — what a
    /// view leaving the resident window falls back to, so it can show correct
    /// pixels at once instead of stopping while a new window is cut. See
    /// [`Overview`].
    ///
    /// `None` until a frame-spanning window has been built, which the opening
    /// fit-to-window view of a frame past the texture limit does anyway.
    pub(crate) overview: Option<Overview>,
    /// The window the background worker is currently building, if any, with
    /// the frame and the display [`Revision`] it was asked for under.
    ///
    /// Only so the same window is not asked for again on the next frame. A
    /// pan or zoom re-plans every frame, so the rectangle wanted drifts
    /// continuously even while the worker is part-way through one that would
    /// serve every one of those frames.
    pub(crate) pending_window: Option<(usize, Roi, Revision)>,
    /// The 3D volume.
    pub(crate) volume: VolumeResidency,
    /// What this view's frames are decoded into on the interface thread.
    pub(crate) decode: InlineDecode,
    /// How long the last frame decoded for this view took to decode, on
    /// this thread or by the read-ahead: what says whether a movie's decode
    /// has the time to spare for a fresh buffer, as a plane kept leaves it
    /// ([`Pace::keeping`](crate::planecache::Pace::keeping)). `None` before
    /// one was timed, and always where there is no clock.
    pub(crate) decode_took: Option<std::time::Duration>,
    /// The planes of the frame after the one on screen, as the read-ahead
    /// last asked for them, and whether they were all decoded already then
    /// (in the plane cache or these buffers), so not read ahead: worked out
    /// when the frame, or the channels read, move, and not at every sync
    /// while a movie plays.
    pub(crate) next_held: Option<(Vec<PlaneKey>, bool)>,
}

/// What the interface thread decodes the frame on screen into, kept from one
/// frame to the next: a buffer per display channel, and the scratch a decode
/// needs between the file and them.
///
/// Kept, not made per frame, because a compressed 2048 x 2048 16-bit channel
/// is an 8 MiB buffer: allocated and zero-filled for every frame shown, it was
/// thousands of fresh pages to fault in on Windows, every frame, per channel.
/// Warm, a frame decodes straight into last frame's buffers. A channel the
/// file already holds as its texture wants it is borrowed from the file and
/// leaves its buffer as it is, so an uncompressed plane already in the
/// texture's form (in the host's byte order, in one run) holds nothing here;
/// a big-endian, 32-bit or interleaved one is decoded into it like any other.
///
/// The sync's decode and the histograms' decode of the channels switched off
/// ([`histogram::complete`](crate::histogram::complete)) use all of it,
/// through [`read`](Self::read); a window built on this thread, when there
/// is no window worker, uses the scratch, and gives it back afterwards, since
/// a band's worth is not worth keeping for a frame nobody plays. One view's,
/// like everything here, and gone with the residency when the document
/// changes.
///
/// A plane decoded here stays in its buffer until the buffer is decoded into
/// again, which is when its frame has been left, and it is then kept by the
/// document's plane cache ([`crate::planecache`]) rather than overwritten:
/// the buffer is the cache's, and the decode goes into whatever the cache
/// gives back for it. While a movie's decode has no time to spare and the
/// cache is not full
/// ([`Keeping::InExchange`](crate::planecache::Keeping::InExchange)), it
/// gives the plane back, and the buffer is decoded into again as before.
#[derive(Default)]
pub(crate) struct InlineDecode {
    pub(crate) bufs: ChannelBufs,
    pub(crate) scratch: crate::prefetch::ReadScratch,
    /// The plane each channel's buffer holds, decoded here: `None` for a
    /// buffer that holds none, or one a decode that failed may have half
    /// written.
    held: [Option<PlaneKey>; MAX_CHANNELS],
    /// How many planes were decoded here: for the tests, which count what
    /// the plane cache saves.
    pub(crate) decoded: u64,
}

impl InlineDecode {
    /// Bytes its buffers hold, filled or not: what keeping them costs.
    pub(crate) fn held_bytes(&self) -> usize {
        self.bufs.held_bytes() + self.scratch.held_bytes()
    }

    /// Whether every one of `jobs`, whose planes `keys` names, is decoded in
    /// these buffers already.
    pub(crate) fn holds_all(&self, jobs: &[ChannelJob], keys: &[PlaneKey]) -> bool {
        jobs.iter()
            .zip(keys)
            .all(|(job, key)| self.held.get(job.channel) == Some(&Some(*key)))
    }

    /// The planes of `jobs` of `tiff`, whose keys `keys` gives in the same
    /// order: each from these buffers when one holds it already, from
    /// `cache` when it has it, and otherwise read: borrowed from the file
    /// where it holds the plane as it is, decoded into its channel's buffer
    /// where it does not. A buffer decoded into holds a plane of a frame
    /// left, which `cache` is given first.
    pub(crate) fn read<'a>(
        &mut self,
        tiff: &'a TiffStack,
        jobs: &[ChannelJob],
        keys: &[PlaneKey],
        cache: &PlaneCache,
    ) -> anyhow::Result<Planes<'a>> {
        let have: Vec<Have> = jobs
            .iter()
            .zip(keys)
            .map(|(job, key)| {
                if self.held.get(job.channel) == Some(&Some(*key)) {
                    return Have::Held;
                }
                cache.get(key).map_or(Have::Nothing, Have::Kept)
            })
            .collect();
        for (job, have) in jobs.iter().zip(&have) {
            if matches!(have, Have::Nothing) {
                self.leave(job.channel, cache);
            }
        }
        let planes = decode_having(tiff, jobs, have, &mut self.bufs, &mut self.scratch)?;
        for (i, (job, key)) in jobs.iter().zip(keys).enumerate() {
            if planes.decoded(i) {
                if let Some(held) = self.held.get_mut(job.channel) {
                    *held = Some(*key);
                }
                self.decoded += 1;
            }
        }
        Ok(planes)
    }

    /// The frame channel `channel`'s buffer holds a plane of has been left:
    /// give the plane to `cache`, and decode the next one into what it gives
    /// back. A buffer holding no plane is decoded into as it is.
    fn leave(&mut self, channel: usize, cache: &PlaneCache) {
        let Some(slot) = self.held.get_mut(channel) else {
            return;
        };
        if let Some(key) = slot.take() {
            let plane = self.bufs.take(channel);
            if let Some(back) = cache.keep(key, plane) {
                self.bufs.put(channel, back);
            }
        }
    }

    /// Let go of everything held: the buffers and scratch, for a view that
    /// has given back the textures they fill, or for a 3D volume that the
    /// RAM it is built in reduces. With `keep`, the planes decoded here go
    /// to that cache as they would when their frame is left; without, they
    /// are dropped with the buffers, and the RAM they held is free. The
    /// count of planes decoded is kept.
    pub(crate) fn give_up(&mut self, keep: Option<&PlaneCache>) {
        if let Some(cache) = keep {
            for (channel, slot) in self.held.iter_mut().enumerate() {
                if let Some(key) = slot.take() {
                    // What the cache gives back is not wanted: nothing is
                    // decoded here until the textures are back.
                    let _ = cache.keep(key, self.bufs.take(channel));
                }
            }
        }
        let decoded = self.decoded;
        *self = InlineDecode {
            decoded,
            ..Default::default()
        };
    }
}

impl Default for Residency {
    fn default() -> Self {
        Residency {
            layout: None,
            // Corrected on the first sync, once a renderer is on hand to say
            // what this device can hold.
            gpu_stride: 1,
            over_texture_limit: false,
            vram_share: VramShare::default(),
            image_budget: None,
            roi: None,
            frame: None,
            luts: None,
            overview: None,
            pending_window: None,
            volume: VolumeResidency::default(),
            decode: InlineDecode::default(),
            decode_took: None,
            next_held: None,
        }
    }
}

/// What the renderer is to be sent before anything else this sync, as the
/// reconcile at its top leaves the residency. See [`Residency::begin_sync`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pending {
    /// Give back the renderer's 3D volume: it is another document's, or of
    /// the axes before an override.
    pub(crate) release_volume: bool,
    /// Upload every channel's LUT, then record it with
    /// [`Residency::luts_uploaded`]: the renderer holds none of this channel
    /// layout, or holds them as they were before a pick.
    pub(crate) upload_luts: bool,
    /// The volume to show is another one — this document's first, or one of
    /// the axes after an override: whatever was said of the last one (see
    /// [`Notices::volume_replaced`](crate::notice::Notices::volume_replaced))
    /// no longer applies.
    pub(crate) new_volume: bool,
}

impl Residency {
    /// A sync's first step: [`reconcile`](Self::reconcile) with `display` and
    /// `frame` on screen, and say what that leaves the renderer to be sent
    /// first. A release asked for is taken by this call, so the sync gives the
    /// volume back on the strength of what it returns, once.
    ///
    /// The 2D frame is not in it: whether its textures are to be filled again
    /// also depends on the window the view is planned to, known only once the
    /// renderer has said what it can hold. That is
    /// [`needs_upload`](Self::needs_upload).
    pub(crate) fn begin_sync(&mut self, display: &Display, frame: usize) -> Pending {
        let new_volume = self.reconcile(display, frame);
        Pending {
            release_volume: self.volume.take_release(),
            upload_luts: self.luts.is_none(),
            new_volume,
        }
    }

    /// Whether the 2D textures are to be decoded into again to show `roi` of
    /// the frame on screen: the reconcile left no record of them holding it as
    /// the display now stands (another frame, a channel switched on, another
    /// layout), or they are cut to another window, which a view leaving a
    /// window smaller than the frame asks for.
    pub(crate) fn needs_upload(&self, roi: &Roi) -> bool {
        self.frame.is_none() || self.roi != Some(*roi)
    }

    /// Record that the renderer holds `display`'s LUTs, as of now.
    pub(crate) fn luts_uploaded(&mut self, display: &Display) {
        self.luts = Some(display.lut_revision());
    }

    /// Drop whatever no longer describes `display` with `frame` on screen; the
    /// rules are in the [module docs](self). Run once at the top of every sync,
    /// by [`begin_sync`](Self::begin_sync), before anything is read or
    /// uploaded, so nothing below it has to ask whether what it finds here is
    /// still current. Returns whether the volume is now another one.
    fn reconcile(&mut self, display: &Display, frame: usize) -> bool {
        let now = display.revision();
        if self.layout != Some(now.layout) {
            // Every display channel may now read another IFD, or have another
            // texture format: whatever was decoded or uploaded for the old
            // layout is the wrong planes, and the textures may be the wrong
            // shape. A new document arrives the same way, its revisions never
            // having been seen.
            self.layout = Some(now.layout);
            self.image_budget = None;
            self.roi = None;
            self.frame = None;
            self.luts = None;
            self.overview = None;
            self.pending_window = None;
        }
        // Of one frame, decoded for the channels that were on.
        if self.frame.is_some_and(|key| key != (frame, now)) {
            self.frame = None;
        }
        if self
            .overview
            .as_ref()
            .is_some_and(|o| !o.matches(frame, now))
        {
            // Dropped rather than kept for later: the revision only moves
            // forward, and a frame left is as likely never to come back as to
            // be scrubbed past again, so the memory is better returned.
            self.overview = None;
        }
        if self
            .pending_window
            .is_some_and(|(f, _, asked_under)| (f, asked_under) != (frame, now))
        {
            self.pending_window = None;
        }
        if self.luts.is_some_and(|l| l != display.lut_revision()) {
            self.luts = None;
        }
        self.volume.reconcile(now.layout)
    }

    /// Record an upload of `frame`'s pixels, decoded under `revision` and cut
    /// to `roi`. Every path that uploads a frame records it here, which is
    /// what keeps the window the shader is mapped through the one the
    /// textures actually hold.
    pub(crate) fn uploaded(&mut self, roi: Roi, frame: usize, revision: Revision) {
        self.roi = Some(roi);
        self.frame = Some((frame, revision));
    }
}

/// The next value in the sequence every volume generation is drawn from, so
/// a build asked for by one residency can never be taken as another's.
fn next_generation() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// What one renderer holds of the document's 3D volume, and what it has
/// asked the document's volume builder for.
#[derive(Debug)]
pub(crate) struct VolumeResidency {
    /// The channel layout ([`Revision::layout`]) the volume uploaded, and the
    /// one being built, are of. `None` until the first reconcile.
    layout: Option<u64>,
    /// Which build of the volume is wanted: moved whenever it has to be built
    /// again — another layout, or a smaller rebuild after the GPU ran out of
    /// memory — so an in-flight build for an older one is recognized as stale
    /// and ignored, and cancelled by the next request, which carries the new
    /// one. The document's kept volumes ([`crate::volumecache`]) are of one
    /// generation, and let go of when it moves.
    pub(crate) generation: u64,
    /// Which timepoint the uploaded volume holds (`Some(frame_index)` in the
    /// 4D case, else `Some(0)`); `None` means no volume is uploaded yet, so a
    /// frontend shows a loading state until the first build lands. A mismatch
    /// with the current timepoint queues a rebuild — this is what makes 4D
    /// playback advance the volume through time.
    pub(crate) built_frame: Option<usize>,
    /// Whether the volume of [`built_frame`](Self::built_frame) is a preview
    /// ([`Level::Preview`](crate::volume::Level)): drawn while the full
    /// volume of that timepoint is built, which is then wanted still.
    pub(crate) preview_up: bool,
    /// The [`generation`](Self::generation) of the volume last uploaded, to
    /// tell whether an error the renderer reports late is about the volume
    /// still wanted.
    pub(crate) uploaded_generation: Option<u64>,
    /// A volume built and being handed to the renderer a share a sync, as
    /// one that needs new textures is (see
    /// [`VolumeInputs::upload_bytes`](crate::VolumeInputs::upload_bytes)):
    /// kept until its last share is up, when it is recorded as built. The
    /// renderer holds part of it meanwhile, and draws none of it: it draws
    /// the volume up before, a preview, where the upload is
    /// [`held`](Uploading::held), and nothing otherwise. No other build
    /// lands, nor is another timepoint's asked for, until it is all up (see
    /// `sync::sync_volume`). Given up with the generation
    /// ([`given_up`](Self::given_up)): then the renderer's part goes back.
    pub(crate) uploading: Option<Uploading>,
    /// Volumes given up while they were being handed over
    /// ([`uploading`](Self::uploading)), held until the renderer has let go
    /// of its part of them, which the sync that gives it back does: the last
    /// to let go of a large one frees it, some tens of milliseconds of the
    /// thread that does (see [`let_go`](crate::volume::let_go)), so that is
    /// not the renderer's.
    pub(crate) given_up: Vec<Arc<PackedVolume>>,
    /// The `(generation, time, level)` being built, on the background
    /// builder or on this thread ([`inline`](Self::inline)), so a frontend
    /// can tell that a build is under way. `None` again once the timepoint on
    /// show is up, whatever was asked for before it came back on show.
    pub(crate) requested: Option<BuildKey>,
    /// The build being stepped on this thread, a share of it a sync, where
    /// there is no thread to build on (a browser): the volume half written,
    /// kept from one sync to the next. Dropped with the generation it is of,
    /// for the build of another timepoint come on show unless the movie is
    /// playing, and when the timepoint on show is up unless the movie is
    /// playing on to its own (see `sync::step_inline`), or when a volume
    /// kept lands in its place and it is not worth finishing (see
    /// `sync::kept_volume`).
    pub(crate) inline: Option<InlineBuild>,
    /// The timepoint whose build failed, said in a notice and not asked for
    /// again on every frame while it is on show; `None` until one does, once
    /// another timepoint is on show, and from the next generation.
    pub(crate) failed: Option<usize>,
    /// The `(generation, time)` last looked for among the document's kept
    /// volumes ([`crate::volumecache`]) and not found, so that it is not
    /// looked for again at every sync while its build is under way: one
    /// look a timepoint come on show. `None` again when a volume lands, so a
    /// timepoint whose volume is given back while it stays on show is looked
    /// for again, and at every sync that wants nothing built (the timepoint
    /// on show up, being handed over, or failed), so one left before its
    /// build landed, which the thread may finish and keep meanwhile, is
    /// looked for again when it is back.
    pub(crate) kept_missed: Option<(u64, usize)>,
    /// The budget and the reduction worked out for the current generation,
    /// before its first build was asked for: every timepoint of a 4D stack is
    /// built with these strides, so at the same size, and what the view will
    /// show is known before a build lands. `None` until the generation's
    /// first 3D sync. Worked out again when the VRAM limit changes.
    pub(crate) planned: Option<Planned>,
    /// Reuse an upload when changing the ceiling leaves its resolution intact.
    pub(crate) uploaded_dims: Option<(u32, u32, u32)>,
    /// What the volume last uploaded takes on the GPU, every level of every
    /// texture: what drawing it while the next is handed over beside it
    /// costs (see `sync::upload_volume`). A figure of the plan, not of the
    /// GPU memory ledger's books: it is held with the next volume's layout
    /// to [`Planned::budget`], which the plan fitted a volume and its
    /// preview to together by their layouts' bytes. The ledger's `Volume`
    /// class holds the occupancy textures besides, which the plan leaves
    /// out, and while a volume is handed over its textures too.
    pub(crate) uploaded_bytes: usize,
    /// The most bytes the volume may take after an upload ran out of GPU
    /// memory: half the volume that failed, so the next one is smaller
    /// whatever limited the last one's size. Kept across a layout change —
    /// it is this renderer's memory that ran short — and gone with the
    /// residency when the document changes: what did not fit may have been
    /// the last document's problem.
    pub(crate) budget_cap: Option<usize>,
    /// Whether an upload of this volume ran out of GPU memory beside the 2D
    /// textures the 3D view kept: the next plan gives them back first, and
    /// is made in their place, with no [cap](Self::budget_cap) set for it
    /// (see `sync::out_of_memory`). The volume is halved only when it is
    /// refused with none held. Cleared with the generation it is for
    /// ([`rebuild`](Self::rebuild)).
    pub(crate) give_back_2d: bool,
    /// The renderer may hold a volume nothing here describes, whose memory
    /// should go back on the next sync, the first call that has the renderer.
    ///
    /// Set from the start: a fresh residency knows of nothing the renderer
    /// holds, and whatever volume is there is another document's. Without it
    /// the textures stayed resident until the next volume arrived, which for a
    /// session that never returned to 3D was never.
    release: bool,
}

/// A volume handed to the renderer a share a sync: see
/// [`VolumeResidency::uploading`].
pub(crate) struct Uploading {
    pub(crate) volume: Arc<PackedVolume>,
    /// The `(generation, time, level)` it is a build of.
    pub(crate) key: BuildKey,
    /// Whether the complete volume up before it is drawn while it is handed
    /// over, the two in GPU memory together (see `sync::upload_volume`).
    pub(crate) held: bool,
}

impl std::fmt::Debug for Uploading {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Uploading")
            .field("key", &self.key)
            .field("held", &self.held)
            .field("dims", &self.volume.layout.dims)
            .finish_non_exhaustive()
    }
}

/// A volume build stepped on the sync's own thread: see
/// [`VolumeResidency::inline`].
pub(crate) struct InlineBuild {
    /// The `(generation, time, level)` it is a build of.
    pub(crate) key: BuildKey,
    pub(crate) build: VolumeBuild,
    /// A volume of a timepoint after it, found among the document's kept
    /// volumes, was shown while it was under way: it is finished for the
    /// kept volumes, and shown only if its own timepoint is on show by
    /// then, never after the newer one (see `sync::kept_volume`).
    pub(crate) overtaken: bool,
}

impl std::fmt::Debug for InlineBuild {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InlineBuild")
            .field("key", &self.key)
            .field("stats", &self.build.stats())
            .finish_non_exhaustive()
    }
}

/// What a volume generation is built to, worked out once, at its first 3D
/// sync: see [`VolumeResidency::planned`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Planned {
    /// The bytes the generation's volumes may take on the GPU, every level
    /// of every texture: the VRAM limit's share of what the driver reported
    /// free, no more than the RAM there is to build them in, nor than the
    /// cap. The full volume and its preview, both there while the full one
    /// is handed over, take no more than this together (see
    /// `sync::plan_levels`).
    pub(crate) budget: usize,
    /// The strides that fit it, the volume they leave, and why it is smaller
    /// than the stack.
    pub(crate) reduction: VolumeReduction,
    /// The strides of the preview shown while each timepoint's full volume
    /// builds ([`crate::volume::preview_strides`]); `None` when the stack
    /// is read fast enough to go without one (see
    /// [`VolumeInputs::preview_from`](crate::VolumeInputs::preview_from)),
    /// a preview would be no smaller, or one could not be built or shown.
    pub(crate) preview: Option<(u32, u32, u32)>,
    /// The bytes of 2D textures the volume is known to keep its detail
    /// beside, which the 3D view keeps for an instant way back to the 2D
    /// view: what they held when it was planned beside them, or since found
    /// to leave it its detail. None where it was planned in their place,
    /// the VRAM limit reducing it beside them (see `sync::plan_with_2d`), or
    /// with none held. The 3D view looks again at 2D textures that hold more
    /// (see `sync::settle_2d_textures`): kept where the limit leaves the
    /// volume its detail beside them, and this raised to what they hold;
    /// given back where it does not.
    pub(crate) beside_2d: u64,
}

impl Default for VolumeResidency {
    fn default() -> Self {
        VolumeResidency {
            layout: None,
            generation: next_generation(),
            built_frame: None,
            preview_up: false,
            uploaded_generation: None,
            uploading: None,
            given_up: Vec::new(),
            requested: None,
            inline: None,
            failed: None,
            kept_missed: None,
            planned: None,
            uploaded_dims: None,
            uploaded_bytes: 0,
            budget_cap: None,
            give_back_2d: false,
            release: true,
        }
    }
}

impl VolumeResidency {
    /// Make this the residency of a volume of channel layout `layout`: when
    /// it was another one's, build again, and give back what was uploaded.
    /// Returns whether it was another one's.
    fn reconcile(&mut self, layout: u64) -> bool {
        if self.layout == Some(layout) {
            return false;
        }
        self.layout = Some(layout);
        // The old arrangement of the planes, or another document's: no use to
        // this one, and not drawn in the meantime (a frontend shows its
        // loading state until the new one lands). Part of one handed over
        // is the renderer's as much as all of one.
        self.release |= self.holds_volume();
        self.uploaded_generation = None;
        self.uploaded_dims = None;
        self.rebuild();
        true
    }

    /// Whether the renderer may hold some of a volume this residency
    /// described: one uploaded, or part of one being uploaded.
    pub(crate) fn holds_volume(&self) -> bool {
        self.uploaded_generation.is_some() || self.uploading.is_some()
    }

    /// Build the same volume again, from a fresh plan (a smaller budget, say),
    /// dropping any build in flight, the one on this thread included, and
    /// giving up any upload under way, and forgetting which failed. What the
    /// renderer holds of the upload is the caller's to give back, where the
    /// renderer has not dropped it already (it has, when it ran out of
    /// memory).
    pub(crate) fn rebuild(&mut self) {
        self.built_frame = None;
        self.preview_up = false;
        self.generation = next_generation();
        self.requested = None;
        self.inline = None;
        self.give_up_upload();
        self.failed = None;
        self.planned = None;
        self.give_back_2d = false;
    }

    /// The renderer has given the volume back, the one being handed over
    /// too, while the plan stands: the 2D view needed its memory (see
    /// `sync::size_image`). Nothing of it is up; the 3D view takes it from
    /// the document's kept volumes when it comes back, or, where it is not
    /// kept, builds it again, to the same plan.
    pub(crate) fn volume_given_back(&mut self) {
        self.give_up_upload();
        self.uploaded_generation = None;
        self.uploaded_dims = None;
        self.uploaded_bytes = 0;
        self.built_frame = None;
        self.preview_up = false;
    }

    /// Give up the upload under way, if one is: kept in
    /// [`given_up`](Self::given_up) until the renderer has let go of it.
    pub(crate) fn give_up_upload(&mut self) {
        if let Some(up) = self.uploading.take() {
            self.given_up.push(up.volume);
        }
    }

    /// Whether a volume of channel layout `layout` has been uploaded, of some
    /// timepoint, a preview or the full volume.
    pub(crate) fn built_for(&self, layout: u64) -> bool {
        self.layout == Some(layout) && self.built_frame.is_some()
    }

    /// Whether the volume up is a preview, of a volume of channel layout
    /// `layout`: drawn while its full volume builds, and in its place once
    /// that has failed to build ([`failed`](Self::failed)).
    pub(crate) fn preview_for(&self, layout: u64) -> bool {
        self.layout == Some(layout) && self.preview_up && self.built_frame.is_some()
    }

    /// Whether the volume up is a preview, of a volume of channel layout
    /// `layout`, whose full volume is still to come: not once that has
    /// failed to build, when the preview is all there will be.
    pub(crate) fn awaits_full_for(&self, layout: u64) -> bool {
        self.preview_for(layout) && self.failed != self.built_frame
    }

    /// Whether the build of timepoint `time` of a volume of channel layout
    /// `layout` failed.
    pub(crate) fn failed_for(&self, layout: u64, time: usize) -> bool {
        self.layout == Some(layout) && self.failed == Some(time)
    }

    /// The reduction planned for a volume of channel layout `layout`, if one
    /// has been.
    pub(crate) fn reduction_for(&self, layout: u64) -> Option<VolumeReduction> {
        self.planned
            .filter(|_| self.layout == Some(layout))
            .map(|p| p.reduction)
    }

    /// Whether the renderer's volume is to be given back now, clearing the
    /// request.
    fn take_release(&mut self) -> bool {
        std::mem::take(&mut self.release)
    }
}

#[cfg(test)]
#[path = "residency_tests.rs"]
mod tests;
