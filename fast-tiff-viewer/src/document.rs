//! The loaded document and its per-channel display settings — the model every
//! other core module operates on, and the thing a frontend binds its widgets to.
//!
//! This was the viewer app's private `LoadedStack`, then the core's `Stack`;
//! "document" is the plugin API's word for it too (a result opens as a
//! `StreamTarget::NewDocument` or a `StreamTarget::ReplaceDocument`). What a
//! renderer has uploaded of one is not here: the [`Viewer`](crate::Viewer)
//! keeps that beside it. Nothing in it was ever GUI-specific; it moved here
//! so a second frontend gets the c/z/t interpretation, contrast defaults, LUT
//! selection and read-ahead wiring for free instead of reimplementing them.

use crate::bandcache::{BandCache, IDLE_CACHE_BYTES};
use crate::channels::refresh_pseudocolor;
use crate::dimensions::apply_resolved_dimensions_reporting;
use crate::display::{ChannelLayout, Display, DisplayMut};
use crate::loader::LoadStage;
use crate::planecache::PlaneCache;
use crate::prefetch::Prefetcher;
pub use crate::units::{SampleUnits, Window};
use crate::volume::VolumeBuilder;
use crate::volumecache::VolumeCache;
use fast_tiff_lib::budget::MemoryBudget;
use fast_tiff_lib::TiffStack;
use scivis_render::ChannelKind;
use std::path::PathBuf;
use std::sync::Arc;

/// One display channel's contrast window and GPU upload format.
///
/// Every window here — [`window`](Self::window), [`bounds`](Self::bounds),
/// [`initial`](Self::initial) — is in the file's own sample units, what
/// a [`File`](fast_tiff_lib::units::File) read gives: `0..=255` for an
/// 8-bit channel, possibly negative for a signed one, the data's own values for
/// a float one. [`units`](Self::units) is the one place they are converted to
/// anything else; see [`SampleUnits`].
///
/// A plain value: the display hands these out by shared reference only
/// ([`Display::settings`]), and its setters
/// ([`set_enabled`](DisplayMut::set_enabled),
/// [`set_window`](DisplayMut::set_window)) are how a shown channel changes,
/// so a toggle is always recorded in the display's
/// [`Revision`](crate::Revision).
#[derive(Clone, Copy, Debug)]
pub struct ChannelSettings {
    /// The contrast window: `lo` shows black, `hi` full intensity.
    pub window: Window,
    /// Whether the channel is composited. A disabled channel is not decoded
    /// for the frame on screen.
    pub enabled: bool,
    /// The full slider track: an 8- or 16-bit integer channel's spans its
    /// sample type; a float channel's, of floats or of 32- or 64-bit
    /// integers, the opening scan's range of its data, widened by every plane
    /// and volume shown since ([`SampleUnits::track_grows`]). Every track
    /// holds the window, wherever it is set ([`DisplayMut::set_window`]).
    /// What the sliders span, and the histograms are binned over, with "Show
    /// active range only" off; with it on (the app's default), they span the
    /// union of the channels' [`active_bounds`](Self::active_bounds) instead
    /// ([`histogram::shared_track`](crate::histogram::shared_track)).
    pub bounds: Window,
    /// Sample range measured when the channel opened, independent of later edits.
    /// A channel whose track grows ([`SampleUnits::track_grows`]) adds every
    /// plane and volume shown since, as its track does; a window set past the
    /// data widens only the track. The union of the channels' is what the
    /// sliders span, and the histograms are binned over, with "Show active
    /// range only" on.
    pub active_bounds: Window,
    /// The window this channel started with — what the file asked for, or what
    /// was derived for it when no window was declared.
    ///
    /// Kept per channel rather than as a snapshot held elsewhere because every
    /// path that rebuilds the settings builds whole `ChannelSettings` values:
    /// opening a file, reinterpreting a mislabeled axis, switching an RGB or
    /// CMYK stack onto its component channels. A separate list would have to be
    /// re-seeded at each of those, and any one that was missed would leave a
    /// stale window paired with the wrong channel — or a list of the wrong
    /// length. As a field it cannot drift: whatever constructs a channel states
    /// where it began.
    pub initial: Window,
    /// How this channel's samples are written down in the file and in its GPU
    /// texture. It says which texture format the channel uploads to
    /// ([`kind`](Self::kind)): `Int8` (R8Uint, raw 8-bit — zero-copy), `Float`
    /// (R32F, the file's values as `f32` — floats of every depth and 32- and
    /// 64-bit integers — with window/level on the GPU), or `Int16` (R16Uint —
    /// the default, incl. RGB planes and any data the CPU widens or offsets
    /// onto the 16-bit scale). That drives both texture allocation and
    /// the decode path in `crate::sync`. And it holds the conversions the
    /// window goes through on its way to the shader, the 3D view and a saved
    /// file.
    pub units: SampleUnits,
}

impl ChannelSettings {
    /// A switched-on channel opening at `window`, with a slider track of just
    /// that window.
    pub fn new(window: Window, units: SampleUnits) -> Self {
        ChannelSettings {
            window,
            enabled: true,
            bounds: window,
            active_bounds: window,
            initial: window,
            units,
        }
    }

    /// Which GPU texture format this channel uploads to; see
    /// [`units`](Self::units).
    pub fn kind(&self) -> ChannelKind {
        self.units.kind()
    }
}

/// An open TIFF stack plus everything the viewer derives from it: the
/// document a view shows.
///
/// What is here holds for every view of it — the file, how it is shown, the
/// frame on screen, the overlay a save writes, and the document's services
/// (its background workers and the caches valid for any view). What one
/// renderer has uploaded of it is not: that is the viewer's own residency,
/// which is why a channel toggle or a dimension override only ever edits the
/// [`display`](Self::display).
pub struct Document {
    /// The file's bytes and frame index, shared rather than owned.
    ///
    /// `Arc` because a plugin, an export or a save runs on a worker thread and
    /// needs the same pixels the window is showing. Handing the worker a clone
    /// of this costs a refcount bump; the alternatives were re-opening the file
    /// (a second mmap and a second walk of the IFD chain) or copying the bytes,
    /// which on a multi-gigabyte stack is the whole file twice in RAM.
    ///
    /// Shared *immutably*, which is what makes it safe with no lock at all:
    /// nothing mutates a `TiffStack` after it is indexed. Everything the viewer
    /// does change — the frame index, the caches, the display model — lives in
    /// the fields below and stays with the window.
    pub(crate) tiff: Arc<TiffStack>,
    /// The file's path, or for a document loaded from bytes the name it was
    /// given; see [`path`](Self::path).
    pub(crate) path: PathBuf,
    /// The frame on screen, on the scrub/time axis; see [`frame`](Self::frame).
    /// Below [`frame_count`](Self::frame_count): [`set_frame`](Self::set_frame)
    /// clamps, and reinterpreting the axes puts it back to 0.
    frame_index: usize,
    slice_index: usize,
    /// How the viewer is *showing* this document: the c/z/t interpretation, the
    /// per-channel LUTs and contrast windows, and the layout facts derived at
    /// load. Everything mutable about the presentation lives here, so
    /// [`tiff`](Self::tiff)`.meta` stays exactly as the file was parsed — see
    /// [`crate::display`].
    pub(crate) display: Display,
    /// The ImageJ overlay a save writes into the TIFF. Opening a file fills it
    /// with the point ROIs of the file's own overlay
    /// ([`StackMeta::overlay`](fast_tiff_lib::StackMeta::overlay)), so that a
    /// save keeps them; the point counter's "Add into TIFF's overlay" replaces
    /// it, and its window starts from it. Only point ROIs are read, so a
    /// file's other shapes are not kept. While it is empty a save is exactly
    /// what it was without one; see [`crate::save`] for what a non-empty one
    /// changes.
    pub(crate) overlay: Vec<fast_tiff_lib::PointRoi>,
    pub(crate) overlay_records: Vec<std::sync::Arc<[u8]>>,
    overlay_revision: u64,
    /// The workers and caches every view of this document shares.
    pub(crate) services: Services,
    /// Set when this document is a plugin's result shown in this window: the
    /// document it was made from, and the scratch file it is read from, which
    /// it deletes when it goes. `path` is then that scratch file — named as
    /// the result, so the title is right — and is not the user's to be offered
    /// as the document's source; see [`source_path`](Self::source_path) and
    /// [`save_dir`](Self::save_dir).
    ///
    /// Last on purpose: fields drop in order, so `tiff` — the mapping of that
    /// file — is let go and the workers holding it are told to stop before the
    /// file is deleted. Their threads are not joined: each lets go of its share
    /// of the mapping a step later (see [`crate::worker`]), which the scratch
    /// file's retried delete allows for.
    pub(crate) derived: Option<crate::plugins::result::Derived>,
}

/// What a document runs and keeps for whoever shows it: the background
/// workers over its pixels, and the caches that hold for any view of it.
///
/// Every worker starts on first need, so a document nobody shows — a test's,
/// a plugin's input, one opened and closed again — runs no thread at all.
/// Each is a `LatestWorker` ([`crate::worker`]): a newer request, or dropping
/// it with the document, stops the job under way. Each is `None` while it has
/// not been needed, when its thread could not start, and always in a build
/// without threads; the work is then done inline, the same path either way.
pub(crate) struct Services {
    /// What the caches here are charged to: the budget of the viewer showing
    /// the document, and until one does ([`Services::default`]) one of their
    /// own with no total.
    memory: MemoryBudget,
    /// Background read-ahead: decode-ahead for frames that need decoding,
    /// page-touch for frames read straight from the file. See
    /// [`crate::prefetch`].
    pub(crate) prefetch: Option<Prefetcher>,
    /// Builds windows of a frame too large for one texture, off the
    /// interface thread, so zooming does not stop the program while a finer
    /// one is prepared.
    pub(crate) window_worker: Option<crate::window::WindowWorker>,
    /// Builds 3D volumes. Dropping it with the document cancels a build in
    /// flight: a closed file's half-built volume, and the memory it holds,
    /// goes within a plane rather than being finished beside the next file's.
    pub(crate) volume_builder: Option<VolumeBuilder>,
    /// Decoded strip bands, so moving the window re-uses what has already been
    /// decompressed instead of decompressing it again.
    ///
    /// Only ever filled for frames too large to upload whole; an ordinary
    /// image never puts anything in it, and so takes nothing of the budget.
    /// Keyed by display channel, and so
    /// emptied by the next build under another channel layout
    /// ([`BandCache::hold_layout`](crate::bandcache::BandCache::hold_layout)).
    /// See [`crate::bandcache`].
    pub(crate) bands: BandCache,
    /// Decoded planes of frames left, so that going back to one does not
    /// decode it again: kept by the views as they leave a frame, and looked
    /// up by them, by the copy and by the volume build. Only planes that had
    /// to be decoded: one borrowed from the file is never kept. See
    /// [`crate::planecache`].
    pub(crate) planes: PlaneCache,
    /// Full 3D volumes built, per timepoint of the newest volume generation,
    /// so that a timepoint of a 4D stack come back on show is one upload and
    /// no build: kept by the builds that make them, the background
    /// builder's and the one stepped on the interface thread, and looked up
    /// by the 3D view before it asks for a build. See
    /// [`crate::volumecache`].
    pub(crate) volumes: VolumeCache,
    /// The histograms of the frame on screen; see [`Document::histograms`].
    pub(crate) histograms: crate::histogram::FrameHistograms,
}

impl Default for Services {
    fn default() -> Self {
        Self::new(MemoryBudget::default())
    }
}

impl Services {
    /// Nothing running and nothing kept, with what will be charged to
    /// `memory`.
    pub(crate) fn new(memory: MemoryBudget) -> Self {
        Self {
            prefetch: None,
            window_worker: None,
            volume_builder: None,
            bands: BandCache::new(&memory),
            planes: PlaneCache::new(&memory),
            volumes: VolumeCache::new(&memory),
            histograms: Default::default(),
            memory,
        }
    }

    /// The read-ahead worker over `tiff`, started if it is not running.
    ///
    /// Whether it decodes a frame ahead or only touches its pages is not
    /// decided here, once, from the compression tag: it asks of each frame it
    /// is sent whether the channels asked for are read straight from the
    /// file ([`prefetch::touch_suffices`](crate::prefetch::touch_suffices)),
    /// which an uncompressed big-endian frame is not and an uncompressed
    /// frame in many contiguous strips is.
    pub(crate) fn start_prefetch(&mut self, tiff: &Arc<TiffStack>) -> Option<&Prefetcher> {
        if self.prefetch.is_none() {
            self.prefetch = Prefetcher::new(Arc::clone(tiff));
        }
        self.prefetch.as_ref()
    }

    /// The window worker over `tiff`, started if it is not running.
    pub(crate) fn start_window_worker(
        &mut self,
        tiff: &Arc<TiffStack>,
    ) -> Option<&crate::window::WindowWorker> {
        if self.window_worker.is_none() {
            self.window_worker =
                crate::window::WindowWorker::new(Arc::clone(tiff), BandCache::new(&self.memory));
            if self.window_worker.is_some() {
                // The worker keeps its own bands, and from here on it is the
                // one decoding windows. Holding a second full cache here would
                // be memory for a thread that has stopped asking.
                self.bands.set_share(IDLE_CACHE_BYTES);
            }
        }
        self.window_worker.as_ref()
    }

    /// Hold every cache here to its account: for a limit that has come down
    /// since it last kept anything, when another cache opened an account,
    /// or the total was lowered. The 2D and 3D views do it at every sync,
    /// so a cut is honoured by the next, whichever cache is in use: a lock
    /// for each that holds anything, nothing for the others.
    pub(crate) fn trim_caches(&mut self) {
        self.planes.trim();
        self.volumes.trim();
        self.bands.trim();
        if let Some(worker) = &self.window_worker {
            worker.trim();
        }
    }

    /// The volume builder over `tiff`, started if it is not running, keeping
    /// the full volumes it builds in [`volumes`](Self::volumes).
    pub(crate) fn start_volume_builder(&mut self, tiff: &Arc<TiffStack>) -> Option<&VolumeBuilder> {
        if self.volume_builder.is_none() {
            self.volume_builder = VolumeBuilder::new(Arc::clone(tiff), &self.volumes);
        }
        self.volume_builder.as_ref()
    }
}

impl Document {
    /// Open `path` and derive the full display model: resolved c/z/t roles, RGB
    /// or palette setup, per-channel contrast windows and the file's own LUT.
    /// No worker starts here: the document's background workers each start
    /// when a view first needs one.
    ///
    /// `apply_pseudocolor` carries the frontend's persistent preference onto the
    /// new stack (it only affects multi-channel grayscale stacks — see
    /// [`pseudocolor_applicable`](Self::pseudocolor_applicable)).
    #[cfg(feature = "mmap")]
    pub fn open(path: PathBuf, apply_pseudocolor: bool) -> anyhow::Result<Self> {
        Self::open_reporting(path, apply_pseudocolor, &mut |_| {})
    }

    /// [`open`](Self::open), reporting how far it has got.
    ///
    /// Indexing the IFD chain reports `Reading`. Channels that need contrast
    /// scans then report `Contrast`. RGB and CMYK use fixed display ranges.
    #[cfg(feature = "mmap")]
    pub(crate) fn open_reporting(
        path: PathBuf,
        apply_pseudocolor: bool,
        on_stage: &mut dyn FnMut(LoadStage),
    ) -> anyhow::Result<Self> {
        on_stage(LoadStage::Reading);
        let tiff = TiffStack::open(&path)?;
        Self::from_tiff_reporting(tiff, path, apply_pseudocolor, on_stage)
    }

    /// Same, for a stack already in memory. `name` is only a label — it fills
    /// the `path` field so a frontend can show a filename — so a browser can
    /// pass the picked file's name and nothing will try to touch the
    /// filesystem. The background workers share the stack itself, so they need
    /// no file either.
    ///
    /// `bytes` is owned (a `Vec<u8>`) or shared (an `Arc<[u8]>`), and is kept
    /// rather than copied either way — see [`fast_tiff_lib::Bytes`].
    pub fn from_bytes(
        bytes: impl Into<fast_tiff_lib::Bytes>,
        name: PathBuf,
        apply_pseudocolor: bool,
    ) -> anyhow::Result<Self> {
        Self::from_bytes_reporting(bytes, name, apply_pseudocolor, &mut |_| {})
    }

    /// [`from_bytes`](Self::from_bytes), reporting progress — see
    /// [`open_reporting`](Self::open_reporting).
    pub(crate) fn from_bytes_reporting(
        bytes: impl Into<fast_tiff_lib::Bytes>,
        name: PathBuf,
        apply_pseudocolor: bool,
        on_stage: &mut dyn FnMut(LoadStage),
    ) -> anyhow::Result<Self> {
        on_stage(LoadStage::Reading);
        let tiff = TiffStack::from_bytes(bytes)?;
        Self::from_tiff_reporting(tiff, name, apply_pseudocolor, on_stage)
    }

    /// The shared tail of both constructors: derive the display model from an
    /// already-indexed stack.
    fn from_tiff_reporting(
        tiff: TiffStack,
        path: PathBuf,
        apply_pseudocolor: bool,
        on_stage: &mut dyn FnMut(LoadStage),
    ) -> anyhow::Result<Self> {
        // A copy: `tiff.meta` stays as the file was parsed, and this is the
        // document's, which the point counter may replace.
        let overlay = tiff.meta.overlay.clone();
        // No worker is started here: each starts when a view first needs it
        // (see `Services`).
        let mut stack = Document {
            overlay_records: tiff.meta.overlay_records.clone(),
            overlay_revision: 0,
            tiff: Arc::new(tiff),
            path,
            frame_index: 0,
            slice_index: 0,
            display: Display::empty(),
            overlay,
            services: Services::default(),
            derived: None,
        };

        // Palette (indexed) images: the ColorMap is already installed as the
        // channel LUT by the lib; say so, so the fixed identity contrast
        // window is kept and its slider can be hidden. Ahead of the LUTs being
        // seeded for the channels, which gives every palette channel that map
        // (`Display::reseed_luts`).
        let palette = !stack.tiff.meta.is_imagej_composite()
            && stack.tiff.frames.first().is_some_and(|f| f.is_palette());
        if palette {
            stack.display.set_layout(ChannelLayout::Palette);
        }
        let (c, z, f) = (
            stack.tiff.meta.channels,
            stack.tiff.meta.slices,
            stack.tiff.meta.frames,
        );
        apply_resolved_dimensions_reporting(
            &mut stack,
            fast_tiff_lib::resolve_dimensions(c, z, f),
            &mut |done, total| on_stage(LoadStage::Contrast { done, total }),
        );
        stack.display.has_z_axis = stack.display.dims().slices > 1;
        // Remember the file's own LUT (a single-channel image carrying a
        // ColorMap / ImageJ LUT) so the LUT selector can offer a "Built-in"
        // option that restores it. Captured now, before pseudocolor could touch
        // it (it won't, for an explicit-LUT channel, but capture first anyway).
        //
        // `has_explicit_luts` alone is not the right test: it is only set for a
        // *coloured* map, and a palette image's ColorMap is just as much its
        // display transfer when it happens to be grey. Contrast-stretched
        // indexed exports are exactly that — a grayscale ramp that maps index
        // 16 to grey 46 and blacks out the unused tail. Dropping it left the
        // user stuck: picking any colormap replaced the ramp with the generic
        // linear one, the image went dark, and with the contrast slider
        // suppressed for palette stacks there was no way back.
        let has_own_lut = stack.tiff.meta.has_explicit_luts || palette;
        stack.display.builtin_lut = (has_own_lut && stack.display.channel_count() == 1)
            .then(|| stack.tiff.meta.channel_display[0].lut);
        // With the options known, the selector names the LUT installed: a
        // single-channel composite file wears red, which is not option 0.
        let channels = stack.display.channel_count();
        stack.display.reselect_gray_lut(channels);
        refresh_pseudocolor(&mut stack, apply_pseudocolor);

        Ok(stack)
    }

    /// The file: its bytes, its frame index and its metadata exactly as they
    /// were parsed. Shared with the workers that read its pixels, and never
    /// changed after it is opened.
    pub fn tiff(&self) -> &TiffStack {
        &self.tiff
    }

    /// The file this document was opened from, or for one loaded from bytes
    /// the name it was given: a label for a title bar, not necessarily a file
    /// there is (see [`source_path`](Self::source_path)).
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// How the document is shown: the c/z/t interpretation, the channels, their
    /// windows and LUTs (see [`Display`]).
    pub fn display(&self) -> &Display {
        &self.display
    }

    /// The display, to change what the user can change of it directly: a
    /// channel's contrast window and whether it is on (see [`DisplayMut`]).
    /// The interpretation and the LUTs change through the
    /// [`Viewer`](crate::Viewer).
    pub fn display_mut(&mut self) -> DisplayMut<'_> {
        DisplayMut::new(&mut self.display)
    }

    /// The ImageJ overlay a save writes: the point ROIs the file was opened
    /// with, until [`set_overlay`](Self::set_overlay) replaces them.
    pub fn overlay(&self) -> &[fast_tiff_lib::PointRoi] {
        &self.overlay
    }

    /// Encoded ImageJ overlay entries in drawing order.
    pub fn overlay_records(&self) -> &[std::sync::Arc<[u8]>] {
        &self.overlay_records
    }
    /// Changes when a canvas layer needs to refresh its cached geometry.
    pub fn overlay_revision(&self) -> u64 {
        self.overlay_revision
    }

    /// Replace the point overlay a save writes; empty, a save writes none.
    pub fn set_overlay(&mut self, rois: Vec<fast_tiff_lib::PointRoi>) {
        if self.overlay == rois {
            return;
        }
        self.overlay_records.retain(|r| r.get(6) != Some(&10));
        // The counter works in the displayed axes. Stored records always use
        // the file's axes, including when a Z stack is displayed as a movie.
        let file_axes = crate::display::Dims {
            channels: self.tiff.meta.channels,
            slices: self.tiff.meta.slices,
            frames: self.tiff.meta.frames,
        };
        let rgb = self.display.layout().shown_as_rgb();
        let shown = self.display.dims();
        self.overlay_records
            .extend(rois.iter().filter(|r| !r.points.is_empty()).map(|r| {
                crate::save::placed_for_imagej(r.clone(), file_axes, rgb, shown)
                    .to_imagej_bytes()
                    .into()
            }));
        self.overlay = rois;
        self.overlay_revision += 1;
    }

    /// The histograms of the frame on screen, binned from the decodes that
    /// showed it while a frontend asks for them
    /// ([`FrameInputs::histograms`](crate::FrameInputs::histograms)). A
    /// frontend plots these rather than decoding the frame again; see
    /// [`crate::histogram`].
    pub fn histograms(&self) -> &crate::histogram::FrameHistograms {
        &self.services.histograms
    }

    /// Number of complete Z slices available at the current timepoint.
    pub fn slice_count(&self) -> usize {
        self.slices_at(self.frame())
    }

    fn slices_at(&self, time: usize) -> usize {
        let dims = self.display.dims();
        let depth = dims.slices.max(1);
        if depth == 1 {
            return 1;
        }
        // A truncated last timepoint can still contain complete channel sets.
        let channels = if self.display.layout().shown_as_rgb() {
            1
        } else {
            dims.channels.max(1)
        };
        let full_slices = self.tiff.frames.len() / channels;
        full_slices
            .saturating_sub(time.saturating_mul(depth))
            .clamp(1, depth)
    }

    pub(crate) fn slice_at(&self, time: usize) -> usize {
        self.slice_index.min(self.slices_at(time) - 1)
    }

    /// A cache key for the displayed plane, shared by all of its channels.
    pub(crate) fn plane_key(&self, time: usize) -> usize {
        time * self.display.dims().slices.max(1) + self.slice_at(time)
    }

    /// The zero-based Z slice on screen in the 2D view.
    pub fn slice(&self) -> usize {
        self.slice_at(self.frame())
    }

    /// Select a Z slice independently of the playback position.
    pub fn set_slice(&mut self, slice: usize) {
        self.slice_index = slice.min(self.slice_count() - 1);
    }

    /// Frame count on the scrub/time axis (at least 1).
    pub fn frame_count(&self) -> usize {
        self.display.dims().frames.max(1)
    }

    /// The frame on screen: its index on the scrub/time axis, from 0.
    pub fn frame(&self) -> usize {
        self.frame_index
    }

    /// Show frame `i`, or the last frame when `i` is past it, so that a step
    /// or a scrub off the end lands on the end rather than on a frame that is
    /// not there.
    pub fn set_frame(&mut self, i: usize) {
        self.frame_index = i.min(self.frame_count() - 1);
    }

    /// Step `by` frames, back for a negative `by`, stopping at the first and
    /// the last frame rather than going past or wrapping round.
    pub fn step_frame(&mut self, by: isize) {
        self.set_frame(self.frame_index.saturating_add_signed(by));
    }

    /// The stack's pixel dimensions, from the first frame.
    pub fn dimensions(&self) -> Option<(u32, u32)> {
        self.tiff.frames.first().map(|f| (f.width, f.height))
    }

    /// The file this document is, when it is a file the user has: `None` for
    /// one loaded from bytes, whose `path` is only a name, and for a plugin's
    /// result, whose file is scratch.
    pub fn source_path(&self) -> Option<&std::path::Path> {
        (self.derived.is_none() && self.path.exists()).then_some(self.path.as_path())
    }

    /// The importer that opened this document, if it was imported.
    pub fn importer_id(&self) -> Option<&str> {
        self.derived.as_ref()?.importer_id.as_deref()
    }

    /// The file this document stands for: its own, or for a plugin's result
    /// the one it was made from — what a result made from *this* document is
    /// said to be made from in turn.
    pub fn original(&self) -> Option<PathBuf> {
        match &self.derived {
            Some(d) => d.made_from().map(std::path::Path::to_path_buf),
            None => self.source_path().map(std::path::Path::to_path_buf),
        }
    }

    /// Where "Save as…" should start: the folder of the file this document
    /// stands for (see [`original`](Self::original)), when there is one.
    pub fn save_dir(&self) -> Option<PathBuf> {
        self.original()
            .and_then(|p| std::path::absolute(p).ok())
            .and_then(|p| p.parent().map(std::path::Path::to_path_buf))
            .filter(|d| d.is_dir())
    }

    /// The volume's depth axis: Z for a 4D stack (`slices > 1`), else the whole
    /// frame axis. Mirrors what `volume::build_volume` assembles.
    pub fn volume_depth(&self) -> u32 {
        let dims = self.display.dims();
        let slices = dims.slices.max(1);
        if slices > 1 {
            slices as u32
        } else {
            dims.frames.max(1) as u32
        }
    }

    /// How many 3D volumes the stack has, one a timepoint: its timepoints
    /// when it has a time axis apart from the depth (4D), and one otherwise,
    /// whose depth is the frame axis.
    pub(crate) fn volume_timepoints(&self) -> usize {
        let dims = self.display.dims();
        match dims.slices > 1 {
            true => dims.frames.max(1),
            false => 1,
        }
    }
}

/// The [`Viewer`](crate::Viewer)'s open document, lent out to change what can
/// be changed of it in place: the frame on screen, a channel's window and
/// switch, the overlay a save writes. Had from
/// [`Viewer::document_mut`](crate::Viewer::document_mut); everything else of
/// the document reads through it.
///
/// A handle rather than `&mut Document`, so that the viewer's document cannot
/// be replaced, swapped or taken in place: one arrives only through an open,
/// which re-seeds playback, the 3D view and what the renderer holds along
/// with it.
///
/// ```compile_fail
/// # fn replace(viewer: &mut fast_tiff_viewer::Viewer, other: fast_tiff_viewer::Document) {
/// // There is no `&mut Document` to assign through.
/// *viewer.document_mut().unwrap() = other;
/// # }
/// ```
pub struct DocumentMut<'a> {
    doc: &'a mut Document,
}

impl std::ops::Deref for DocumentMut<'_> {
    type Target = Document;

    fn deref(&self) -> &Document {
        self.doc
    }
}

impl<'a> DocumentMut<'a> {
    /// Choose the measured channel range or the full slider bounds for binning.
    pub fn set_active_range_only(&mut self, active: bool) {
        self.doc.services.histograms.active_range_only = active;
    }

    pub(crate) fn new(doc: &'a mut Document) -> Self {
        DocumentMut { doc }
    }

    /// Update the backing file after saving a temporary document. Keep the
    /// current viewport, including changes made while the save was running.
    #[cfg(all(feature = "mmap", not(target_arch = "wasm32")))]
    pub fn finish_scratch_save(&mut self, saved: crate::save::SavedScratch) -> bool {
        if !Arc::ptr_eq(&self.doc.tiff, &saved.original) {
            return false;
        }
        if let Some(tiff) = saved.mapped {
            self.doc.services = Services::new(self.doc.services.memory.clone());
            self.doc.tiff = Arc::new(tiff);
        }
        self.doc.path = saved.path;
        drop(saved.original);
        // Keep the importer identity for commands such as Export OIR metadata.
        if self.doc.importer_id().is_some() {
            let derived = self.doc.derived.as_mut().unwrap();
            derived.scratch = None;
            derived.initial_display = None;
        } else {
            self.doc.derived = None;
        }
        true
    }

    /// Select the Z slice shown at the current timepoint.
    pub fn set_slice(&mut self, slice: usize) {
        self.doc.set_slice(slice);
    }

    /// [`Document::set_frame`]: show frame `i`, or the last frame when `i` is
    /// past it.
    pub fn set_frame(&mut self, i: usize) {
        self.doc.set_frame(i);
    }

    /// [`Document::step_frame`]: step `by` frames, stopping at the first and
    /// the last.
    pub fn step_frame(&mut self, by: isize) {
        self.doc.step_frame(by);
    }

    /// Attach validated regions to this document, keeping earlier annotations.
    pub fn append_regions(
        &mut self,
        points: Vec<fast_tiff_lib::PointRoi>,
        shapes: Vec<std::sync::Arc<[u8]>>,
    ) {
        self.doc.overlay.extend(points);
        self.doc.overlay_records.extend(shapes);
        self.doc.overlay_revision += 1;
    }

    /// [`Document::set_overlay`]: replace the overlay a save writes.
    pub fn set_overlay(&mut self, rois: Vec<fast_tiff_lib::PointRoi>) {
        self.doc.set_overlay(rois);
    }

    /// [`Document::display_mut`]: the display, to change a channel's window
    /// and whether it is on.
    pub fn display_mut(&mut self) -> DisplayMut<'_> {
        self.doc.display_mut()
    }
}
