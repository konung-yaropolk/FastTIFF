//! [`FrameInputs`]: what a frontend decides each frame and hands to
//! [`Viewer::sync`](crate::Viewer::sync).

use crate::screen::{LogicalPt, LogicalRect, LogicalVec, PhysicalPx};

/// What a frontend decides for one frame, and hands to
/// [`Viewer::sync`](crate::Viewer::sync).
///
/// Everything the core needs to know about the frontend's view, and nothing it
/// keeps: which part of the 2D image is on screen and in how many pixels, how
/// large the 3D view is and how finely to render it, whether the view is still
/// moving, and whether the histograms are being shown. The frontend works these
/// out from its own pan, zoom, panel and animation state, and passes them as one
/// value, so the frame contract is the signature of `sync` rather than a set of
/// fields to remember to write, in the right order, before calling it.
///
/// Sizes on screen are [`PhysicalPx`] everywhere: the device's own pixels,
/// which is what a GPU renders into and what decides how much detail is worth
/// decoding. A frontend thinking in logical points converts once, with
/// [`LogicalVec::to_physical`](crate::view2d::LogicalVec::to_physical); the
/// 2D view's part is worked out for it, by
/// [`ImagePlacement::inputs`](crate::view2d::ImagePlacement::inputs).
///
/// Kept by the frontend from one frame to the next where that matters: a
/// frame that does not lay the 2D view out (the 3D view is on screen, or the
/// panel has no room) leaves [`image`](Self::image) as the last frame that did,
/// which is what the residency of the 2D frame is still planned against.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameInputs {
    /// The 2D view: which part of the image is on screen, in how many pixels.
    pub image: ImageInputs,
    /// The 3D view: how large it is, how finely to render it, and an
    /// animation's turn of the volume.
    pub volume: VolumeInputs,
    /// Whether the 2D view is still moving under an animation or gesture, so
    /// any window started now would be planned against a zoom that has
    /// already changed by the time it is decoded.
    ///
    /// Set while a zoom step is gliding out or a pinch is live: a 2D view's
    /// [`View2d::is_moving`](crate::view2d::View2d::is_moving). Windows already
    /// finished are still taken — a better picture is always worth having —
    /// but no new one is started until the view settles. Without this an
    /// animated zoom decodes at every sampling level it passes through on the
    /// way, which is work the user never sees: the view is only at each of
    /// them for a few frames, and the level it is heading for is the only one
    /// that will still be wanted.
    ///
    /// The 3D view says how it is moving through
    /// [`VolumeInputs::downscale`] instead.
    pub moving: bool,
    /// Whether the frontend is showing the histograms of the frame on screen
    /// ([`Document::histograms`](crate::Document::histograms)): set while its
    /// histogram panel is open.
    ///
    /// While it is, the sync bins each frame it decodes for the screen (during
    /// playback, a few times a second, and by the read-ahead when it is
    /// reading ahead), and decodes what that did not cover: the channels
    /// switched off, a frame already on screen when the panel opened, and in
    /// the 3D view the 2D frame. A frame past the texture limit is binned from
    /// a view of the whole of it instead. Off, none of that is done, and the
    /// histograms held are left as they are. See [`crate::histogram`].
    pub histograms: bool,
}

/// The 2D view's side of [`FrameInputs`]: the part of the image on screen, and
/// the room it is drawn in.
///
/// The image is always drawn into the on-screen visible rect, with pan and
/// zoom done through the UV window — never through an oversized viewport,
/// which a GPU backend would clamp to the framebuffer (squashing the image
/// instead of zooming).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageInputs {
    /// The visible part of the image, `uv_offset .. uv_offset + uv_scale`, in
    /// fractions of the whole image (0..1 each way).
    pub uv_offset: [f32; 2],
    pub uv_scale: [f32; 2],
    /// The size of the area the image is drawn into.
    ///
    /// The other half of the same question: the UV window says *which* part
    /// of the image is on screen, this how much room there is to draw it, and
    /// together they decide how finely the image needs to be sampled. Without
    /// it a huge image is sampled as finely as the texture budget allows,
    /// which can be a hundred times more detail than the display can show,
    /// paid for on every zoom step. [`PhysicalPx::UNKNOWN`] falls back to the
    /// texture budget.
    pub viewport: PhysicalPx,
}

impl Default for ImageInputs {
    /// The whole image, in a viewport not yet known.
    fn default() -> Self {
        ImageInputs {
            uv_offset: [0.0, 0.0],
            uv_scale: [1.0, 1.0],
            viewport: PhysicalPx::UNKNOWN,
        }
    }
}

impl ImageInputs {
    /// The part of an image laid out at `image_min`, `image_size` across,
    /// that shows through `visible`, on a display of `pixels_per_point`.
    ///
    /// `visible` is the image's rect cut to the panel, which is all a frontend
    /// draws: the image overflowing the panel is what pan and zoom are. The
    /// size is the image's own rather than its rect's, which is not always the
    /// same number once added to the corner and taken off it again.
    pub(crate) fn of_visible(
        image_min: LogicalPt,
        image_size: LogicalVec,
        visible: LogicalRect,
        pixels_per_point: f32,
    ) -> Self {
        let inv = [1.0 / image_size.x.max(1.0), 1.0 / image_size.y.max(1.0)];
        let offset = visible.min - image_min;
        let size = visible.size();
        ImageInputs {
            uv_offset: [offset.x * inv[0], offset.y * inv[1]],
            uv_scale: [size.x * inv[0], size.y * inv[1]],
            viewport: size.to_physical(pixels_per_point),
        }
    }
}

/// A turn of the volume, row-major, in volume coordinates: what an animation
/// sets on top of the user's camera (see [`VolumeInputs::pose`]).
pub type Pose = [[f32; 3]; 3];

/// The 3D view's side of [`FrameInputs`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumeInputs {
    /// The size of the 3D view: what bounds the work of a frame (see
    /// `scivis_render::max_steps`), what the renderer renders at, and the
    /// ray-march projection's aspect ratio ([`aspect`](Self::aspect)).
    pub viewport: PhysicalPx,
    /// How many times smaller per axis to render the view than it is shown:
    /// 1 renders every pixel. A frontend sets the user's reduction while the
    /// user is moving the view, where a sharp frame is wasted, and 1 once it
    /// is still: what
    /// [`VolumeNavPrefs::downscale_after`](crate::camera::VolumeNavPrefs::downscale_after)
    /// says.
    pub downscale: u32,
    /// The size of the screen (unknown when the frontend cannot tell). A
    /// volume keeps at most about twice its longest side in voxels along any
    /// axis — more than that cannot be seen even zoomed in twofold — however
    /// much GPU memory there is.
    pub screen: PhysicalPx,
    /// A turn of the volume about the middle of the volume under the centre
    /// of the view (see `VolumeCamera::pivot_distance`), on top of the user's
    /// camera. Set by a frontend playing an animation, frame by frame; `None`
    /// the rest of the time.
    ///
    /// Separate from the camera on purpose: the camera
    /// ([`VolumeSettings::cam`](crate::VolumeSettings::cam)) is what the user
    /// set up and the animation is seen from, and leaving it untouched is what
    /// lets a frontend tell that the user has taken the view back (it changed)
    /// and put the view back exactly as it was when the animation ends.
    pub pose: Option<Pose>,
    /// How much of a volume build a sync may do on the frontend's own
    /// thread, where there is no other thread to build it on (a browser),
    /// in work units: reading a depth of the stack is one per 256 Ki samples
    /// it reads, every channel's plane at that depth, and a slab of the mip
    /// chain one per 1 Mi components it reads. A sync reads at least one
    /// depth, every channel's, or builds one slice of the mip chain, whatever
    /// this says: no number of units makes a sync read less than that. The
    /// rest of the build waits for the syncs after, each asking for another
    /// frame ([`SyncOutcome::needs_repaint`](crate::SyncOutcome)), so the
    /// frames stay short while the volume is built rather than one taking all
    /// of it. Ignored where the build runs on a thread of its own.
    ///
    /// [`BUILD_UNITS_PER_SYNC`] by default.
    pub build_units: u32,
    /// How many bytes of a new volume a sync may hand the GPU: a volume that
    /// needs new textures (the first of a stack, or one rebuilt smaller) is
    /// handed over this much a sync, every level of every texture in whole
    /// z-slices, at least one slice a sync, and is drawn once all of it is
    /// up. Each sync while it is asks for another frame
    /// ([`SyncOutcome::needs_repaint`](crate::SyncOutcome)), and the 3D view
    /// shows its loading state meanwhile, as while the volume is built. A
    /// volume that refills the textures there (a 4D step through time) is
    /// handed over whole, whatever this says: in shares, the view would show
    /// two timepoints at once.
    ///
    /// [`UPLOAD_BYTES_PER_SYNC`] by default.
    pub upload_bytes: u64,
    /// Past how many bytes of the file the planes of a volume take (each
    /// IFD's pieces as stored where it is compressed, its samples where it
    /// is not) the 3D view shows a coarse preview of it first, at once, and
    /// then the full volume, which replaces it once it is up
    /// ([`Viewer::volume_preview`](crate::Viewer::volume_preview)). A preview
    /// reads one plane in eight along the depth and is no more than 32 MiB on
    /// the GPU. Decided once a volume is planned, from the file, not from
    /// how long a build took: `0` previews every volume a preview is smaller
    /// than, and `u64::MAX` none.
    ///
    /// [`PREVIEW_THRESHOLD`] by default.
    pub preview_from: u64,
}

/// The default [`VolumeInputs::build_units`]: one 1024 x 1024 plane of one
/// channel a sync, and more planes a sync where they are smaller.
///
/// Measured in Chromium 156 (WebGPU, a 16-thread desktop) entering 3D on
/// 512 planes of 1024 x 1024 16-bit LZW, built to 512 x 1024 x 512: at
/// this the frames of the build took a median of 19-20 ms and some 25 at
/// the 95th percentile, none over 50 (the longest 47 ms in one run, the
/// first, which plans the volume too, and 38 in another), and the volume
/// came 7% later than when the whole build held the page in one 11-second
/// task. At 8 units a frame took 38 ms, and the first, and the first of the
/// mip chain, over 50: past what makes a page feel stuck, for 3% sooner.
/// The frame the volume lands in is longer, 0.25-0.33 s on that stack, most
/// of it handing the volume to the GPU.
///
/// A depth is read whole whatever it costs, so larger planes or more
/// channels give longer frames than these: a 2048 x 2048 plane (16 units),
/// or two channels of 1024 x 1024 (8), is a frame four or two times as long,
/// until a step can read part of a depth.
pub const BUILD_UNITS_PER_SYNC: u32 = 4;

/// The default [`VolumeInputs::upload_bytes`] in a browser: 32 MiB, a frame
/// of 4 ms or so in WebGPU.
///
/// Measured in Chromium (WebGPU, a Quadro P620) entering 3D on a 585 MiB
/// volume: handed over whole, it was one task of 274-299 ms, nearly all of
/// it `writeTexture`. In 32 MiB shares, 19 tasks: the first, which lands the
/// build and makes the textures, 33-36 ms, the next two 12-15 ms, the rest
/// 3-7 ms, and the volume up some 0.5 s later than whole. 64 MiB made the
/// first four 23-46 ms and was no sooner (one 64 MiB `writeTexture` cost
/// more than two of 32 MiB); 16 MiB, a first of 26 ms and the rest 2 ms,
/// put the volume up 0.17 s later still.
#[cfg(target_arch = "wasm32")]
pub const UPLOAD_BYTES_PER_SYNC: u64 = 32 << 20;
/// The default [`VolumeInputs::upload_bytes`] on the desktop: 64 MiB, a sync
/// of 6-13 ms.
///
/// Measured with wgpu on Vulkan (a 2 GB Quadro P620), entering 3D: a 768 MiB
/// volume handed over whole was a sync of 237-367 ms, and a 1.2 GiB one (a
/// 2 GiB stack, reduced to the card) 348-432 ms. In 64 MiB shares the worst
/// sync, the one that lands the build and makes the textures, was 17-31 ms,
/// and every other 6-13 ms; the volume was up 0.26 s (768 MiB) and 0.40 s
/// (1.2 GiB) later than whole. 32 MiB shares put it up another 0.2-0.3 s
/// later for syncs of 6 ms; at 128 MiB and more the first share alone was
/// 37-172 ms, as a write that size into new textures waits on the driver.
#[cfg(not(target_arch = "wasm32"))]
pub const UPLOAD_BYTES_PER_SYNC: u64 = 64 << 20;

/// The default [`VolumeInputs::preview_from`] where a volume is built on a
/// thread of its own. Set from the volume bench on 16 threads: an LZW stack
/// built at about 1 GB of its file a second, ZSTD at 1.5 and an
/// uncompressed one at 7, so a volume under 256 MiB of the file is built in
/// a quarter of a second or less, and a preview of it would be on screen
/// for no longer than that before the full volume replaced it. Over it, on
/// a 256 x 2048 x 2048 16-bit LZW stack, the preview came in 0.2 s and the
/// full volume in 1.7 s.
#[cfg(feature = "threads")]
pub const PREVIEW_THRESHOLD: u64 = 256 << 20;
/// The default [`VolumeInputs::preview_from`] where a volume is built a
/// share a sync, on the frontend's own thread (a browser). Chromium built a
/// 512 x 1024 x 1024 16-bit LZW stack at about 70 MB of its file a second,
/// so 64 MiB is a second of waiting; that stack's preview was up 1.4 s
/// after entering 3D, where its full volume took 12.6 s.
#[cfg(not(feature = "threads"))]
pub const PREVIEW_THRESHOLD: u64 = 64 << 20;

impl Default for VolumeInputs {
    /// A sharp, unturned view the size of a common screen, on a screen of
    /// unknown size: what a frame before the 3D view is first laid out plans
    /// against.
    fn default() -> Self {
        VolumeInputs {
            viewport: PhysicalPx::new(1920.0, 1080.0),
            downscale: 1,
            screen: PhysicalPx::UNKNOWN,
            pose: None,
            build_units: BUILD_UNITS_PER_SYNC,
            upload_bytes: UPLOAD_BYTES_PER_SYNC,
            preview_from: PREVIEW_THRESHOLD,
        }
    }
}

impl VolumeInputs {
    /// The view's aspect ratio (width / height), for the ray-march projection,
    /// within 0.1..=10.
    pub fn aspect(&self) -> f32 {
        (self.viewport.width / self.viewport.height.max(1.0)).clamp(0.1, 10.0)
    }

    /// The most samples a ray of this view may take
    /// (`VolumeParams::max_steps`) with `channels` channels sampled `interp`:
    /// what keeps a frame of the whole viewport within the frame budget (see
    /// `scivis_render::max_steps`).
    ///
    /// The whole viewport's even while the view renders reduced
    /// ([`downscale`](Self::downscale)), so a reduced frame takes as many
    /// steps along each ray as a sharp one and does a fraction of the work,
    /// which is what reducing it is for. Worked out from the reduced size, its
    /// rays could take up to sixteen times the steps, and a large volume would
    /// move barely faster than it stands.
    pub(crate) fn max_steps(&self, channels: usize, interp: scivis_render::VolumeInterp) -> i32 {
        let [w, h] = self.viewport.whole();
        scivis_render::max_steps(w as f64 * h as f64, channels, interp)
    }
}

#[cfg(test)]
#[path = "frame_tests.rs"]
mod tests;
