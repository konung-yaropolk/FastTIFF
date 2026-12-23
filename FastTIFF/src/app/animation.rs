//! Carrying out a plugin's animation of the 3D view: playing it, and recording
//! one cycle of it to a TIFF.
//!
//! A plugin declares the motion — one pose of the volume per frame — and this
//! is the host's half: show the poses in turn, stop the moment the user takes
//! the view back, and for a save, render each pose once and keep the picture.
//!
//! # The camera is not touched
//!
//! A pose turns the *volume* (see `VolumeInputs::pose` in `fast-tiff-viewer`),
//! and the user's camera stays exactly as they left it. That is what makes the
//! stop rule cheap and exact: every way of moving the view — a drag, the wheel,
//! the arrow and WASD keys, Reset, switching the navigation style — changes the
//! camera, so a camera that is no longer the one the animation started from
//! *is* the user taking the view back, whatever gesture did it. A press on the
//! view that moves nothing counts too, because grabbing a spinning thing is
//! how people stop it. And because the camera never moved, stopping puts the
//! view back where it was by simply dropping the pose.
//!
//! # Recording renders each pose off screen
//!
//! The 3D view is a ray-march with no resolution of its own (every pixel is a
//! ray), so the movie is not tied to the window: each pose is rendered again,
//! off screen, at the movie's size, and read back. The view on screen shows
//! the same pose meanwhile, so the user sees what is being recorded, and
//! nothing drawn over the view (the coordinate box, a dialog in the browser)
//! is in the movie.
//!
//! The size is chosen once, when the first frame is rendered: the shape of the
//! view on screen, made as large as it takes for every pixel of the stack in
//! view to be at least a pixel of the movie, and never smaller than the view
//! is on screen. See [`movie_size`]. Or, when the plugin asks for
//! `MovieResolution::Window`, the view's own size.
//!
//! The renderer draws a frame in tiles, a tile a frame of the interface, so a
//! large frame takes several before it comes back. See
//! `scivis_render::CAPTURE_TILE` for why.
//!
//! A readback lands a frame or more after it is asked for, and only then is
//! the next pose rendered, so every pose is in the movie exactly once.
//!
//! On the desktop the frames go to a writer thread as they arrive, so a long
//! recording is never held in memory whole; in the browser, which has no
//! threads and no files, they are encoded in memory for the new viewer tab.

use super::platform::{Current, Destination, Placement, Platform as _, Purpose, TARGET};
use fast_tiff_lib::{Compression, SampleType, StackMetaWrite, TiffWriter, WriterOptions};
use fast_tiff_viewer::camera::{CameraState, NavMode, OrbitPoint};
use fast_tiff_viewer::{ImageRenderer as _, VolumeRenderer};
use fasttiff_plugin_api::{Animation, AnimationOutput, MovieResolution};
use scivis_render::VolumeImage;
use std::io::{Seek, Write};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

/// Frames to let pass once the volume is ready, before the first render: the
/// first frame after a switch to 3D lays the view out, and the one after it is
/// the first drawn at its final size, which is the shape the movie takes.
const WARMUP_FRAMES: u32 = 2;

/// The longest side a movie frame may have, whatever the GPU allows: a frame
/// this size is already 200 MB of RGB to compress.
pub(super) const MOVIE_MAX_SIDE: u32 = 8192;

/// Frames the writer thread may have waiting before the next pose is held
/// back. A large movie compresses more slowly than it renders, and frames
/// queued without a limit would pile up in memory.
const WRITER_QUEUE: usize = 3;

/// How long to wait for the writer to catch up before looking again, in
/// seconds.
const WRITER_WAIT: f64 = 0.01;

/// The user's camera, as it was when the animation started.
///
/// Everything the user can change by moving the view: the whole camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct CameraMark {
    yaw: f32,
    pitch: f32,
    dist: f32,
    target: [f32; 3],
    fly_pos: [f32; 3],
    nav: NavMode,
    orbit_point: OrbitPoint,
}

impl CameraMark {
    pub(super) fn of(cam: &CameraState) -> CameraMark {
        CameraMark {
            yaw: cam.yaw,
            pitch: cam.pitch,
            dist: cam.dist,
            target: cam.target,
            fly_pos: cam.fly_pos,
            nav: cam.nav,
            orbit_point: cam.orbit_point,
        }
    }

    /// Whether the user has moved the view since this was taken.
    pub(super) fn moved(&self, cam: &CameraState) -> bool {
        *self != CameraMark::of(cam)
    }

    /// Whether the two see the same picture: the pose alone, without the
    /// navigation style and orbiting point, which change how the next gesture
    /// moves the view and not the view.
    pub(super) fn same_pose(&self, other: &CameraMark) -> bool {
        (self.yaw, self.pitch, self.dist, self.target, self.fly_pos)
            == (
                other.yaw,
                other.pitch,
                other.dist,
                other.target,
                other.fly_pos,
            )
    }
}

/// Why an animation ended.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Ended {
    /// The user took the view back: moved it, or pressed on it.
    Interacted,
    /// The view went back to 2D.
    LeftVolume,
    /// A different stack, or the same one re-laid out, is in the view now.
    StackChanged,
    /// The plugin, or the user through it, asked.
    Asked,
    /// Another animation took its place.
    Replaced,
    /// A recording could not go on.
    Failed(String),
}

impl Ended {
    /// What to tell the user, for a recording that ended this way. A playing
    /// animation ending is not news — the user is the one who stopped it — but
    /// a save that did not happen is.
    pub(super) fn recording_message(&self) -> String {
        let why = match self {
            Ended::Interacted => "the view was moved",
            Ended::LeftVolume => "the view went back to 2D",
            Ended::StackChanged => "a different stack was opened",
            Ended::Asked => "Stop was pressed",
            Ended::Replaced => "another animation was started",
            Ended::Failed(why) => why.as_str(),
        };
        format!("Recording stopped: {why}.")
    }
}

/// A rendered movie can be a document in its own right, or a plugin-requested export.
pub(super) enum MovieTarget {
    Save(Destination),
    NewWindow {
        name: String,
        #[cfg(not(target_arch = "wasm32"))]
        scratch: fast_tiff_viewer::plugins::ScratchFile,
        #[cfg(target_arch = "wasm32")]
        bytes: Vec<u8>,
    },
}

impl MovieTarget {
    fn new_window(
        stem: &str,
        source: Option<&std::path::Path>,
        fps: f32,
    ) -> Result<(Self, FrameSink), String> {
        let name = format!("{stem}-animation");
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (file, scratch) = fast_tiff_viewer::plugins::ScratchFile::for_movie(&name, source)
                .map_err(|e| format!("could not create the animation document: {e}"))?;
            let sink = FrameSink::file_writer(scratch.path().to_owned(), fps, Some(file));
            Ok((Self::NewWindow { name, scratch }, sink))
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = source;
            Ok((
                Self::NewWindow {
                    name: format!("{name}.tif"),
                    bytes: Vec::new(),
                },
                FrameSink::in_memory(fps),
            ))
        }
    }
}

/// A recording in progress.
pub(super) struct Recording {
    /// The pose whose render has been asked for and has not come back.
    waiting: Option<usize>,
    warmup: u32,
    /// The size of every frame, in pixels, fixed when the first is asked for:
    /// every frame of a TIFF stack is the same size.
    size: Option<(u32, u32)>,
    frames: FrameSink,
    /// Frames rendered so far.
    pub(super) done: usize,
    pub(super) dest: MovieTarget,
    /// How large the plugin asked the frames to be.
    pub(super) resolution: MovieResolution,
}

/// An animation being carried out.
pub(super) struct Running {
    /// The plugin that started it, by its registry index — whose dialog's
    /// button reads Stop, and whose Stop stops it.
    pub(super) plugin: usize,
    poses: Vec<[[f32; 3]; 3]>,
    fps: f32,
    mark: CameraMark,
    /// Which volume the view showed when it started
    /// ([`Viewer::volume_identity`](fast_tiff_viewer::Viewer::volume_identity)):
    /// a different number is a different stack, or the same one with its axes
    /// reassigned. (Not a rebuild of the same volume, smaller for want of GPU
    /// memory: that is waited out, like a first build.)
    generation: u64,
    /// The frontend clock when pose 0 was first shown. `None` until the volume
    /// is ready to be drawn, so a long first build does not eat into the cycle.
    started: Option<f64>,
    pub(super) recording: Option<Recording>,
}

/// What one frame should look like, according to the animation.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Step {
    /// Show this pose. If `capture` is set, also render it off screen at that
    /// size, for the movie. Ask for the next frame no later than
    /// `repaint_after` seconds from now.
    Show {
        pose: [[f32; 3]; 3],
        capture: Option<(u32, u32)>,
        repaint_after: f64,
    },
    /// The animation is over.
    End(Ended),
    /// A recording has every frame; the movie is being finished.
    Recorded,
}

/// What the frame the animation is stepping through looks like.
pub(super) struct Frame<'a> {
    /// The frontend clock, in seconds.
    pub(super) now: f64,
    pub(super) in_volume: bool,
    /// Which volume the view shows
    /// ([`Viewer::volume_identity`](fast_tiff_viewer::Viewer::volume_identity)).
    pub(super) generation: u64,
    pub(super) camera: &'a CameraState,
    /// Whether the pointer was pressed on the 3D view since the last frame.
    pub(super) pressed: bool,
    /// Whether the volume is built and the view has been drawn at least once.
    pub(super) ready: bool,
    /// Whether the volume could not be built
    /// ([`Viewer::volume_failed`](fast_tiff_viewer::Viewer::volume_failed)):
    /// it will never be ready.
    pub(super) failed: bool,
    /// The size a movie of the view would be now (see [`movie_size`]).
    pub(super) movie_size: Option<(u32, u32)>,
    /// Whether an off-screen render is still on its way back, so another
    /// cannot be asked for yet.
    pub(super) capture_busy: bool,
    /// The off-screen render that came back this frame, if one did.
    pub(super) shot: Option<Result<VolumeImage, String>>,
}

impl Running {
    /// Start carrying out `animation` for `plugin`, from the camera `cam` and
    /// the volume generation `generation`. `recording` is where the frames go,
    /// for a save.
    pub(super) fn new(
        plugin: usize,
        animation: Animation,
        cam: &CameraState,
        generation: u64,
        recording: Option<(MovieTarget, FrameSink)>,
    ) -> Running {
        let resolution = animation.resolution;
        Running {
            plugin,
            poses: animation.poses.into_iter().map(|p| p.rotation).collect(),
            fps: animation.fps,
            mark: CameraMark::of(cam),
            generation,
            started: None,
            recording: recording.map(|(dest, frames)| Recording {
                waiting: None,
                warmup: WARMUP_FRAMES,
                size: None,
                frames,
                done: 0,
                dest,
                resolution,
            }),
        }
    }

    /// How many frames one cycle is.
    pub(super) fn total(&self) -> usize {
        self.poses.len()
    }

    /// Decide this frame.
    pub(super) fn step(&mut self, f: Frame<'_>) -> Step {
        // The stop rules first, and for a recording as much as for a play: a
        // movie of a view the user was moving is not the movie they asked for.
        if !f.in_volume {
            return Step::End(Ended::LeftVolume);
        }
        if f.generation != self.generation {
            return Step::End(Ended::StackChanged);
        }
        if f.failed {
            // Waiting for it would wait for ever, a recording a frame at a
            // time as fast as frames come.
            return Step::End(Ended::Failed("the 3D volume could not be built".into()));
        }
        if f.pressed || self.mark.moved(f.camera) {
            return Step::End(Ended::Interacted);
        }

        let period = 1.0 / self.fps as f64;
        let Some(rec) = self.recording.as_mut() else {
            // Playing. The clock starts when there is something to see — and
            // only then is readiness asked about: a 4D stack whose movie plays
            // on rebuilds its volume every timepoint, and snapping back to the
            // first pose for each of those builds would make it judder.
            let started = match self.started {
                Some(s) => s,
                None if f.ready => *self.started.insert(f.now),
                None => {
                    return Step::Show {
                        pose: self.poses[0],
                        capture: None,
                        repaint_after: period,
                    }
                }
            };
            let i = pose_index(f.now - started, self.fps, self.poses.len());
            return Step::Show {
                pose: self.poses[i],
                capture: None,
                repaint_after: period,
            };
        };

        // Recording: not paced by the clock but by the renders, one pose per
        // render, each asked for as soon as the last is in.
        let asap = 0.0;
        let show = |pose: usize, capture: Option<(u32, u32)>, repaint_after: f64| Step::Show {
            pose: self.poses[pose],
            capture,
            repaint_after,
        };
        if !f.ready {
            return show(0, None, asap);
        }
        if rec.warmup > 0 {
            rec.warmup -= 1;
            return show(0, None, asap);
        }
        if let Some(i) = rec.waiting {
            let Some(shot) = f.shot else {
                return show(i, None, asap);
            };
            rec.waiting = None;
            let image = match shot {
                Ok(image) => image,
                Err(why) => return Step::End(Ended::Failed(why)),
            };
            if Some((image.width, image.height)) != rec.size {
                return Step::End(Ended::Failed(format!(
                    "a frame came back {} x {} instead of the movie's size",
                    image.width, image.height
                )));
            }
            let size = (image.width as usize, image.height as usize);
            if let Err(why) = rec.frames.push(rgb_of(&image), size) {
                return Step::End(Ended::Failed(why));
            }
            rec.done = i + 1;
            if rec.done == self.poses.len() {
                return Step::Recorded;
            }
        }
        let next = rec.done;
        let Some(size) = rec.size.or(f.movie_size) else {
            return show(next, None, asap);
        };
        if f.capture_busy || rec.frames.busy() {
            return show(next, None, WRITER_WAIT);
        }
        rec.size = Some(size);
        rec.waiting = Some(next);
        show(next, Some(size), asap)
    }
}

/// The size of a movie of the 3D view, in pixels: the shape of the view as it
/// is on screen (`panel`, in pixels), as large as it takes for a pixel of the
/// stack in view to be at least a pixel of the movie (`detail_height` — see
/// `VolumeSettings::detail_height`), and never smaller than the view on screen.
///
/// Scaled down, keeping the shape, to `max_side`. `None` for a view with no
/// size to copy.
pub(super) fn movie_size(
    panel: (f32, f32),
    detail_height: f32,
    max_side: u32,
) -> Option<(u32, u32)> {
    let (w, h) = panel;
    if !(w >= 1.0 && h >= 1.0 && w.is_finite() && h.is_finite()) {
        return None;
    }
    let grow = if detail_height.is_finite() {
        (detail_height / h).max(1.0)
    } else {
        1.0
    };
    let (w, h) = (w * grow, h * grow);
    let fit = (max_side.max(1) as f32 / w.max(h)).min(1.0);
    let side = |v: f32| ((v * fit).round() as u32).clamp(1, max_side.max(1));
    Some((side(w), side(h)))
}

/// Which of `n` poses to show `elapsed` seconds in, at `fps` a second, looping.
pub(super) fn pose_index(elapsed: f64, fps: f32, n: usize) -> usize {
    if n == 0 || !elapsed.is_finite() || elapsed <= 0.0 {
        return 0;
    }
    ((elapsed * fps as f64).floor() as u64 % n as u64) as usize
}

/// A rendered view's pixels as packed RGB, which is what the movie stores.
///
/// The ray-march is opaque, so the alpha carries nothing.
pub(super) fn rgb_of(image: &VolumeImage) -> Vec<u8> {
    let mut out = Vec::with_capacity(image.rgba.len() / 4 * 3);
    for p in image.rgba.as_chunks::<4>().0.iter() {
        out.extend_from_slice(&p[..3]);
    }
    out
}

/// How the movie is written: 8-bit RGB, one frame per pose, at the animation's
/// rate, marked to loop.
///
/// Deflate at its fastest setting. A render is mostly black around the volume,
/// which squeezes to a fraction of its size at almost no cost, and a writer
/// that fell far behind the captures would hold frames in memory waiting.
pub(super) fn movie_options(width: usize, height: usize, fps: f32) -> WriterOptions {
    let meta = StackMetaWrite::new(1, 1)
        .fps(fps as f64)
        .frame_interval_s(1.0 / fps as f64)
        .loop_playback(true);
    WriterOptions::new(width as u32, height as u32, SampleType::U8)
        .samples_per_pixel(3)
        .compression(Compression::Deflate)
        .compression_level(1)
        .metadata(meta)
}

/// Writes a movie a frame at a time, opening the writer on the first frame,
/// which is the one that says how large they are.
pub(super) struct MovieWriter<W: Write + Seek> {
    open: Option<W>,
    fps: f32,
    writer: Option<TiffWriter<W>>,
    pub(super) frames: usize,
}

impl<W: Write + Seek> MovieWriter<W> {
    pub(super) fn new(out: W, fps: f32) -> Self {
        MovieWriter {
            open: Some(out),
            fps,
            writer: None,
            frames: 0,
        }
    }

    pub(super) fn push(&mut self, rgb: &[u8], (w, h): (usize, usize)) -> Result<(), String> {
        if self.writer.is_none() {
            let out = self
                .open
                .take()
                .ok_or("the movie writer has already failed")?;
            self.writer = Some(
                TiffWriter::new(out, movie_options(w, h, self.fps))
                    .map_err(|e| format!("could not start the movie: {e:#}"))?,
            );
        }
        let w = self.writer.as_mut().expect("opened above");
        w.write_frame_bytes(rgb)
            .map_err(|e| format!("could not write a frame of the movie: {e:#}"))?;
        self.frames += 1;
        Ok(())
    }

    pub(super) fn finish(self) -> Result<W, String> {
        match self.writer {
            Some(w) => w
                .finish()
                .map_err(|e| format!("could not finish the movie: {e:#}")),
            None => Err("the movie has no frames".into()),
        }
    }
}

// ------------------------------------------------------------ where frames go

/// The far end of a recording: a writer thread for a file, memory for a
/// download — so in practice a thread on the desktop and memory in the
/// browser, the only target that downloads and the one with no threads.
pub(super) struct FrameSink(Sink);

enum Sink {
    Thread {
        tx: Option<std::sync::mpsc::Sender<Msg>>,
        done: std::sync::mpsc::Receiver<Result<usize, String>>,
        /// Frames sent and not yet written.
        queued: Arc<AtomicUsize>,
        /// Joined only where a caller has to know the abandoned file is gone
        /// — the tests. The app lets the thread finish on its own.
        #[cfg_attr(not(test), allow(dead_code))]
        writer: Option<std::thread::JoinHandle<()>>,
    },
    // Boxed: the writer is large, and the other two are a few pointers.
    Memory(Option<Box<MovieWriter<std::io::Cursor<Vec<u8>>>>>),
    /// The frames, handed straight to a test.
    #[cfg(test)]
    Test(std::sync::mpsc::Sender<Vec<u8>>, usize),
}

enum Msg {
    Frame(Vec<u8>, (usize, usize)),
    Finish,
}

/// A recording whose frames are all in, being written out.
pub(super) struct Saving {
    pub(super) dest: MovieTarget,
    done: Done,
}

enum Done {
    Thread(std::sync::mpsc::Receiver<Result<usize, String>>),
    Ready(Option<Result<usize, String>>),
}

impl Saving {
    /// How the save went, once it is over: the frame count, or why not.
    pub(super) fn poll(&mut self) -> Option<Result<usize, String>> {
        match &mut self.done {
            Done::Thread(rx) => match rx.try_recv() {
                Ok(r) => Some(r),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    Some(Err("the movie writer stopped without finishing".into()))
                }
            },
            Done::Ready(r) => r.take(),
        }
    }
}

impl FrameSink {
    /// Frames written to `path` by a thread of their own.
    ///
    /// The file is created when the first frame arrives and removed again if
    /// the recording stops before the last: a half movie is not a movie, and
    /// one left behind under the name the user chose would be mistaken for one.
    ///
    /// A thread of its own rather than a job (`Platform::spawn_job`): it lives
    /// for the whole recording, waiting on frames. Only ever asked for with a
    /// file to write, which only the desktop has.
    pub(super) fn to_file(path: std::path::PathBuf, fps: f32) -> FrameSink {
        Self::file_writer(path, fps, None)
    }

    fn file_writer(
        path: std::path::PathBuf,
        fps: f32,
        mut opened: Option<std::fs::File>,
    ) -> FrameSink {
        let (tx, rx) = std::sync::mpsc::channel::<Msg>();
        let (done_tx, done) = std::sync::mpsc::channel();
        let queued = Arc::new(AtomicUsize::new(0));
        let written = Arc::clone(&queued);
        let writer = std::thread::spawn(move || {
            let mut movie: Option<MovieWriter<std::io::BufWriter<std::fs::File>>> = None;
            let remove_partial = opened.is_none();
            let fail = |why: String, created: bool| {
                if created && remove_partial {
                    let _ = std::fs::remove_file(&path);
                }
                let _ = done_tx.send(Err(why));
            };
            loop {
                match rx.recv() {
                    Ok(Msg::Frame(rgb, size)) => {
                        if movie.is_none() {
                            match opened
                                .take()
                                .map_or_else(|| std::fs::File::create(&path), Ok)
                            {
                                Ok(f) => {
                                    movie = Some(MovieWriter::new(std::io::BufWriter::new(f), fps))
                                }
                                Err(e) => {
                                    return fail(format!("could not create the file: {e}"), false)
                                }
                            }
                        }
                        let pushed = movie.as_mut().expect("created above").push(&rgb, size);
                        written.fetch_sub(1, Ordering::Relaxed);
                        if let Err(why) = pushed {
                            return fail(why, true);
                        }
                    }
                    Ok(Msg::Finish) => {
                        let Some(m) = movie.take() else {
                            return fail("the movie has no frames".into(), false);
                        };
                        let n = m.frames;
                        let written = m
                            .finish()
                            .and_then(|mut w| w.flush().map_err(|e| e.to_string()));
                        match written {
                            Ok(()) => {
                                let _ = done_tx.send(Ok(n));
                            }
                            Err(why) => fail(why, true),
                        }
                        return;
                    }
                    // The recording was abandoned: nothing more is coming, and
                    // what was written is not a movie.
                    Err(_) => {
                        if let Some(m) = movie.take() {
                            drop(m);
                            if remove_partial {
                                let _ = std::fs::remove_file(&path);
                            }
                        }
                        return;
                    }
                }
            }
        });
        FrameSink(Sink::Thread {
            tx: Some(tx),
            done,
            queued,
            writer: Some(writer),
        })
    }

    /// Frames kept in memory, for a download at the end.
    pub(super) fn in_memory(fps: f32) -> FrameSink {
        FrameSink(Sink::Memory(Some(Box::new(MovieWriter::new(
            std::io::Cursor::new(Vec::new()),
            fps,
        )))))
    }

    /// Where the frames for `dest` go: a thread writing the file, or memory
    /// for the download.
    pub(super) fn for_destination(dest: &Destination, fps: f32) -> FrameSink {
        match dest {
            Destination::File(path) => FrameSink::to_file(path.clone(), fps),
            Destination::Download(_) => FrameSink::in_memory(fps),
        }
    }

    /// A sink whose frames arrive on the returned channel.
    #[cfg(test)]
    pub(super) fn for_test() -> (FrameSink, std::sync::mpsc::Receiver<Vec<u8>>) {
        let (tx, rx) = std::sync::mpsc::channel();
        (FrameSink(Sink::Test(tx, 0)), rx)
    }

    /// Give up on the recording, and wait until whatever it wrote is gone.
    #[cfg(test)]
    pub(super) fn abandon(self) {
        if let Sink::Thread { tx, writer, .. } = self.0 {
            drop(tx);
            if let Some(w) = writer {
                let _ = w.join();
            }
        }
    }

    /// Whether the far end has as many frames waiting as it should, and the
    /// next had better wait. Only a writer thread ever falls behind: the
    /// other sinks are done with a frame by the time `push` returns.
    pub(super) fn busy(&self) -> bool {
        match &self.0 {
            Sink::Thread { queued, .. } => queued.load(Ordering::Relaxed) >= WRITER_QUEUE,
            _ => false,
        }
    }

    pub(super) fn push(&mut self, rgb: Vec<u8>, size: (usize, usize)) -> Result<(), String> {
        match &mut self.0 {
            Sink::Thread { tx, queued, .. } => match tx {
                Some(tx) => {
                    queued.fetch_add(1, Ordering::Relaxed);
                    tx.send(Msg::Frame(rgb, size))
                        .map_err(|_| "the movie writer stopped".to_string())
                }
                None => Err("the movie has already been finished".into()),
            },
            Sink::Memory(m) => match m.as_mut() {
                Some(m) => m.push(&rgb, size),
                None => Err("the movie has already been finished".into()),
            },
            #[cfg(test)]
            Sink::Test(tx, n) => {
                *n += 1;
                tx.send(rgb)
                    .map_err(|_| "the test stopped listening".to_string())
            }
        }
    }

    /// Every frame is in: finish the movie, wherever it is going.
    pub(super) fn finish(self, mut dest: MovieTarget) -> Saving {
        let done = match self.0 {
            Sink::Thread { tx, done, .. } => {
                if let Some(tx) = tx {
                    let _ = tx.send(Msg::Finish);
                }
                Done::Thread(done)
            }
            Sink::Memory(m) => Done::Ready(Some(match m {
                Some(m) => {
                    let n = m.frames;
                    m.finish()
                        .and_then(|cursor| deliver(cursor.into_inner(), &mut dest).map(|()| n))
                }
                None => Err("the movie has already been finished".into()),
            })),
            #[cfg(test)]
            Sink::Test(_, n) => Done::Ready(Some(Ok(n))),
        };
        Saving { dest, done }
    }
}

/// Hand a movie built in memory to where it is going: the browser's downloads,
/// in practice, since a file is written by its thread as the frames come.
fn deliver(bytes: Vec<u8>, dest: &mut MovieTarget) -> Result<(), String> {
    match dest {
        MovieTarget::Save(Destination::File(p)) => {
            std::fs::write(p, bytes).map_err(|e| e.to_string())
        }
        MovieTarget::Save(Destination::Download(name)) => {
            Current::download(&bytes, name, "image/tiff")
        }
        #[cfg(target_arch = "wasm32")]
        MovieTarget::NewWindow { bytes: out, .. } => {
            *out = bytes;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        MovieTarget::NewWindow { .. } => {
            Err("the desktop animation writer requires a scratch document".into())
        }
    }
}

// ----------------------------------------------------------- the app's half

impl super::ViewerApp {
    /// Whether the plugin at `index` has an animation running — what its
    /// dialog's Play/Stop button reads.
    pub(super) fn animating_for(&self, index: usize) -> bool {
        self.animation
            .running
            .as_ref()
            .is_some_and(|a| a.plugin == index)
    }

    /// Carry out an animation the plugin at `plugin` (called `name`) returned.
    pub(super) fn start_animation(&mut self, plugin: usize, name: &str, animation: Animation) {
        let Some(stack) = self.core.document() else {
            self.say("Open an image first".into());
            return;
        };
        // The plugin checks this too, but the rule is the host's: the 3D view
        // is what it is, and a plugin built against another idea of it should
        // hear why nothing happened.
        if !self.core.can_show_volume() {
            self.say(format!(
                "{name}: this stack has no 3D view to animate — it needs at least two planes"
            ));
            return;
        }
        // Playing needs nothing the writer has; a second recording would
        // need the slot the first one's file is still being finished in.
        if self.animation.saving.is_some() && !matches!(animation.output, AnimationOutput::Play) {
            self.say(format!("{name}: the last animation is still being written"));
            return;
        }
        let fps = animation.fps;
        let stem = stack
            .path()
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy();
        let recording = match &animation.output {
            AnimationOutput::Play => None,
            AnimationOutput::SaveTiff { path } => {
                match destination(path, &stem) {
                    Some(dest) => {
                        let sink = FrameSink::for_destination(&dest, fps);
                        Some((MovieTarget::Save(dest), sink))
                    }
                    // The user closed the save dialog: they changed their mind,
                    // which is not a failure and not worth more than a word.
                    None => {
                        self.say(format!("{name}: not saved"));
                        return;
                    }
                }
            }
            AnimationOutput::NewWindow => {
                match MovieTarget::new_window(&stem, stack.original().as_deref(), fps) {
                    Ok(recording) => Some(recording),
                    Err(why) => {
                        self.say(why);
                        return;
                    }
                }
            }
            other => {
                self.say(format!(
                    "{name}: asked for its animation to go somewhere this version of \
                     FastTIFF does not know ({other:?})"
                ));
                return;
            }
        };
        // One view, one motion: whatever was running gives way, and puts the
        // view back first so the new one starts from what the user set up.
        if let Some(previous) = self.animation.running.take() {
            self.end_animation(previous, Ended::Replaced);
        }
        let saving = recording.is_some();
        self.core.view_mode = fast_tiff_viewer::ViewMode::Volume;
        // As the 2D/3D switch does: a movie stops in 3D unless the stack has a
        // time axis of its own. A recording stops it either way — one turn of
        // a volume that is changing underneath it is not one turn.
        if saving || !self.core.is_4d() {
            self.core.playback.stop();
        }
        self.animation.running = Some(Running::new(
            plugin,
            animation,
            &self.core.volume.cam,
            self.core.volume_identity(),
            recording,
        ));
        if saving {
            self.say(format!("{name}: recording…"));
        }
        self.requery_dialog_of(plugin);
    }

    /// The plugin at `plugin` asked to stop. Only its own animation: another
    /// plugin's is not its to stop.
    pub(super) fn stop_animation_of(&mut self, plugin: usize) {
        if self.animating_for(plugin) {
            let run = self.animation.running.take().expect("checked above");
            self.end_animation(run, Ended::Asked);
        }
    }

    /// Put the view back as it was, and say why a recording did not finish.
    fn end_animation(&mut self, run: Running, why: Ended) {
        self.sync_inputs.volume.pose = None;
        if run.recording.is_some() {
            // Dropping the recording drops its sink, and the writer removes
            // whatever part of the file it had written.
            self.say(why.recording_message());
        }
        self.requery_dialog_of(run.plugin);
    }

    #[cfg(target_arch = "wasm32")]
    fn open_animation_tab(&mut self) {
        let Some((name, bytes)) = &self.animation.pending_tab else {
            return;
        };
        match crate::web_open::open_bytes_in_new_tab(bytes, name) {
            Ok(()) => {
                self.animation.pending_tab = None;
                self.report_done("Opened the animation in a new tab".into());
            }
            Err(why) => self.say(format!("Could not open the animation: {why}")),
        }
    }

    /// One frame of the animation, if one is running: decide the pose, ask for
    /// a capture, notice the user taking the view back. Called before the 3D
    /// view is drawn, so the pose it sets is the one this frame shows.
    pub(super) fn tick_animation(&mut self, ctx: &egui::Context) {
        // Rendering finishes well after the original click. Browsers that require a
        // fresh user gesture can open the completed movie without rendering it again.
        #[cfg(target_arch = "wasm32")]
        if let Some((name, _)) = &self.animation.pending_tab {
            let mut keep = true;
            let mut open = false;
            egui::Window::new("Rendered animation")
                .open(&mut keep)
                .show(ctx, |ui| {
                    ui.label(name);
                    open = ui.button("Open animation in new tab").clicked();
                });
            if open {
                self.open_animation_tab();
            } else if !keep {
                self.animation.pending_tab = None;
            }
        }
        // A save whose frames are all in, finishing.
        if let Some(saving) = self.animation.saving.as_mut() {
            match saving.poll() {
                Some(result) => {
                    let target = self.animation.saving.take().expect("finishing").dest;
                    match result {
                        Err(why) => self.say(format!("Could not finish the animation: {why}")),
                        Ok(n) => match target {
                            MovieTarget::Save(dest) => self.report_done(format!(
                                "Saved a {n}-frame animation: {}",
                                dest.name()
                            )),
                            #[cfg(not(target_arch = "wasm32"))]
                            MovieTarget::NewWindow { name, mut scratch } => match scratch
                                .open_in_new_window()
                            {
                                Ok(()) => self.report_done(format!(
                                    "Opened {name} in a new window ({n} frames)"
                                )),
                                Err(e) => self.say(format!("Could not open the animation: {e}")),
                            },
                            #[cfg(target_arch = "wasm32")]
                            MovieTarget::NewWindow { name, bytes } => {
                                self.animation.pending_tab = Some((name, bytes));
                                self.open_animation_tab();
                            }
                        },
                    }
                }
                None => ctx.request_repaint_after(std::time::Duration::from_millis(100)),
            }
        }
        // An off-screen render that came back, or could not be made. Collected
        // whether or not a recording still wants it, so one that ended while
        // its last frame was on the way does not hold up the next.
        let (shot, max_side) = {
            let mut shot = self.animation.capture.failed.take().map(Err);
            let mut max_side = MOVIE_MAX_SIDE;
            if let Some(Ok(mut resources)) = self.render.as_ref().map(|r| r.lock()) {
                if self.animation.capture.in_flight && shot.is_none() {
                    shot = resources.take_volume_capture();
                }
                max_side = max_side.min(resources.max_2d_texture_size());
            }
            if shot.is_some() {
                self.animation.capture.in_flight = false;
            }
            (shot, max_side)
        };

        let pressed = std::mem::take(&mut self.volume_ui.pressed);
        let Some(run) = self.animation.running.as_mut() else {
            return;
        };
        let ready = self.core.volume_built()
            && !self.core.volume_building()
            && self.volume_ui.rect.is_some();
        let ppp = ctx.pixels_per_point();
        let movie = match (self.volume_ui.rect, self.core.document()) {
            (Some(rect), Some(stack)) => {
                let (w, h) = stack.dimensions().unwrap_or((1, 1));
                // At window resolution the movie is the view's own size,
                // which is what `movie_size` makes of no detail to keep.
                let window = run
                    .recording
                    .as_ref()
                    .is_some_and(|r| r.resolution == MovieResolution::Window);
                let detail = if window {
                    0.0
                } else {
                    let pose = self.sync_inputs.volume.pose.as_ref();
                    self.core
                        .volume
                        .detail_height((w, h, stack.volume_depth()), pose)
                };
                movie_size((rect.width() * ppp, rect.height() * ppp), detail, max_side)
            }
            _ => None,
        };
        let frame = Frame {
            now: ctx.input(|i| i.time),
            in_volume: self.core.view_mode == fast_tiff_viewer::ViewMode::Volume,
            generation: self.core.volume_identity(),
            camera: &self.core.volume.cam,
            pressed,
            ready,
            failed: self.core.volume_failed(),
            movie_size: movie,
            capture_busy: self.animation.capture.in_flight,
            shot,
        };
        match run.step(frame) {
            Step::Show {
                pose,
                capture,
                repaint_after,
            } => {
                self.sync_inputs.volume.pose = Some(pose);
                // Rendered once this frame's pose has reached the GPU: see
                // `capture_animation_frame`.
                self.animation.capture.request = capture;
                if let Some(rec) = &run.recording {
                    let size = rec
                        .size
                        .map(|(w, h)| format!(", {w} x {h}"))
                        .unwrap_or_default();
                    let message = format!(
                        "Recording animation: {} of {} frames{size}",
                        rec.done,
                        run.total()
                    );
                    self.say(message);
                }
                if repaint_after > 0.0 {
                    ctx.request_repaint_after(std::time::Duration::from_secs_f64(repaint_after));
                } else {
                    ctx.request_repaint();
                }
            }
            Step::End(why) => {
                let run = self.animation.running.take().expect("running");
                self.end_animation(run, why);
            }
            Step::Recorded => {
                let run = self.animation.running.take().expect("running");
                self.sync_inputs.volume.pose = None;
                let rec = run.recording.expect("a recording");
                self.say("Finishing animation…".into());
                self.animation.saving = Some(rec.frames.finish(rec.dest));
                self.requery_dialog_of(run.plugin);
                ctx.request_repaint();
            }
        }
    }
}

/// The app's animation state: what is running, what is being written, and the
/// off-screen render between the two.
///
/// Not reset when a document lands: an animation is of the 3D view rather than
/// of a file, and ends by its own rules (see [`Ended`]).
#[derive(Default)]
pub(super) struct Animations {
    /// A plugin's animation of the 3D view, playing or being recorded.
    pub(super) running: Option<Running>,
    /// A recorded animation whose frames are all in, being written.
    pub(super) saving: Option<Saving>,
    #[cfg(target_arch = "wasm32")]
    pending_tab: Option<(String, Vec<u8>)>,
    /// The off-screen render of a pose a recording asked for.
    pub(super) capture: VolumeCapture,
}

/// The off-screen render a recording has asked for, and the one it is
/// waiting on.
#[derive(Default)]
pub(super) struct VolumeCapture {
    /// The size to render this frame's pose at, once the GPU has it.
    request: Option<(u32, u32)>,
    /// A render has been asked for and has not come back.
    in_flight: bool,
    /// Why the last render could not even be asked for, to hand to the
    /// recording on the next frame like any other answer.
    failed: Option<String>,
}

impl super::ViewerApp {
    /// Render the pose a recording asked for, off screen. Called with the
    /// renderer just brought up to date with this frame, so the pose rendered
    /// is the one the view shows.
    pub(super) fn capture_animation_frame(&mut self, resources: &mut impl VolumeRenderer) {
        let Some((w, h)) = self.animation.capture.request.take() else {
            return;
        };
        match resources.capture_volume(w, h) {
            Ok(()) => self.animation.capture.in_flight = true,
            Err(why) => self.animation.capture.failed = Some(why),
        }
    }
}

/// Where a recorded animation goes: where the plugin said, or where the user
/// says when asked — or, in a browser, which cannot be asked for a place, a
/// download under a name (see `Target::place`). `None` when the user would not
/// say.
fn destination(path: &str, stem: &str) -> Option<Destination> {
    match TARGET.place(path, format!("{stem}-animation.tif")) {
        Placement::At(dest) => Some(dest),
        Placement::Ask(name) => {
            let tiff = [fasttiff_plugin_api::FileType::new("TIFF", &["tif", "tiff"])];
            Current::ask_path(Purpose::Save, Some(&name), None, &tiff).map(Destination::File)
        }
    }
}

#[cfg(test)]
#[path = "animation_tests.rs"]
mod tests;
