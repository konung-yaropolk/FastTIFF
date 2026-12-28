//! A [`ViewerApp`] with no window and no GPU, run a whole frame at a time.
//!
//! What eframe does for a real window, done by hand: a [`egui::RawInput`] per
//! frame — the window's size and scale, the monitor it is on, the pointer and
//! the keys, files dropped on it — and the app's [`eframe::App`] methods called
//! inside [`egui::Context::run_ui`] in the order eframe calls them (its
//! `EpiIntegration::update`, and the web runner's twin of it), with the empty
//! [`eframe::Frame`] eframe has for testing an app (`Frame::_new_kittest`,
//! hidden from its docs; `egui_kittest` is built on it). What the app asks of
//! its window comes back as viewport commands, and the window does with a
//! resize what a real one does: the next frame is laid out at the new size,
//! or at the one the window manager allows ([`Manager`]).
//!
//! No GPU. The app is built without a renderer ([`ViewerApp::render`] is
//! `None`), so a frame is decided and laid out as in a real run and only the
//! sync that would bring a device up to date with it is left out; what the
//! frame decided for the sync is in `sync_inputs`. That is the viewer core's
//! own split — it is a CPU-side model with or without a backend — rather than
//! a stand-in GPU. A test of what the frame shows of what the sync finds (a
//! volume built, a note about it) asks for one ([`Headless::with_gpu`]): a
//! device that takes whatever it is sent and holds none of it, synced at the
//! end of every frame as the app syncs its own.
//!
//! The host's decisions follow a [`Target`], so the browser's are run here
//! too. What the host *does* is still this build's [`Current`], the desktop's
//! on a test machine. A browser run reports its window maximized, which is how
//! the desktop's window sizing is told that the size is not its own to set —
//! as a browser canvas's is the page's.
//!
//! Pop-ups are embedded, on either target. eframe gives a desktop pop-up a
//! viewport of its own (`set_embed_viewports(false)`, with a renderer for
//! immediate viewports); here the context keeps egui's default and has no such
//! renderer, so `dialog`'s window of its own falls back to an `egui::Window`
//! in the root viewport, where its texts and clicks are found. What a pop-up
//! shows and does is the same either way; how the desktop sizes, focuses and
//! closes its window is not tested here.

use super::*;
use egui::{Event, Key, Modifiers, PointerButton, Pos2, Rect, Vec2, ViewportCommand, ViewportId};
use fast_tiff_viewer::scivis_render::budget::GpuLedger;
use fast_tiff_viewer::scivis_render::pack::PackedVolume;
use fast_tiff_viewer::scivis_render::{
    ChannelUniform, VolumeCaps, VolumeImage, VolumeParams, VolumeUploadError,
};
use fast_tiff_viewer::{ChannelKind, ImageRenderer, Lut, VolumeInterp, VolumeRenderer};
use std::sync::Arc;

/// The frame time: a 60 Hz display. Also the `predicted_dt` every frame is
/// given, which egui takes off each delay a frame asks for its next one after
/// ([`Headless::repaint_after`]).
pub(super) const DT: f64 = 1.0 / 60.0;

/// The monitor every window here is on, in points.
const MONITOR: Vec2 = Vec2::new(1920.0, 1080.0);

/// Where the window's inside sits on the monitor, and the frame around it.
const INNER_AT: Pos2 = Pos2::new(100.0, 80.0);
const TITLE_BAR: f32 = 30.0;

/// How long a test waits for a load on another thread to land.
const PATIENCE: std::time::Duration = std::time::Duration::from_secs(20);

/// Ctrl held, as egui-winit reports it on Windows and Linux: `command` is
/// set with `ctrl` there, which is what a chord written for Cmd/Ctrl
/// (`Modifiers::COMMAND`) is matched against. eframe's web runner reports
/// Ctrl so on every platform.
pub(super) const CTRL: Modifiers = Modifiers {
    ctrl: true,
    command: true,
    ..Modifiers::NONE
};

/// Cmd held on a Mac, as egui-winit reports it there (`mac_cmd`, and
/// `command`, which is Cmd's on a Mac), and as eframe's web runner reports
/// the Meta key.
pub(super) const MAC_CMD: Modifiers = Modifiers {
    mac_cmd: true,
    command: true,
    ..Modifiers::NONE
};

/// Ctrl held on a Mac, as egui-winit reports it there: `ctrl` alone.
pub(super) const MAC_CTRL: Modifiers = Modifiers::CTRL;

/// What the window manager does with a size the app asks its window for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Manager {
    /// Gives the window that size, by the next frame.
    Obliging,
    /// Leaves the window the size it is, as a tiling manager does.
    Refusing,
    /// Gives it that size up to this one on each axis, as a window that
    /// would run off its monitor is stopped short.
    AtMost(Vec2),
}

/// A window, its app, and what the last frame put out.
pub(super) struct Headless {
    pub(super) app: ViewerApp,
    pub(super) ctx: egui::Context,
    frame: eframe::Frame,
    /// The window's inside, in points: what the next frame is laid out in.
    size: Vec2,
    pixels_per_point: f32,
    /// The window manager has the window's size: maximized.
    maximized: bool,
    /// What becomes of a size the app asks for.
    pub(super) manager: Manager,
    /// The frontend clock (`RawInput::time`), seconds.
    time: f64,
    modifiers: Modifiers,
    /// What the next frame takes in.
    events: Vec<Event>,
    dropped: Vec<egui::DroppedFile>,
    /// What the last frame put out.
    pub(super) output: egui::FullOutput,
    /// Every command the app sent its window, oldest first.
    pub(super) sent: Vec<ViewportCommand>,
    /// The device the core is synced with after each frame, if any.
    gpu: Option<StandInGpu>,
}

impl Headless {
    /// An empty window of 800 x 600 points at one pixel per point, following
    /// `target`'s decisions and offering the built-in plugins.
    pub(super) fn new(target: Target) -> Self {
        Self::with_plugins(target, fasttiff_builtin_plugins::register)
    }

    /// The same, offering what `builtins` registers instead: a test's own
    /// plugin beside the built-ins, or in place of them.
    pub(super) fn with_plugins(
        target: Target,
        builtins: impl FnOnce(&mut fast_tiff_viewer::plugins::Registry),
    ) -> Self {
        // A worker wakes the interface through one process-wide context
        // (`UI`), recorded by the first frame drawn. A test process draws
        // many windows at once, on threads of their own, and a job in one of
        // them must not ask for another's frames: so the context woken is one
        // that no test draws, and is set before any of them can be recorded.
        let _ = UI.set(egui::Context::default());
        let ctx = egui::Context::default();
        // As both hosts do before the first frame.
        install_chrome(&ctx);
        Headless {
            app: ViewerApp::assemble(
                None,
                target,
                fast_tiff_viewer::plugins::Registry::new(builtins),
            ),
            ctx,
            frame: eframe::Frame::_new_kittest(),
            size: Vec2::new(800.0, 600.0),
            pixels_per_point: 1.0,
            maximized: target.is_web(),
            manager: Manager::Obliging,
            time: 0.0,
            modifiers: Modifiers::NONE,
            events: Vec::new(),
            dropped: Vec::new(),
            output: egui::FullOutput::default(),
            sent: Vec::new(),
            gpu: None,
        }
    }

    /// Sync the core at the end of every frame, as the app does with its
    /// renderer, with a device that stores volumes as `caps` says and reports
    /// `free` bytes of memory free (see [`StandInGpu`]).
    pub(super) fn with_gpu(mut self, caps: VolumeCaps, free: Option<u64>) -> Self {
        self.gpu = Some(StandInGpu {
            caps,
            free,
            ledger: Arc::default(),
        });
        self
    }

    /// The window `size` points across, `pixels_per_point` device pixels to a
    /// point.
    pub(super) fn sized(mut self, size: Vec2, pixels_per_point: f32) -> Self {
        self.size = size;
        self.pixels_per_point = pixels_per_point;
        self
    }

    /// Maximized (`true`): its size is the window manager's, not the app's.
    pub(super) fn maximized(mut self, maximized: bool) -> Self {
        self.maximized = maximized;
        self
    }

    /// The window's inside, in points.
    pub(super) fn size(&self) -> Vec2 {
        self.size
    }

    /// Open `opened` as a host opens the file it was started with.
    pub(super) fn open(&mut self, opened: Opened) {
        self.app.apply_opened(opened);
    }

    /// Open `bytes` as a file called `name`, and run frames until it is on
    /// show.
    pub(super) fn open_bytes(&mut self, bytes: Vec<u8>, name: &str) {
        self.open(Opened::Bytes(bytes.into(), name.to_string()));
        let before = self.app.document_generation();
        self.run_until("the file to land", |app| {
            app.document_generation() != before
        });
        assert!(
            self.app.core.document().is_some(),
            "{name} did not open: {:?}",
            self.app.core.notices().collect::<Vec<_>>()
        );
    }

    // ------------------------------------------------------------- frames

    /// Run one frame: take in what was queued, lay the window out, and do
    /// with its commands what a window would.
    pub(super) fn frame(&mut self) {
        self.time += DT;
        let mut raw = self.raw_input();
        let Headless {
            app, ctx, frame, ..
        } = self;
        eframe::App::raw_input_hook(app, ctx, &mut raw);
        let output = ctx.run_ui(raw, |ui| {
            eframe::App::logic(app, ui.ctx(), frame);
            #[allow(deprecated)]
            eframe::App::update(app, ui.ctx(), frame);
            eframe::App::ui(app, ui, frame);
        });
        if let Some(root) = output.viewport_output.get(&ViewportId::ROOT) {
            for command in &root.commands {
                if let ViewportCommand::InnerSize(size) = command {
                    self.size = match self.manager {
                        Manager::Obliging => *size,
                        Manager::Refusing => self.size,
                        Manager::AtMost(largest) => size.min(largest),
                    };
                }
                self.sent.push(command.clone());
            }
        }
        self.output = output;
        // Last in the frame, as the app's own sync is.
        if let Some(gpu) = &mut self.gpu {
            if self.app.core.sync(gpu, &self.app.sync_inputs).needs_repaint {
                self.ctx.request_repaint();
            }
        }
    }

    /// Run `n` frames.
    pub(super) fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame();
        }
    }

    /// Run frames until `done` says so, waiting on work running on other
    /// threads (a load, a plugin) between them.
    pub(super) fn run_until(&mut self, what: &str, mut done: impl FnMut(&ViewerApp) -> bool) {
        let start = std::time::Instant::now();
        loop {
            self.frame();
            if done(&self.app) {
                return;
            }
            assert!(start.elapsed() < PATIENCE, "gave up waiting for {what}");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Run frames until the window stops asking for them, as an idle one
    /// does, and say how many that took; panics, saying what asked, if it
    /// never does.
    pub(super) fn settle(&mut self) -> usize {
        for frames in 1..=30 {
            self.frame();
            if self.repaint_after() == std::time::Duration::MAX {
                return frames;
            }
        }
        // What asked, on the frame before this one.
        self.frame();
        panic!(
            "the window kept asking for frames: {:?}",
            self.ctx.repaint_causes()
        );
    }

    /// How soon the last frame asked for the next: `Duration::MAX` for not at
    /// all, until something happens. As eframe is told it, the soonest delay
    /// asked for less the frame time ([`DT`]), so that the frame drawn then
    /// is ready when it is due.
    pub(super) fn repaint_after(&self) -> std::time::Duration {
        self.output
            .viewport_output
            .get(&ViewportId::ROOT)
            .map_or(std::time::Duration::MAX, |root| root.repaint_delay)
    }

    fn raw_input(&mut self) -> egui::RawInput {
        let inner = Rect::from_min_size(INNER_AT, self.size);
        let outer = Rect::from_min_max(inner.min - Vec2::new(0.0, TITLE_BAR), inner.max);
        let mut raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)),
            time: Some(self.time),
            predicted_dt: DT as f32,
            modifiers: self.modifiers,
            events: std::mem::take(&mut self.events),
            dropped_files: std::mem::take(&mut self.dropped),
            focused: true,
            ..Default::default()
        };
        let root = raw.viewports.entry(ViewportId::ROOT).or_default();
        root.native_pixels_per_point = Some(self.pixels_per_point);
        root.monitor_size = Some(MONITOR);
        root.inner_rect = Some(inner);
        root.outer_rect = Some(outer);
        root.maximized = Some(self.maximized);
        root.fullscreen = Some(false);
        root.focused = Some(true);
        raw
    }

    // -------------------------------------------------------------- input

    /// Drop the file at `path` on the window.
    pub(super) fn drop_file(&mut self, path: &std::path::Path) {
        self.dropped.push(egui::DroppedFile {
            path: Some(path.to_path_buf()),
            name: path.display().to_string(),
            ..Default::default()
        });
    }

    /// Move the pointer to `at` (one frame).
    pub(super) fn hover(&mut self, at: Pos2) {
        self.events.push(Event::PointerMoved(at));
        self.frame();
    }

    /// Click `button` at `at`: pressed on one frame, released on the next,
    /// which is the frame the click is seen on.
    pub(super) fn click_with(&mut self, button: PointerButton, at: Pos2) {
        self.events.push(Event::PointerMoved(at));
        self.events.push(self.button(button, at, true));
        self.frame();
        self.events.push(self.button(button, at, false));
        self.frame();
    }

    /// Click the primary button at `at`.
    pub(super) fn click(&mut self, at: Pos2) {
        self.click_with(PointerButton::Primary, at);
    }

    /// Click the middle of the text `text` where the last frame drew it.
    pub(super) fn click_text(&mut self, text: &str) {
        let at = self.text_rect(text).center();
        self.click(at);
    }

    /// Drag with `button` from `from` to `to`, over `steps` frames of
    /// movement between the press and the release.
    pub(super) fn drag_with(&mut self, button: PointerButton, from: Pos2, to: Pos2, steps: usize) {
        self.events.push(Event::PointerMoved(from));
        self.events.push(self.button(button, from, true));
        self.frame();
        for i in 1..=steps {
            let at = from + (to - from) * (i as f32 / steps as f32);
            self.events.push(Event::PointerMoved(at));
            self.frame();
        }
        self.events.push(self.button(button, to, false));
        self.frame();
    }

    /// Drag with the primary button.
    pub(super) fn drag(&mut self, from: Pos2, to: Pos2) {
        self.drag_with(PointerButton::Primary, from, to, 5);
    }

    /// Press `key` with `modifiers` held: down on one frame, up on the next.
    pub(super) fn key(&mut self, key: Key, modifiers: Modifiers) {
        self.modifiers = modifiers;
        self.events.push(self.key_event(key, true));
        self.frame();
        self.events.push(self.key_event(key, false));
        self.modifiers = Modifiers::NONE;
        self.frame();
    }

    /// Turn the mouse wheel by `notches` over `at`, positive away from the
    /// user (egui's up), in one frame.
    pub(super) fn wheel(&mut self, at: Pos2, notches: f32) {
        self.wheel_with(at, notches, Modifiers::NONE);
    }

    /// Turn the mouse wheel with `modifiers` held, in one frame, and let go
    /// of them after it.
    pub(super) fn wheel_with(&mut self, at: Pos2, notches: f32, modifiers: Modifiers) {
        self.modifiers = modifiers;
        self.events.push(Event::PointerMoved(at));
        self.events.push(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: Vec2::new(0.0, notches),
            phase: egui::TouchPhase::Move,
            modifiers: self.modifiers,
        });
        self.frame();
        self.modifiers = Modifiers::NONE;
    }

    fn button(&self, button: PointerButton, pos: Pos2, pressed: bool) -> Event {
        Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers: self.modifiers,
        }
    }

    fn key_event(&self, key: Key, pressed: bool) -> Event {
        Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: self.modifiers,
        }
    }

    // ----------------------------------------------------- what was drawn

    /// Every piece of text the last frame drew, and where.
    pub(super) fn texts(&self) -> Vec<(String, Rect)> {
        let mut out = Vec::new();
        for clipped in &self.output.shapes {
            walk(&clipped.shape, &mut |shape| {
                if let egui::Shape::Text(text) = shape {
                    out.push((
                        text.galley.text().to_string(),
                        text.galley.rect.translate(text.pos.to_vec2()),
                    ));
                }
            });
        }
        out
    }

    /// Answer the next file dialog the app shows with `path`, as a user
    /// choosing it there would. Without an answer a dialog is cancelled: none
    /// is ever shown under test.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn answer_file_dialog(&mut self, path: std::path::PathBuf) {
        super::platform::answer_next_ask(path);
    }

    /// Whether the last frame drew text containing `text`.
    pub(super) fn shows(&self, text: &str) -> bool {
        self.texts().iter().any(|(t, _)| t.contains(text))
    }

    /// Whether the last frame drew `text` as a piece of text of its own.
    pub(super) fn drew(&self, text: &str) -> bool {
        self.texts().iter().any(|(t, _)| t == text)
    }

    /// Where the last frame drew the text `text`, exactly; panics if it did
    /// not.
    pub(super) fn text_rect(&self, text: &str) -> Rect {
        self.texts()
            .into_iter()
            .find_map(|(t, rect)| (t == text).then_some(rect))
            .unwrap_or_else(|| panic!("no {text:?} on screen: {:?}", self.texts()))
    }

    /// The filled triangles the last frame drew — the bottom bar's painted
    /// icons among them — as their three corners, in the order drawn.
    pub(super) fn triangles(&self) -> Vec<[Pos2; 3]> {
        let mut out = Vec::new();
        for clipped in &self.output.shapes {
            walk(&clipped.shape, &mut |shape| {
                if let egui::Shape::Path(path) = shape {
                    if let [a, b, c] = path.points[..] {
                        out.push([a, b, c]);
                    }
                }
            });
        }
        out
    }

    /// The titles the app gave its window, oldest first.
    pub(super) fn titles(&self) -> Vec<&str> {
        self.sent
            .iter()
            .filter_map(|c| match c {
                ViewportCommand::Title(t) => Some(t.as_str()),
                _ => None,
            })
            .collect()
    }

    /// The sizes the app asked its window to take, oldest first.
    pub(super) fn resizes(&self) -> Vec<Vec2> {
        self.sent
            .iter()
            .filter_map(|c| match c {
                ViewportCommand::InnerSize(size) => Some(*size),
                _ => None,
            })
            .collect()
    }
}

/// A GPU for the core's sync that takes whatever it is sent and holds none
/// of it: every texture fits, every upload succeeds, and nothing is drawn,
/// or leased. What it says of itself — how it stores a volume, how much
/// memory is free — is the test's to choose, which is what the sync plans
/// by.
pub(super) struct StandInGpu {
    caps: VolumeCaps,
    free: Option<u64>,
    ledger: Arc<GpuLedger>,
}

impl ImageRenderer for StandInGpu {
    fn max_2d_texture_size(&self) -> u32 {
        16384
    }
    fn ensure_size(&mut self, _: u32, _: u32, _: &[ChannelKind]) {}
    fn upload_channel_u8(&mut self, _: usize, _: u32, _: u32, _: &[u8]) {}
    fn upload_channel_u16(&mut self, _: usize, _: u32, _: u32, _: &[u16]) {}
    fn upload_channel_f32(&mut self, _: usize, _: u32, _: u32, _: &[f32]) {}
    fn upload_lut(&mut self, _: usize, _: &Lut) {}
    fn set_params(&mut self, _: &[ChannelUniform], _: u32, _: [f32; 2], _: [f32; 2]) {}
    fn gpu_ledger(&self) -> &Arc<GpuLedger> {
        &self.ledger
    }
    fn gpu_headroom(&self) -> Option<u64> {
        self.free
    }
}

impl VolumeRenderer for StandInGpu {
    fn volume_caps(&self) -> VolumeCaps {
        self.caps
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
        Err("a stand-in GPU draws nothing".into())
    }
    fn take_volume_capture(&mut self) -> Option<Result<VolumeImage, String>> {
        None
    }
}

/// Call `f` on `shape` and on every shape inside it.
fn walk(shape: &egui::Shape, f: &mut impl FnMut(&egui::Shape)) {
    match shape {
        egui::Shape::Vec(shapes) => {
            for shape in shapes {
                walk(shape, f);
            }
        }
        shape => f(shape),
    }
}

/// A `frames`-frame 8-bit stack `w` x `h`, each frame a flat grey of its own,
/// as TIFF bytes.
pub(super) fn stack(w: u32, h: u32, frames: u8) -> Vec<u8> {
    use fast_tiff_lib::{SampleType, TiffWriter, WriterOptions};
    let opts = WriterOptions::new(w, h, SampleType::U8);
    let mut writer = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    for f in 0..frames {
        writer
            .write_frame_u8(&vec![f.wrapping_mul(40); (w * h) as usize])
            .unwrap();
    }
    writer.finish().unwrap().into_inner()
}

/// A `frames`-IFD 8-bit palette (indexed) stack `w` x `h` whose ImageJ
/// header says it has `channels` channels, as TIFF bytes: every IFD points at
/// the same grey-ramp ColorMap, header and pixels. Built by hand, since the
/// writer has no palette mode.
pub(super) fn palette_stack(w: u32, h: u32, frames: u32, channels: u32) -> Vec<u8> {
    let header = format!(
        "ImageJ=1.54p\nimages={frames}\nchannels={channels}\nframes={}\nhyperstack=true\n\0",
        frames / channels
    );
    const ENTRIES: u16 = 11;
    let ifd_len = 2 + u32::from(ENTRIES) * 12 + 4;
    let color_map = 8 + frames * ifd_len;
    let description = color_map + 768 * 2;
    let pixels = description + header.len() as u32;
    let mut out = b"II\x2a\0\x08\0\0\0".to_vec();
    for f in 0..frames {
        out.extend_from_slice(&ENTRIES.to_le_bytes());
        // Tag, type (3 SHORT, 4 LONG, 2 ASCII), count, value or offset. A
        // SHORT sits in the low half of the value field.
        for (tag, ty, count, value) in [
            (256u16, 3u16, 1u32, w),
            (257, 3, 1, h),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 3), // palette
            (270, 2, header.len() as u32, description),
            (273, 4, 1, pixels),
            (277, 3, 1, 1),
            (278, 3, 1, h),
            (279, 4, 1, w * h),
            (320, 3, 768, color_map),
        ] {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        let next = if f + 1 < frames {
            8 + (f + 1) * ifd_len
        } else {
            0
        };
        out.extend_from_slice(&next.to_le_bytes());
    }
    // All reds, then greens, then blues, 16 bits an entry.
    for _ in 0..3 {
        for i in 0..256u16 {
            out.extend_from_slice(&(i << 8).to_le_bytes());
        }
    }
    out.extend_from_slice(header.as_bytes());
    out.extend((0..w * h).map(|i| i as u8));
    out
}

/// A file in the temporary directory, named for this process, removed again
/// (best effort: a document may still have it mapped) when dropped.
pub(super) struct TempFile(std::path::PathBuf);

impl TempFile {
    pub(super) fn new(name: &str, bytes: &[u8]) -> Self {
        let path =
            std::env::temp_dir().join(format!("fasttiff-headless-{}-{name}", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        TempFile(path)
    }

    pub(super) fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
