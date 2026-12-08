#![windows_subsystem = "windows"]

// The Windows 7 COM import redirection. It lives in the binary crate rather
// than the library on purpose: a linker always links every object file it is
// given, but pulls a member out of a *library* only when a symbol is still
// undefined — and this works by defining an import symbol before the
// compiler-generated import library can supply it.
#[cfg(windows)]
mod win7_compat;

// Turning a silent exit into a sentence. See the module docs — on Windows this
// process has no stderr at all, so without it a failed start says nothing.
#[cfg(windows)]
mod fatal;

// A wgpu build cannot start on Windows 7: its backends are Direct3D 12 and
// Vulkan, and that system has neither. Caught here rather than left to fail on
// the user's machine, where the failure is a process that exits instantly and
// explains nothing.
#[cfg(all(win7, feature = "renderer-wgpu", not(feature = "renderer-glow")))]
compile_error!(
    "the Windows 7 target needs the OpenGL backend: build it with \
     `--no-default-features --features renderer-glow`. The default wgpu backend \
     uses Direct3D 12 or Vulkan, and Windows 7 has neither, so such a build \
     finds no adapter and exits at startup without printing anything."
);

// The UI lives in the library half of this crate so the web build can reuse
// it; see `src/lib.rs`. This file is only the native host.
#[cfg(target_os = "macos")]
use fasttiff::macos_open;
use fasttiff::process;
use fasttiff::{app, render};

/// The PNG baked into the binary for the application icon.
///
/// Bigger on macOS because that is the one platform where this image is drawn at
/// size: it becomes the Dock icon (see [`window_icon`]), which is rendered far
/// larger than any title bar or task switcher asks for. Everywhere else the OS
/// only ever scales it down.
#[cfg(target_os = "macos")]
const ICON_PNG: &[u8] = include_bytes!("../icon/icon512.png");
#[cfg(not(target_os = "macos"))]
const ICON_PNG: &[u8] = include_bytes!("../icon/icon256.png");

/// Decode [`ICON_PNG`] into the RGBA image `ViewportBuilder::with_icon` wants.
///
/// Baked into the binary, so it needs no icon file at runtime; the OS scales it
/// for each context (title bar, taskbar, alt-tab, Dock). `None` if the embedded
/// PNG somehow fails to decode, which only costs the icon.
fn window_icon() -> Option<egui::IconData> {
    let image = image::load_from_memory(ICON_PNG).ok()?.into_rgba8();
    let (width, height) = image.dimensions();
    Some(egui::IconData {
        rgba: image.into_raw(),
        width,
        height,
    })
}

/// Read a whole stack from standard input, for a window launched with
/// [`process::FROM_STDIN`].
///
/// Everything before the window opens, deliberately: the process on the other
/// end is blocked writing into the pipe and is showing a progress bar for it,
/// so the sooner this drains the sooner that one is free. Nothing is written to
/// disk on either side.
///
/// `None` for anything that goes wrong, which starts an empty viewer rather
/// than no viewer — an empty window says the result did not arrive, where a
/// process that exited silently would look like nothing had been asked for.
fn read_piped_stack() -> Option<Vec<u8>> {
    use std::io::Read;
    let mut bytes = Vec::new();
    match std::io::stdin().lock().read_to_end(&mut bytes) {
        Ok(_) if bytes.is_empty() => {
            log::error!("nothing arrived on standard input");
            None
        }
        Ok(_) => Some(bytes),
        Err(e) => {
            log::error!("could not read the stack from standard input: {e}");
            None
        }
    }
}

fn main() -> eframe::Result {
    use fast_tiff_viewer::plugins::ScratchFile;
    env_logger::init();
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    if let Some((flag, rest)) = args.split_first() {
        if flag == ScratchFile::GUARD {
            if let [path, name, source @ ..] = rest {
                if let Err(e) =
                    ScratchFile::supervise(path.as_ref(), name, source.first().map(AsRef::as_ref))
                {
                    log::error!("scratch supervisor: {e}");
                }
            }
            return Ok(());
        }
    }
    ScratchFile::enable_supervision();

    // macOS delivers "Open With" / double-clicked files as an Apple Event, not
    // argv. Register the launch observer that hooks the open-documents event
    // during AppKit's launch sequence (the cold-launch open fires before the
    // eframe creator runs, so it must be armed here). The app's update loop
    // drains what it queues. See `macos_open` for the full timing story.
    #[cfg(target_os = "macos")]
    macos_open::install();

    // On Linux, default to winit's X11 backend so file drag-and-drop works:
    // winit's Wayland backend doesn't reliably deliver file drops (notably on
    // KDE), and running under XWayland costs nothing here. Override by setting
    // WINIT_UNIX_BACKEND=wayland to force native Wayland.
    #[cfg(target_os = "linux")]
    if std::env::var_os("WINIT_UNIX_BACKEND").is_none() {
        std::env::set_var("WINIT_UNIX_BACKEND", "x11");
    }

    // argv[0] is the program path itself; argv[1..] are the files passed when
    // the program is launched via "Open with", a file association, or files
    // dragged onto the .exe / its shortcut. Selecting several files at once
    // passes them all to a single invocation — open the first here and launch
    // each of the rest in its own process so they all appear side by side.
    let initial = match args.split_first() {
        Some((flag, [path, name, source @ ..])) if flag == ScratchFile::OPEN => {
            fast_tiff_viewer::plugins::Derived::handed_off(
                path.into(),
                name.into(),
                source.first().map(Into::into),
            )
            .map_err(|e| log::error!("could not open scratch result: {e}"))
            .ok()
            .map(app::Opened::Source)
        }
        // An in-memory result arrives through the pipe.
        Some((flag, rest)) if flag == process::FROM_STDIN => {
            let name = rest
                .first()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "result.tif".to_string());
            read_piped_stack().map(|bytes| app::Opened::Bytes(bytes.into(), name))
        }
        _ => {
            let files: Vec<std::path::PathBuf> =
                args.into_iter().map(std::path::PathBuf::from).collect();
            process::open_all(&files).cloned().map(app::Opened::Path)
        }
    };

    let viewport = egui::ViewportBuilder::default()
        .with_inner_size([320.0, 320.0])
        // Keep in sync with `MIN_WINDOW` in `app/platform/native.rs` — the floor for both manual
        // resizing and zoom-out (which letterboxes below this size).
        .with_min_inner_size([256.0, 256.0])
        .with_title("FastTIFF");
    // Wayland matches windows to launchers by desktop file ID. Flatpak exports
    // its launcher under the sandbox ID instead of the native "fasttiff" name.
    #[cfg(target_os = "linux")]
    let viewport =
        viewport.with_app_id(std::env::var("FLATPAK_ID").unwrap_or_else(|_| "fasttiff".into()));
    // Set the application icon from the bundled PNG, so it isn't the egui
    // default. On Windows and Linux/X11 this is the per-window icon winit sets
    // — title bar, taskbar, task switcher.
    //
    // On macOS winit ignores per-window icons, so it is tempting to skip this
    // there and let the .app bundle's .icns speak for itself. That is exactly
    // what put the egui logo in the Dock: eframe substitutes *its own* default
    // icon when the viewport carries none, then installs it at runtime with
    // `NSApplication::setApplicationIconImage:`, which overrides whatever the
    // bundle declared. Passing ours means the Dock gets ours. (Leaving the
    // bundle to it would mean passing `IconData::default()`, which eframe reads
    // as "no icon" and skips — but that only works for a bundled build, and
    // leaves a bare `cargo run` iconless.)
    let viewport = match window_icon() {
        Some(icon) => viewport.with_icon(std::sync::Arc::new(icon)),
        None => viewport,
    };

    let mut native_options = eframe::NativeOptions {
        viewport,
        // glow or wgpu, picked at compile time by the `renderer-*` features.
        renderer: render::RENDERER,
        ..Default::default()
    };
    // Backend-specific option tweaks (wgpu: request the optional 16-bit-norm
    // texture feature for full-precision volume textures; glow: no-op).
    render::tune_native_options(&mut native_options);

    // Any failure from here on is invisible on Windows without this: the
    // process has no stderr to print a panic to.
    #[cfg(windows)]
    fatal::install_panic_hook();

    let result = eframe::run_native(
        "FastTIFF",
        native_options,
        Box::new(|cc| {
            // Now that the event loop is up, hand the macOS open-file machinery
            // the egui context (so it can wake an idle UI) and install the Apple
            // Event handler that covers opens while the app is already running.
            #[cfg(target_os = "macos")]
            macos_open::set_ctx(cc.egui_ctx.clone());
            // Theme + interface scale, shared with the web host so the two
            // cannot drift.
            fasttiff::install_chrome(&cc.egui_ctx);
            let render = render::init(cc);
            Ok(Box::new(app::ViewerApp::new(initial, render)))
        }),
    );

    process::finish_jobs();

    // `main` returning `Err` prints to stderr, which a windowed Windows process
    // does not have; say it where it can be seen.
    #[cfg(windows)]
    if let Err(error) = &result {
        fatal::show(
            "FastTIFF could not start",
            &format!("{error}\n\n{}", fatal::GPU_HINT),
        );
    }
    result
}
#[cfg(test)]
mod icon_tests {
    use super::*;

    /// The icon this build embeds has to actually decode, or the window and the
    /// Dock fall back to eframe's own logo — which is the bug this replaced.
    #[test]
    fn the_embedded_icon_decodes() {
        let icon = window_icon().expect("the embedded icon should decode");
        assert!(
            icon.width >= 256 && icon.height >= 256,
            "{}x{}",
            icon.width,
            icon.height
        );
        assert_eq!(icon.width, icon.height, "an app icon should be square");
        assert_eq!(
            icon.rgba.len(),
            icon.width as usize * icon.height as usize * 4,
            "RGBA buffer does not match the stated size"
        );
        assert!(
            icon.rgba.iter().any(|&b| b != 0),
            "the icon decoded to nothing but zeroes"
        );
    }

    /// Both candidates, whichever this platform compiled.
    ///
    /// macOS embeds the 512 and every other platform the 256, so on any one
    /// machine only one of them is reachable through `window_icon` — and a
    /// missing or corrupt file for the *other* would not fail the build until
    /// someone released from that platform. Checking the bytes directly covers
    /// the macOS icon from a Windows or Linux checkout, which is the only place
    /// the Dock bug could come back unseen.
    #[test]
    fn both_platform_icons_are_present_and_sound() {
        for (name, bytes, side) in [
            (
                "icon256.png",
                &include_bytes!("../icon/icon256.png")[..],
                256u32,
            ),
            (
                "icon512.png",
                &include_bytes!("../icon/icon512.png")[..],
                512,
            ),
        ] {
            let image = image::load_from_memory(bytes)
                .unwrap_or_else(|e| panic!("{name} does not decode: {e}"))
                .into_rgba8();
            assert_eq!(
                image.dimensions(),
                (side, side),
                "{name} is not {side}x{side}"
            );
            assert!(
                image.pixels().any(|p| p.0[3] != 0),
                "{name} is fully transparent, so it would show as nothing at all"
            );
        }
    }
}
