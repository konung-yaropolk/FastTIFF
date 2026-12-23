# FastTIFF-web

FastTIFF's **egui** interface, compiled to WebAssembly and drawn on a browser
canvas. This is what the GitHub Pages deploy publishes.

### ▶ [FastTIFF Online](https://konung-yaropolk.github.io/FastTIFF/)

**Your files never leave your machine.** There is no server and nothing is
uploaded — the page is static, and the TIFF is decoded and rendered locally by
WebAssembly and your GPU.

Needs a current browser with WebGPU or WebGL2 (Chrome/Edge 113+, Firefox 141+).

> **Worth knowing before you rely on it:** the whole file is held in memory (no
> `mmap` in a browser), so file size is capped by wasm's 32-bit address space —
> comfortable up to a few hundred MB, not multi-GB. And with no threads, the 3D
> volume is built on the page's own thread, one source plane (every channel's)
> a frame, more for small planes: the page stays responsive, but the build runs
> at one core's speed and only while the page is in view, and handing the
> finished volume to the GPU is one longer pause. Planes larger than about a
> megapixel still make longer frames, and 4D playback in 3D moves at the speed
> the volumes build. Read-ahead decoding and parallel decode don't run either.
> Ray-marching is GPU work and stays fast once built. ZSTD-compressed stacks
> can't be opened.
> See the [browser limitations](../TECHNICAL.md#browser-limitations) for details.

```text
  fast-tiff-lib      TIFF parsing + decode          ┐
  scivis-render      GPU compositing + ray-marching │
  fast-tiff-viewer   the document, camera, GPU sync ├─ shared with the desktop app
  fasttiff-builtin-plugins   the built-in plugins   │
  FastTIFF (lib)     the egui UI + eframe adapter   ┘
        │
  src/lib.rs         this crate: ~190 lines of browser host
```

**There is no UI code in this crate.** The interface is the *same*
`fasttiff::ViewerApp` the desktop binary runs — `FastTIFF` is a lib + bin, and
both hosts construct the same app. All this crate does is hand eframe a canvas
instead of a window, and keep the browser's page zoom off the app's zoom keys
(below).

What actually differs between the two hosts is all about the *host* rather
than the viewer, and it is behind one seam, `FastTIFF/src/app/platform/`: what
each host *decides* is a `Target` value whose answers are tested for both on
any machine, and what each host *does* is the `Platform` trait, implemented in
`native.rs` and `web.rs` and picked by the one `cfg` in `mod.rs`. The rest of
the UI never asks which target it is on.

| | Desktop | Web |
|---|---|---|
| Window sizing, position, title | `Platform::manage_window` | nothing — CSS sizes the canvas |
| Opening a file | blocking dialog, argv, Apple Events → a path | async picker / drop → bytes, kept as egui's `Arc<[u8]>` rather than copied |
| Saving, exporting | asks where, writes on a worker | downloads under a name, on the frame that asked |
| Running a job | a worker thread | inline, on the frame that asked (`Platform::spawn_job`) |
| A result's own window | a new process | a new tab |
| Pop-ups | windows of their own | egui windows in the canvas |
| GPU option hook | `render::tune_native_options` | `render::tune_web_options` |
| Extra files at once | launched as sibling processes | n/a |
| Interface scale | native (`Target::ui_scale` = 1.0) | **125%**, pop-ups excepted |
| Empty-viewport prompt | drop/open + scroll hints | the same, plus the local-processing line |
| Opening zoom | window resized to the image, at a fixed level | image fitted to the canvas, at whatever factor that takes |

Both routes to a file meet at one `Opened` enum, so everything downstream —
loading, fit, resetting the chrome — is shared.

## Why the opening zoom is not a round number

The desktop build resizes its window around the image, so it can always open at
one of the fixed zoom levels — 100%, 50%, 25%. A canvas has no window to
resize, so the image is fitted to the canvas instead, and the factor that takes
is whatever the two aspect ratios happen to demand: 53.91%, say. Snapping that
to the nearest fixed level would either crop a sliver off the image or leave a
margin you did not ask for.

The exact factor is then inserted into that image's zoom ladder (which
`fast_tiff_viewer::view2d::View2d` keeps) for as long as the file is open, so wheeling out returns to
the fitted view rather than stepping past it to 50%. It is dropped on the next
open, since it describes one picture in one canvas.

## Why the web build is drawn larger

`install_chrome` sets egui's zoom factor to 1.25 here and 1.0 natively. The
desktop window is sized to the image and read at arm's length; a canvas is one
element on a page, competing with the browser's own furniture, and the same
widgets come out noticeably small. Zoom factor scales `pixels_per_point`, so
fonts, padding, hit targets and line widths all grow together — the layout is
enlarged rather than stretched.

**Pop-up windows opt out.** The 3D settings, file metadata and histogram windows
are dense and already sized to be a tight fit; half again as large pushes them
past the bottom of a laptop viewport, which is the one place a browser cannot
simply be resized. `app::scale::unscaled` scales the global style by the
reciprocal for the duration of the window, which cancels the zoom exactly —
title bar included, since `Window` takes those metrics from the context. Note
that this scales the *style*, so anything a pop-up sizes in literal points has
to be expressed relative to the text (see `PLOT_TEXT_HEIGHTS`) or it will keep
the enlarged scale while the text around it shrinks back.

The toolbar keeps one row at every width. In a narrow window its trailing
readouts are clipped, preserving the canvas height. The panel's control row wraps.

## The zoom keys zoom the picture, not the page

Ctrl or Cmd with Plus, Equals or Minus steps the picture's zoom on both
hosts, as Ctrl or Cmd with the wheel does; on a Mac either key works.
egui's own keyboard zoom, which would scale the whole interface on the same
chords and put Ctrl+0 back at 100% rather than 125%, is off on both:
`install_chrome` turns it off on either host, and eframe's web runner already
has it off before the app is created.

In a browser the same chords are the page zoom, and eframe does not prevent
their default (it does for Ctrl+S, Ctrl+O and a few others, and has no
option for more). So this crate does, in `keep_zoom_keys_from_page`: while
the app has the focus, one Ctrl+Plus steps the picture and leaves the page as
it was. It prevents nothing else. The press still reaches the app, which is
what zooms the picture. The app's text fields type as they did: a chord with
Alt in it is left alone, since a browser on Windows reports AltGr as Ctrl and
Alt. And Ctrl+0 (Cmd+0 on a Mac), which the app does nothing with, still
resets the page. A page zoom, from that or from the browser's menu, changes
the device pixel ratio, not the 125% the chrome is drawn at.

While the app has the focus these chords never zoom the page, whether or not
there is a picture to zoom: on the empty viewport and in the 3D view they do
nothing at all. The browser's menu still zooms the page, and so do the chords
once the focus is elsewhere on the page. A browser's Cmd is the Meta key, so
on Windows and Linux the Windows or Super key counts as Cmd here, for the
keys as for the wheel.

## One interface, two hosts

The UI code is **literally the desktop app's**: this crate is only the browser
host around `FastTIFF`'s library, so a UI bug is fixed once, for both. An
earlier React + TypeScript front end drove the same `fast-tiff-viewer` core
from JavaScript but reimplemented the interface (about 700 lines of TSX). It
was removed, and this is the one web build.

## Build

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-pack --version 0.15.0 --locked
wasm-pack build --target web --out-dir pkg --release -- --locked
```

Then serve the folder — `index.html` loads `./pkg/` relatively, so any static
server works and the site is happy at any subpath:

```bash
cp ../FastTIFF/icon/icon.svg ../FastTIFF/icon/icon32.png ../FastTIFF/icon/icon256.png .
python -m http.server 4200
```

The `cp` is only for the favicons — they live in `FastTIFF/icon/` so the tab
icon and the desktop build share one source, and the deploy workflow copies
them the same way. Skip it and you just get a default icon.

## Controls

Same as the desktop app, minus window management:

| | 2D (movie) | 3D (volume) |
|---|---|---|
| Drag | pan (when zoomed in) | left: orbit · middle/right: pan |
| Scroll | scrub frames | fly along the view axis |
| Shift+scroll | scrub ~10% of the stack | — |
| Ctrl+scroll or Cmd+scroll | zoom | — |
| Ctrl or Cmd with `+`, `=` or `-` | zoom a step (not the page) | nothing (nor the page) |
| ← → | — | orbit |
| WASD / Space / Shift | — | fly (per nav mode) |

## Notes on the wasm build

A browser tab has no threads, no filesystem and no C compiler, so the core is
built without the `threads`, `mmap` and `codec-zstd` features: the desktop
crate asks for them only under `cfg(not(target_arch = "wasm32"))`, and this
crate depends on it with `default-features = false`. Files arrive as bytes
(the picker, a drop, or `?open=`), decoding runs on the one thread, and
ZSTD-compressed TIFFs are not readable.

One more thing this build needs:
`render::tune_web_options` replaces eframe's default device limits with the
adapter's real ones. eframe otherwise requests `wgpu::Limits::default()`, which
is smaller than this renderer needs (the composite pass binds 13 sampled
textures; the volume pass allocates 3D textures). It's the web twin of the
desktop adapter's `tune_native_options`.

This crate is a workspace member, so it builds from the root `Cargo.lock` and
into the root `target/`. Everything it depends on, and all of its source, is
behind `cfg(target_arch = "wasm32")`: on the host it is an empty crate, which is
what lets `cargo test --locked --workspace` include it. The desktop-only features
(`threads`, `mmap`, `codec-zstd`) do not leak into the wasm build, because the
desktop crate asks for them under `cfg(not(target_arch = "wasm32"))` and
resolver 2 does not add features from a target that is not being built.

To check or lint it without building the bundle:

```bash
cargo clippy --locked -p fasttiff-web-egui --target wasm32-unknown-unknown -- -D warnings
```
