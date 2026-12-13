# FastTIFF

[![Stand With Ukraine](https://raw.githubusercontent.com/vshymanskyy/StandWithUkraine/main/banner-direct-single.svg)](https://stand-with-ukraine.pp.ua)

[![Try it online](https://img.shields.io/badge/Try%20it-FastTIFF%20Online-5b9dd9?logo=googlechrome&logoColor=white)](https://konung-yaropolk.github.io/FastTIFF/)
[![Release](https://img.shields.io/github/v/release/konung-yaropolk/FastTIFF?label=release)](https://github.com/konung-yaropolk/FastTIFF/releases)
[![License](https://img.shields.io/badge/license-%20%20GNU%20GPLv3%20-green)](LICENSE)
[![Build](https://img.shields.io/github/actions/workflow/status/konung-yaropolk/FastTIFF/release.yml?label=build)](https://github.com/konung-yaropolk/FastTIFF/actions/workflows/release.yml)
[![Tests](https://img.shields.io/github/actions/workflow/status/konung-yaropolk/FastTIFF/ci.yml?branch=main&label=tests)](https://github.com/konung-yaropolk/FastTIFF/actions/workflows/ci.yml)

FastTIFF is a desktop and browser viewer for scientific TIFF stacks. Scrub through
frames, adjust contrast and color per channel, or explore a Z-stack in 3D. It
reads ImageJ and OME-TIFF metadata so channels, slices, and time points appear
on their own axes. The desktop app reads large stacks on demand and includes
importers for Olympus OIR, HDF5, NIfTI, and DICOM images. It opens and exports
JPEG, PNG and GIF images, including animated GIFs. The 3D animation plugin can
render one turn into a new viewer window for playback or export.

[Open FastTIFF Online](https://konung-yaropolk.github.io/FastTIFF/) · [Download the desktop app](#downloads) · [Build from source](#build--run) · [Technical reference](TECHNICAL.md)

[![FastTIFF](https://github.com/user-attachments/assets/b935b2fa-86cc-4edf-ab5a-255a1aa73e4d)](https://github.com/konung-yaropolk/FastTIFF/releases)

<table width="500" align="center" style="border: none;">
  <tr>
    <td width="50%" valign="top">
      <img width="100%" alt="FastTIFF stabilization menu" src="https://github.com/user-attachments/assets/6fb3f2ef-fa5e-4c2c-b08a-38429c905613" /><br>
      <img width="100%" alt="Astronomical image in FastTIFF" src="https://github.com/user-attachments/assets/43d76abe-bf05-4f8e-b5e2-b0db3d2f5204" />
    </td>
    <td width="50%" valign="top">
      <img width="100%" alt="FastTIFF 3D volume rendering" src="https://github.com/user-attachments/assets/70e7ec1b-8857-4513-9274-53cdf25cffb9" /><br>
      <img width="100%" alt="FastTIFF 3D volume rendering" src="https://github.com/user-attachments/assets/1b4541a2-0f50-4480-99f2-d4cc2d2903bc" />
    </td>
  </tr>
</table>

<table align="center" style="border: none;">
  <tr>
    <td style="border: none; padding: 5px;">
      2D stack playback<br>
      <img width="320" height="404" alt="2D" src="https://github.com/user-attachments/assets/5ba646bc-f451-4872-978b-bc0d5cf8b056" />  
    </td>
    <td style="border: none; padding: 5px;">
      <video src="https://github.com/user-attachments/assets/0bec868f-cf4f-4b9c-8c7b-c4f123f09b27" autoplay loop muted playsinline width="100%"></video>
    </td>
  </tr>
</table>

## FastTIFF Online

Open a TIFF directly in a browser with WebGPU or WebGL2. Your files stay on
your machine. The browser holds the whole file in memory, so use the desktop
app for multi-gigabyte stacks or ZSTD-compressed TIFFs. [Browser limitations](TECHNICAL.md#browser-limitations)

## Downloads

Choose a package for your operating system and processor. On Linux, `uname -m`
reports `x86_64` for 64-bit Intel or AMD and `aarch64` for ARM64. The macOS
download works on both Intel and Apple Silicon. The links below track the
latest release. [All releases](https://github.com/konung-yaropolk/FastTIFF/releases)

| Download | For | Install / run |
|----------|-----|---------------|
|[**Installer**](https://github.com/konung-yaropolk/FastTIFF/releases/latest/download/FastTIFF-setup.exe) or [**Portable**](https://github.com/konung-yaropolk/FastTIFF/releases/latest/download/FastTIFF.exe) |<img width="16" height="16" alt="microsoft-windows-icon" src="https://github.com/user-attachments/assets/506a3842-c123-4f21-b571-ef9769573b04" /> **Windows 10 / 11** — 64-bit | Installer adds a Start-menu entry + "Open with" for TIFFs; the portable `.exe` just runs. |
|[`FastTIFF-universal.dmg`](https://github.com/konung-yaropolk/FastTIFF/releases/latest/download/FastTIFF-universal.dmg) |<img width="16" height="16" alt="apple" src="https://github.com/user-attachments/assets/0d2c799e-8aac-4e07-9ee8-96bbccff1693" />&nbsp;**macOS 11+** — Apple Silicon *and* Intel | Open the `.dmg`, drag **FastTIFF** into Applications. |
|[`FastTIFF-arm64.deb`](https://github.com/konung-yaropolk/FastTIFF/releases/latest/download/FastTIFF-arm64.deb) |<img width="16" height="16" alt="debian" src="https://github.com/user-attachments/assets/2fefe976-d357-4abb-a476-6a8a31b422fe" />&nbsp;**Debian / <img width="16" height="16" alt="ubuntu" src="https://github.com/user-attachments/assets/e2bd815d-709d-4571-9665-f957c90e8300" />&nbsp;Ubuntu** — ARM64 | `sudo apt install ./FastTIFF-arm64.deb` |
|[`FastTIFF-x86_64.deb`](https://github.com/konung-yaropolk/FastTIFF/releases/latest/download/FastTIFF-x86_64.deb) |<img width="16" height="16" alt="debian" src="https://github.com/user-attachments/assets/2fefe976-d357-4abb-a476-6a8a31b422fe" />&nbsp;**Debian / <img width="16" height="16" alt="ubuntu" src="https://github.com/user-attachments/assets/e2bd815d-709d-4571-9665-f957c90e8300" />&nbsp;Ubuntu** — x86-64 | `sudo apt install ./FastTIFF-x86_64.deb` |
|[`FastTIFF-arm64.rpm`](https://github.com/konung-yaropolk/FastTIFF/releases/latest/download/FastTIFF-arm64.rpm) |<img width="16" height="16" alt="fedora" src="https://github.com/user-attachments/assets/97817114-81e7-40bd-8b4d-165fc856cba4" />&nbsp;**Fedora / <img width="16" height="16" alt="redhat-icon" src="https://github.com/user-attachments/assets/aaf64e10-797c-4cb7-87d9-04293d761cc8" />&nbsp;RHEL / <img width="16" height="16" alt="suse" src="https://github.com/user-attachments/assets/2f9e5316-fbea-4394-b801-784672831993" />&nbsp;openSUSE** — ARM64 | `sudo dnf install ./FastTIFF-arm64.rpm` |
|[`FastTIFF-x86_64.rpm`](https://github.com/konung-yaropolk/FastTIFF/releases/latest/download/FastTIFF-x86_64.rpm) |<img width="16" height="16" alt="fedora" src="https://github.com/user-attachments/assets/97817114-81e7-40bd-8b4d-165fc856cba4" />&nbsp;**Fedora / <img width="16" height="16" alt="redhat-icon" src="https://github.com/user-attachments/assets/aaf64e10-797c-4cb7-87d9-04293d761cc8" />&nbsp;RHEL / <img width="16" height="16" alt="suse" src="https://github.com/user-attachments/assets/2f9e5316-fbea-4394-b801-784672831993" />&nbsp;openSUSE** — x86-64 | `sudo dnf install ./FastTIFF-x86_64.rpm` |
|[`FastTIFF-x86_64.pkg.tar.zst`](https://github.com/konung-yaropolk/FastTIFF/releases/latest/download/FastTIFF-x86_64.pkg.tar.zst) |<img width="16" height="16" alt="archlinux" src="https://github.com/user-attachments/assets/9bbaa231-f10d-4642-a9a9-a31a8a980e3d" />&nbsp;**Arch Linux** — x86-64 | `sudo pacman -U ./FastTIFF-x86_64.pkg.tar.zst` |
|[`FastTIFF-arm64.flatpak`](https://github.com/konung-yaropolk/FastTIFF/releases/latest/download/FastTIFF-arm64.flatpak) |<img width="16" height="16" alt="linux-tux" src="https://github.com/user-attachments/assets/78810b28-56ac-4d72-b0b1-ad8a93b9d2a9" />&nbsp;**Any Linux** · Flatpak — ARM64 | `flatpak install --user ./FastTIFF-arm64.flatpak` |
|[`FastTIFF-x86_64.flatpak`](https://github.com/konung-yaropolk/FastTIFF/releases/latest/download/FastTIFF-x86_64.flatpak) |<img width="16" height="16" alt="linux-tux" src="https://github.com/user-attachments/assets/78810b28-56ac-4d72-b0b1-ad8a93b9d2a9" />&nbsp;**Any Linux** · Flatpak — x86-64 | `flatpak install --user ./FastTIFF-x86_64.flatpak` |
|[`FastTIFF-arm64.AppImage`](https://github.com/konung-yaropolk/FastTIFF/releases/latest/download/FastTIFF-arm64.AppImage) |<img width="16" height="16" alt="linux-tux" src="https://github.com/user-attachments/assets/78810b28-56ac-4d72-b0b1-ad8a93b9d2a9" />&nbsp;**Any Linux** · AppImage — ARM64 | `chmod +x FastTIFF-arm64.AppImage && ./FastTIFF-arm64.AppImage` |
|[`FastTIFF-x86_64.AppImage`](https://github.com/konung-yaropolk/FastTIFF/releases/latest/download/FastTIFF-x86_64.AppImage) |<img width="16" height="16" alt="linux-tux" src="https://github.com/user-attachments/assets/78810b28-56ac-4d72-b0b1-ad8a93b9d2a9" />&nbsp;**Any Linux** · AppImage — x86-64 | `chmod +x FastTIFF-x86_64.AppImage && ./FastTIFF-x86_64.AppImage` |

Arch Linux users can install the precompiled x86-64 release with `yay -S fasttiff-bin`
or build from source with `yay -S fasttiff`. See the AUR entries for
[fasttiff-bin](https://aur.archlinux.org/packages/fasttiff-bin) and [fasttiff](https://aur.archlinux.org/packages/fasttiff).

After installing a native Linux package, launch FastTIFF from the apps menu or
run `fasttiff` in a terminal. Linux packages use wgpu with Vulkan. The AppImage
uses the host's Vulkan loader and graphics driver. On Linux systems with only OpenGL, use the
[glow build](#renderer-wgpu-vs-glow).

On first launch, Windows SmartScreen may prompt you to select **More info → Run
anyway**. On macOS, right-click the app and choose **Open**, then confirm. The
standalone Windows 7 download is available with the [legacy build instructions](#deprecated-windows-7-build).

## Build & run

From the repository root, use the Rust toolchain pinned in
[`rust-toolchain.toml`](rust-toolchain.toml) to build and launch the desktop app.

```sh
cargo run --locked --release
```

### Renderer (wgpu vs glow)

The default renderer is **wgpu**, using Vulkan on Linux, DX12 on Windows, and Metal
on macOS. To build and run with **glow** (OpenGL), select it along with the
built-in plugins. This option also avoids the wgpu idle-CPU spin seen on some
Windows 10 machines.

```sh
cargo run --locked --release -p FastTIFF --no-default-features --features renderer-glow,builtin-plugins
```

### Choosing built-in plugins

To build with a subset of plugins, name the renderer and the plugins you want.
This example includes image tools and Z projection.

```sh
cargo build --locked --release -p FastTIFF --no-default-features --features renderer-wgpu,plugin-image-tools,plugin-zproject
```

For a build with no built-in plugins, select a renderer and `plugins-none`.
The full list of feature names is in the [application manifest](FastTIFF/Cargo.toml).

### Deprecated Windows 7 build

The legacy x86-64 build uses glow and a pinned Rust nightly. Run these commands
on Windows with the MSVC toolchain, or [download the Windows 7 executable](https://github.com/konung-yaropolk/FastTIFF/releases/latest/download/FastTIFF-win7-x86_64.exe).

```sh
rustup toolchain install nightly-2026-09-08
rustup component add rust-src --toolchain nightly-2026-09-08
cargo +nightly-2026-09-08 build --locked --target x86_64-win7-windows-msvc -Z build-std=std,panic_abort --release -p FastTIFF --no-default-features --features renderer-glow,builtin-plugins
```

Check the executable's Windows 7 imports from Git Bash at the workspace root.

```sh
FASTTIFF_EXE=../target/x86_64-win7-windows-msvc/release/FastTIFF.exe cargo test --locked -p FastTIFF --bin FastTIFF --no-default-features --features renderer-glow,builtin-plugins -- --ignored no_combase
```

See the [Windows 7 toolchain notes](TECHNICAL.md#windows-7-toolchain), [test and lint commands](TECHNICAL.md#test-and-lint), or [browser build instructions](FastTIFF-web/README.md#build).

## Project layout

Layered bottom-up. Each crate below the app is free of any GUI toolkit, so the
same engine can drive a different frontend (the browser build is the second
one):

```text
  fast-tiff-lib     file I/O, IFD index, decode, metadata
        │
  scivis-render     GPU pipelines, textures, ray-marching
        │
  fast-tiff-viewer  document model, channel settings, decode → GPU sync,
        │           and the plugin host
  FastTIFF          the egui UI (lib) + the native binary, which hands
        │           the built-in plugins to the host
  FastTIFF-web      a browser host around the same UI
```

Off to one side, the plugin contract — three crates that a third party depends
on to build a plugin, and which therefore depend on nothing of ours:

```text
  fasttiff-plugin-abi   the frozen #[repr(C)] contract. Never changes.
  fasttiff-plugin-api   the plain-Rust traits both sides implement
  fasttiff-plugin       the macro that generates the boundary from them
```

And the plugins the app compiles in, written against those three and not
against the viewer, beside the algorithm and format crates they use:

```text
  fasttiff-builtin-plugins     every built-in plugin, GPL-3.0
  suite2p-registration         suite2p's registration, ported; GPL-3.0
  turboreg-registration        TurboReg/StackReg; GPL-3.0
  image-registration-support   what the two registrations share; GPL-3.0
  oir-reader                   the Olympus OIR reader; MPL-2.0
```

The C APIs of `fast-tiff-lib`, `oir-reader` and the two registration crates
share their scaffolding, `fast-tiff-c-api-support` (MPL-2.0); no plugin uses it.

`FastTIFF` is a lib + bin: the library half holds the egui interface, and both
the desktop binary and the web build construct the same `ViewerApp`. The UI is
written once; what differs per host — window management, how a file is opened
and saved, workers, new windows — is behind one seam, `FastTIFF/src/app/platform/`,
which a single `cfg` points at the desktop or the browser implementation.

- **`fast-tiff-lib/`** - pure parsing/decoding library, no GUI or GPU
  dependencies. IFD-chain walking, ImageJ metadata parsing, strip decoding
  (uncompressed fast path + LZW/Deflate/PackBits + predictor undo). Reads
  either a memory-mapped path (`TiffStack::open`) or a plain byte buffer
  (`TiffStack::from_bytes`), so it also builds for
  `wasm32-unknown-unknown` with `--no-default-features`. Has a
  real test suite (`cargo test --locked -p fast-tiff-lib`) that builds synthetic
  multi-frame TIFFs in memory and round-trips them through the whole
  pipeline - this is the part most worth trusting blind, since it's
  actually verified. **Published on crates.io** — see [the TIFF engine](TECHNICAL.md#the-tiff-engine-is-a-standalone-crate).
- **`scivis-render/`** — all GPU work, free of any GUI toolkit: the
  compositing pipeline, per-channel textures and LUTs, and the volume
  ray-marcher. Never creates a device, a surface or a window — construction
  takes the host's device, painting takes the host's render pass. Two additive
  backends (`backend-wgpu`, `backend-glow`), both implementing its
  `ImageRenderer` and `VolumeRenderer` traits. Its WGSL shaders are validated
  offline with naga, so a broken shader fails `cargo test` instead of showing a
  blank canvas.
- **`fast-tiff-viewer/`** — everything between "a TIFF on disk" and "pixels on the
  GPU": the document model, per-channel contrast/LUT derivation, c/z/t
  interpretation, the display-channel → IFD mapping, 3D volume assembly,
  read-ahead, the camera, the playback clock, and the per-frame sync that drives
  the renderer, generic over those traits so it builds, and is tested, with no
  backend. A `threads` feature (on by default) can be turned off for a
  single-threaded host such as `wasm32-unknown-unknown`. It is also the plugin
  host — the registry, the C boundary, the library loader — and names no
  plugin itself: the application hands it the built-ins at start-up.
  MPL-2.0.
- **`fasttiff-builtin-plugins/`** — the built-in plugins, every one of them,
  each a Cargo feature. Written against the plugin SDK and the algorithm and
  format crates, with the viewer only as a test dependency, so a built-in can
  do nothing a plugin library could not. GPL-3.0-only, because the two
  registration plugins link the GPL-3.0 registration crates; keeping them all
  here is what lets the viewer be MPL-2.0. An edit to a plugin rebuilds this
  crate and the app, not the viewer core.
- **`FastTIFF/`** — the GUI binary: eframe/egui for the window and controls.
  It holds a `fast_tiff_viewer::Viewer` and the 2D view it feeds input to (the
  core's `fast_tiff_viewer::view2d::View2d`: zoom, pan, glides), plus the things
  only a window has (its sizing, which panels are open, the canvas tools).
  `src/render.rs` is the sole file bridging the renderer to eframe, for the
  desktop and the browser both.
- **`oir-reader/`** — the Olympus/Evident OIR reader behind the OIR importer:
  the container, split and unfinished recordings, and the acquisition record
  in FluoView's own export format. Memory-mapped where the platform allows, a
  bounded buffered reader elsewhere, and it builds for
  `wasm32-unknown-unknown`. The importer in `fasttiff-builtin-plugins` is the glue
  around it. **Published on crates.io** under MPL-2.0 — see [the OIR reader](TECHNICAL.md#the-oir-reader-is-a-standalone-crate-too).
- **`fasttiff-plugin-abi/`**, **`fasttiff-plugin-api/`**,
  **`fasttiff-plugin/`** — the plugin contract, split by what may change.
  `-abi` is the frozen binary interface (`#[repr(C)]`, `extern "C"`, zero
  dependencies, layout pinned by tests); `-api` is the ordinary Rust traits a
  plugin author actually writes against; `fasttiff-plugin` is the macro that
  turns one into the other. Only `-abi` is permanent — the other two compile
  *into* the plugin, so they can change freely. All three are MPL-2.0 rather
  than the app's GPL: a plugin SDK that set the licence of every plugin written
  against it would be making a decision that is not this project's to make.
  `plugins/` holds plugin *implementations* that ship as separate
  libraries. `plugins/example/` is the worked example for authors — a filter,
  an importer with a dialog, and a raw-binary reader — and it is the oracle for
  the one test that exercises a real library across the ABI. It is deliberately
  *outside* the workspace, so it is built the way a third party's plugin is
  built rather than as part of the app; that also means `cargo test
  --workspace` does not reach it, and it has its own line in
  [Test and lint](TECHNICAL.md#test-and-lint).
