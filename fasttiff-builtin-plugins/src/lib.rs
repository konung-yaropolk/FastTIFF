//! The plugins FastTIFF compiles in.
//!
//! Everything in this crate is a *plugin*, written against what a third-party
//! plugin is written against and nothing else: the traits and types of
//! `fasttiff_plugin_api`, and the [`Registrar`] of `fasttiff_plugin` they are
//! installed through. The host they run in, `fast-tiff-viewer`, is not a
//! dependency (only a dev-dependency, for the tests). That is the point of the
//! crate: a plugin here that needed something the contract does not offer
//! used to be able to reach sideways into the viewer, and a rule against it
//! was a comment; here it does not compile, and the gap is a gap in the
//! contract, to be closed there.
//!
//! Being compiled in is a *place*, not a different kind of plugin. These
//! implement the same [`Plugin`](fasttiff_plugin_api::Plugin),
//! [`Importer`](fasttiff_plugin_api::Importer) and
//! [`Exporter`](fasttiff_plugin_api::Exporter) traits a `.dll`
//! does, and [`register`] hands each to the host's [`Registrar`], which in
//! FastTIFF installs it through the same C ABI a `.dll` is installed through —
//! the same registration, run in the application's process instead of from a
//! library's query function. From then on every call they receive goes
//! through the host table and sinks a library's does, so there is nothing a
//! built-in can do that a library cannot, and no rule one is held to that the
//! other is not. The registry knows the difference only by the `Origin` tag it
//! stores alongside. They exist for these reasons:
//!
//! * The browser build can never load a shared library, and still gets a
//!   working Plugins menu.
//! * The contract gets a real consumer before any loading mechanism exists,
//!   which is how a plugin API avoids being designed in the abstract and then
//!   failing on the first real plugin.
//! * [`Invert`] is the oracle for the `.dll` boundary: the same filter, run
//!   from a real library and from here, must produce byte-identical output.
//! * [`Oir`] is the importer that earns its place: a proprietary format with no
//!   spec at all, worked out from a real acquisition and checked against the
//!   vendor software's own export. Its reader is the `oir-reader` crate,
//!   published on its own; what is here is the importer around it.
//! * [`PngImport`] is the one people actually reach for, because a figure, a
//!   mask or a screenshot arrives as a PNG and has to be got *in* — at the
//!   depth the file stores it, which no screenshot-shaped reader does.
//! * [`deconvolve`] is the one that is a real piece of science rather than a
//!   convenience, and the proof that the contract is wide enough to carry one:
//!   a dialog of twenty controls, a file the plugin opens for itself, an hour
//!   of arithmetic that has to stay cancellable, and nine published algorithms
//!   behind one menu entry.
//!
//! # Installing them
//!
//! An application hands [`register`] to the registry it builds — FastTIFF's
//! desktop host as
//!
//! ```ignore
//! let registry = Registry::with_installed(fasttiff_builtin_plugins::register);
//! ```
//!
//! and the browser's with `Registry::new`, which has no libraries to look for.
//! The registry runs it first, so that a library cannot displace a built-in
//! by claiming its id, and then sorts the menu; the registry is generic over
//! it, so the calls are as direct as they were when the registry knew the
//! built-ins by name.
//!
//! # Which of them are here
//!
//! One Cargo feature per directory, named `plugin-<directory>`, and
//! `builtin-plugins` is every one that ships. All of them are on by default;
//! the manifest is where the list lives and what it costs to drop one is
//! written there. The effect is total: a plugin whose feature is off has no
//! module, no entry in the lists below, no menu entry, and — for those that
//! bring one — no dependency compiled or linked.
//!
//! Two kinds of `cfg` therefore appear below, and they mean different things:
//!
//! * `feature = "plugin-…"` is *whether this build wants it*, a product
//!   decision taken in the manifest.
//! * `not(target_arch = "wasm32")` is *whether this target can run it at all*,
//!   a fact about the platform, written next to the reason it is true.
//!
//! [`oir`], [`dicom`] and [`nifti`] have the second: an importer is handed a
//! path, and a browser has none. Keeping both means enabling a plugin for a
//! target that cannot serve it is inert rather than broken: the feature is
//! simply ignored there.
//!
//! # Adding one
//!
//! Give it a directory here — `<name>/mod.rs`, its tests in `mod_tests.rs`
//! beside that, and any further files it needs alongside them — write it using
//! nothing but `fasttiff_plugin_api`, and derive `Default` on its type. Then:
//!
//! * one line in the `builtins!` table below, which declares the module,
//!   re-exports its types and registers them;
//! * a `plugin-<name>` feature in this crate's manifest, naming any dependency
//!   of its own and any `_shared-*` facility it uses, and an entry in
//!   `builtin-plugins`;
//! * the same feature forwarded in `FastTIFF/Cargo.toml` (with
//!   `_any-builtin`, which keeps that crate's no-plugins guard true) and
//!   listed in its `builtin-plugins`, and forwarded in
//!   `FastTIFF-web/Cargo.toml` if it can run in a browser;
//! * a case in `tests/it/plugin_parity.rs`, which fails until every installed
//!   built-in is checked through the C boundary.
//!
//! A directory each rather than a file each, even for the two that are one file
//! long. A plugin grows parts — [`deconvolve`] has its algorithms, its
//! transforms, its optics and its point-spread functions, and would have had
//! them as a run of `deconvolve_*.rs` files in a shared directory, files whose
//! relationship is a naming convention.
//! Keeping the boundary in the filesystem is also what makes the last step here
//! cheap: if a plugin would rather ship separately, its directory becomes a
//! `cdylib` crate's `src/` and nothing inside it has to change. [`oir`] went
//! one step further and gave its reader away: the container and record code
//! became the `oir-reader` crate, and the directory kept the importer.
//!
//! # What is not here
//!
//! The point counter. It is in the Plugins menu, but it is a tool rather than
//! a registry plugin: a session of clicks on the picture with an undo history
//! and marks drawn over it for as long as its window is open, where a plugin
//! is built for one call and returns. The contract has no kind of plugin for
//! that yet, so it is written against the viewer's own document and lives
//! there (`fast_tiff_viewer::point_counter`), and the application lists it
//! beside these by hand. When the contract gains an interactive tool kind, it
//! moves here, and [`Registrar`] gains the method that installs one.
//!
//! # Licence
//!
//! GPL-3.0-only, where the viewer and the plugin SDK are MPL-2.0. The two
//! registration plugins link GPL-3.0-only crates (`suite2p-registration`,
//! `turboreg-registration` and the `image-registration-support` they share),
//! and the copyleft travels with them; keeping every plugin in this one crate
//! is what lets the core they plug into stay MPL. A build with both of them
//! left out links none of the registration crates, but this crate is
//! GPL-3.0-only itself, so whatever links it is GPL-3.0 whichever plugins are
//! on: the features choose what is built, not the licence it is built under.

use fasttiff_plugin::Registrar;

/// The one table of built-ins: for each, the condition it is compiled under,
/// its module, and the plugins, importers and exporters it registers.
///
/// Everything else is made from it — the `pub mod` and `pub use` for each,
/// and the body of [`register`], in table order — so a plugin is added by one
/// entry here and its feature, and cannot be declared but left out of the
/// registry, or registered under a condition its module was not compiled
/// under. The condition is a `cfg` predicate, with the target gate written
/// next to the feature when a plugin cannot run everywhere.
macro_rules! builtins {
    ($(
        $(#[$doc:meta])*
        $module:ident if ($cfg:meta) =>
            $(plugins($($plugin:ident),+))?
            $(importers($($importer:ident),+))?
            $(exporters($($exporter:ident),+))?;
    )*) => {
        $(
            $(#[$doc])*
            #[cfg($cfg)]
            pub mod $module;
            $($(#[cfg($cfg)] pub use $module::$plugin;)+)?
            $($(#[cfg($cfg)] pub use $module::$importer;)+)?
            $($(#[cfg($cfg)] pub use $module::$exporter;)+)?
        )*

        /// Install every plugin compiled into this build.
        ///
        /// One list for all three kinds, in registration order. Order is not
        /// load-bearing for the filters — the menu sorts by path and name, and
        /// a registry only uses order to break an id clash — but it is the
        /// tie-break for the other two, so it is a real decision there:
        ///
        /// * **Importers**, when two are equally confident about a file: the
        ///   more specific format goes first. OIR first, being the specific
        ///   one; every importer here answers on a signature of its own, so the
        ///   order between them rarely decides anything. The exception, and the
        ///   reason the order is still worth keeping deliberate: NIfTI claims
        ///   `.gz` as well as `.nii`, because `.nii.gz` has `gz` for its
        ///   extension and there is no way to declare a two-part one. It is
        ///   therefore the one importer here that is offered files it will
        ///   decline, and it declines them in `probe` by looking at the name
        ///   and the magic rather than by being asked last. Anything added
        ///   after it that also wants `.gz` should be put *before* it.
        /// * **Exporters**, when two claim one extension. An exporter cannot be
        ///   probed, so order is the *only* tie-break.
        ///
        /// The order is the `builtins!` table's; each plugin is installed under
        /// its own `cfg`, since any of them may be absent (see the feature note
        /// in the crate docs). Generic over the registrar, so an application's
        /// registry calls into each plugin's registration directly.
        pub fn register(reg: &mut impl Registrar) {
            // Every line is conditional, so a build with every plugin left
            // out uses nothing of `reg` — and must still build without a
            // warning.
            let _ = &reg;
            $(
                #[cfg($cfg)]
                {
                    $($(reg.plugin::<$plugin>();)+)?
                    $($(reg.importer::<$importer>();)+)?
                    $($(reg.exporter::<$exporter>();)+)?
                }
            )*
        }
    };
}

// Interactive document tools are hosted by the canvas and can accept a dropped
// attachment while the document remains open.
#[cfg(feature = "plugin-roi-overlay")]
pub mod roi_overlay;

builtins! {
    // ---- filters
    zproject if (feature = "plugin-zproject") => plugins(ZProject);
    plot_axis if (feature = "plugin-plot-axis") => plugins(PlotAxis);
    stabilize if (feature = "plugin-suite2p-stabilize") => plugins(Stabilize);
    /// Every target, now that `suite2p-registration` can be built without rayon.
    ///
    /// This was desktop-only, on the grounds that the registration crate depended
    /// on rayon unconditionally and would therefore panic in a browser. That was
    /// wrong twice over: rayon documents a fallback that runs a `par_iter`
    /// sequentially on `wasm32-unknown-unknown` rather than failing, and nothing in
    /// that crate spawns a thread directly. The plugin would have worked.
    ///
    /// What it would not have done is tell the truth, because under that fallback
    /// `Backend::MultiThread` is single-threaded and still calls itself
    /// multi-threaded. So rayon is now behind the registration crate's `threads`
    /// feature, which this crate asks for only on targets that have threads; a
    /// browser gets the same arithmetic on one thread, and `MultiThread` reports
    /// itself unavailable there the way the GPU backend already does.
    ///
    /// One thing to know before reaching for it in a browser: a plugin run on the
    /// web is synchronous, so a long registration will hold the tab.
    turboreg if (feature = "plugin-turboreg-stabilize") => plugins(TurboReg);
    image_tools if (feature = "plugin-image-tools")
        => plugins(Invert, Crop, SliceKeeper, SliceRemover, SliceOrderInvert, SplitChannels, SplitStack);
    /// Every target: it computes poses and the host plays them, so it needs
    /// nothing a browser lacks.
    animation_3d if (feature = "plugin-animation-3d") => plugins(Animation3d);
    deconvolve if (feature = "plugin-deconvolve") => plugins(GeneratePsf, Deconvolve);

    // ---- importers, most specific first (see `register`)
    /// Desktop-only on top of its feature, for the reason [`dicom`] is. The reader
    /// itself is the `oir-reader` crate, which does build for wasm; only this
    /// importer around it is gated.
    oir if (all(feature = "plugin-oir", not(target_arch = "wasm32"))) => importers(Oir) exporters(OirMetadata);
    /// Desktop-only on top of its feature, as every importer is: an
    /// [`ImportRequest`](fasttiff_plugin_api::ImportRequest) carries a filesystem
    /// path, and a browser tab has none. See the module for what that costs and why
    /// the contract is right to be that way.
    dicom if (all(feature = "plugin-dicom", not(target_arch = "wasm32"))) => importers(Dicom);
    /// Desktop-only on top of its feature, for the reason [`dicom`] is.
    nifti if (all(feature = "plugin-nifti", not(target_arch = "wasm32"))) => importers(Nifti);
    hdf5 if (all(feature = "plugin-hdf5", not(target_arch = "wasm32"))) => importers(Hdf5);
    png if (feature = "plugin-png") => importers(PngImport) exporters(Png);
    jpeg if (feature = "plugin-jpeg") => importers(JpegImport) exporters(Jpeg);
    gif if (feature = "plugin-gif") => importers(GifImport) exporters(Gif);
}

/// What more than one of them is built from, and the reason each of them can be
/// chosen on its own.
///
/// Compiled when a plugin that uses one of its facilities is. Each plugin's
/// feature enables the shared facilities it needs in the manifest.
#[cfg(any(
    feature = "_shared-display-rgb",
    feature = "_shared-deliver",
    feature = "_shared-store",
    feature = "_shared-edges"
))]
pub(crate) mod shared;

/// Run the registrations' GPU paths (TurboReg, suite2p) on the frontend's own
/// wgpu device instead of each opening one. Call once at startup, before any
/// of them runs; a frontend that draws with wgpu always should.
///
/// Opening a second device beside the renderer's, on a card whose memory the
/// two have overrun, can deadlock both, and then the system resets the GPU
/// and every device in the process is lost — which is how a TurboReg run on a
/// 4096 x 4096 stack, with a 3D volume resident, took the application down.
/// On the one device a registration short of memory fails its batch and says
/// so instead (see `image_registration_support::gpu::use_device`).
///
/// One call for every registration: the registration crates share one device
/// slot, so a GPU path added to either is on the renderer's device without
/// being added here. Here rather than in the viewer because the registrations
/// are: the viewer has no registration to hand a device to.
#[cfg(all(feature = "gpu-registration", not(target_arch = "wasm32")))]
pub fn share_gpu_device(device: &wgpu::Device, queue: &wgpu::Queue, adapter: &wgpu::AdapterInfo) {
    #[cfg(any(
        feature = "plugin-suite2p-stabilize",
        feature = "plugin-turboreg-stabilize"
    ))]
    if !image_registration_support::gpu::use_device(device.clone(), queue.clone(), adapter) {
        log::warn!("a registration had opened a GPU device of its own already");
    }
    // Both plugins may be compiled out.
    let _ = (device, queue, adapter);
}
