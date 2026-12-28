//! The host half of the C boundary — for every plugin, not only the ones in
//! shared libraries.
//!
//! A library is opened, its [`QUERY_SYMBOL`](fasttiff_plugin_abi::QUERY_SYMBOL)
//! looked up, and whatever it registers is wrapped in [`LoadedPlugin`],
//! [`LoadedImporter`] or [`LoadedExporter`]. The app's own built-in plugins
//! arrive the same way: [`plugin_of`] and its two siblings register a Rust type
//! through the very same descriptors, vtables, host table and sinks, in this
//! process, without a file. So there is one way into the [`Registry`] and one
//! set of rules for what happens there — the dialog, the run, the limits on a
//! result, the treatment of a panic — and a built-in cannot do anything a
//! library cannot, or be held to anything a library is not. Only *where the
//! vtable came from* differs, and that is what [`Origin`] records.
//!
//! The cost of the shared path is a copy of each plane on the way in — the
//! host decodes into a buffer of its own and copies into the plugin's — which
//! is a memcpy next to a decode. On the way out there is none when the host
//! streams results, as the app's does: a pushed plane goes straight from the
//! plugin's buffer into the result's file, inside the push (see
//! [`ResultSink`]). A host that does not stream copies each plane and keeps
//! it, and the plugin side frees its own the moment it is across.
//!
//! [`Registry`]: super::Registry
//! [`Origin`]: super::Origin
//!
//! Everything here assumes the plugin is **wrong, not merely foreign**:
//!
//! * Its strings might not be UTF-8, or might claim a gigabyte of length.
//! * Its descriptors might be shorter than this ABI's, or claim to be longer.
//! * It might push more planes than it declared, or planes of the wrong size.
//! * It might panic, which must never unwind back into a Rust host across an
//!   `extern "C"` frame.
//!
//! Each of those is checked at the point it crosses, and the failure is a
//! message naming the plugin rather than a crash.
//!
//! # Libraries are never unloaded
//!
//! Once opened, a `libloading::Library` is leaked for the process's lifetime.
//! Calling `dlclose` while a plugin's thread, a registered TLS destructor, or a
//! function pointer the host still holds is alive is a family of crashes that
//! only ever appear on someone else's machine. Reinstalling a plugin therefore
//! needs a restart, which is the trade every long-lived plugin host makes.
//!
//! # Threads
//!
//! A plugin is called from one thread at a time, and different plugins may
//! run at once. That is the [`Plugin`] trait's own rule — `Send`, not `Sync` —
//! and it holds here by construction: `run` takes `&mut self`, and a registry
//! is not shared between threads. There used to be a process-wide lock around
//! every call into a library, which held libraries to a stricter rule than the
//! built-ins and protected nothing: every call builds its own host cell and
//! sink, so two calls cannot alias.

use std::path::{Path, PathBuf};

use fasttiff_plugin_abi as abi;
use fasttiff_plugin_api::{
    Animation, AnimationOutput, Column, ColumnData, Confidence, DocumentResult, ExportRequest,
    Exporter, FileType, HostContext, ImageSpec, ImportHost, ImportRequest, ImportResult, Importer,
    Lut, MovieResolution, NativeMut, Outcome, ParamDecl, ParamKind, ParamValue, Params, PixelType,
    Plane, PlaneData, PlaneRef, Plot, Plugin, PluginError, PluginInfo, Pose, SelectionKind, Series,
    StackInfo, StreamTarget, Table,
};

#[cfg(not(target_arch = "wasm32"))]
use super::{Origin, Registry};

/// What one library gave us.
pub struct Loaded {
    pub plugins: Vec<LoadedPlugin>,
    pub importers: Vec<LoadedImporter>,
    pub exporters: Vec<LoadedExporter>,
}

impl std::fmt::Debug for Loaded {
    /// Counts rather than contents: the fields are function pointers into
    /// another binary, and printing them helps nobody.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Loaded {{ plugins: {}, importers: {}, exporters: {} }}",
            self.plugins.len(),
            self.importers.len(),
            self.exporters.len()
        )
    }
}

/// A plugin behind the C boundary: in a shared library, or compiled into the
/// app and registered through the same contract.
pub struct LoadedPlugin {
    info: PluginInfo,
    vtable: abi::FtPluginVtable,
    /// The file it came from, so an error can name it. `None` for one
    /// registered in this process — a built-in.
    source: Option<PathBuf>,
    /// The ABI minor it was built against, as its registration said.
    plugin_abi_minor: u32,
}

/// An importer behind the C boundary.
pub struct LoadedImporter {
    info: PluginInfo,
    file_types: Vec<FileType>,
    vtable: abi::FtImporterVtable,
    source: Option<PathBuf>,
    plugin_abi_minor: u32,
}

/// An exporter behind the C boundary.
pub struct LoadedExporter {
    info: PluginInfo,
    file_types: Vec<FileType>,
    vtable: abi::FtExporterVtable,
    source: Option<PathBuf>,
    plugin_abi_minor: u32,
}

impl LoadedPlugin {
    /// The file this plugin was loaded from; `None` for a built-in.
    pub fn source(&self) -> Option<&Path> {
        self.source.as_deref()
    }

    /// The plugin ABI minor this plugin was built against: what its
    /// registration wrote into `FtRegistrar::plugin_abi_minor`, `0` from a
    /// library that wrote nothing there. What says whether it knows a type
    /// or a call newer than that — a plugin of minor 9 knows no 32-bit or
    /// double samples — for the host to hold back what it would not
    /// understand.
    pub fn plugin_abi_minor(&self) -> u32 {
        self.plugin_abi_minor
    }
}

impl LoadedImporter {
    /// The file this importer was loaded from; `None` for a built-in.
    pub fn source(&self) -> Option<&Path> {
        self.source.as_deref()
    }

    /// The plugin ABI minor this importer was built against; see
    /// [`LoadedPlugin::plugin_abi_minor`].
    pub fn plugin_abi_minor(&self) -> u32 {
        self.plugin_abi_minor
    }
}

impl LoadedExporter {
    /// The file this exporter was loaded from; `None` for a built-in.
    pub fn source(&self) -> Option<&Path> {
        self.source.as_deref()
    }

    /// The plugin ABI minor this exporter was built against; see
    /// [`LoadedPlugin::plugin_abi_minor`].
    pub fn plugin_abi_minor(&self) -> u32 {
        self.plugin_abi_minor
    }
}

// ------------------------------------------------- registering in this process

/// Register a plugin type through the C boundary without a library.
///
/// The same `fasttiff_plugin` registration a `.dll` runs in its query
/// function, so the result is exactly what that `.dll` would have produced:
/// the same descriptor, the same generated vtable, and from then on the same
/// host table and sinks on every call. This is how the app installs its own
/// plugins, and it is what makes "built-in" a statement about where the code
/// lives rather than about which rules it plays by.
pub fn plugin_of<T: Plugin + Default + 'static>() -> Result<LoadedPlugin, String> {
    // SAFETY: the closure registers through `fasttiff_plugin`'s own generated
    // shims for `T`, which are linked into this binary for its whole life.
    let mut loaded =
        unsafe { register_with(None, |reg| fasttiff_plugin::register_plugin::<T>(reg)) }?;
    loaded
        .plugins
        .pop()
        .ok_or_else(|| "a plugin registered as something other than a plugin".to_string())
}

/// [`plugin_of`], for an importer.
pub fn importer_of<T: Importer + Default + 'static>() -> Result<LoadedImporter, String> {
    // SAFETY: as in `plugin_of`.
    let mut loaded =
        unsafe { register_with(None, |reg| fasttiff_plugin::register_importer::<T>(reg)) }?;
    loaded
        .importers
        .pop()
        .ok_or_else(|| "an importer registered as something other than an importer".to_string())
}

/// [`plugin_of`], for an exporter.
pub fn exporter_of<T: Exporter + Default + 'static>() -> Result<LoadedExporter, String> {
    // SAFETY: as in `plugin_of`.
    let mut loaded =
        unsafe { register_with(None, |reg| fasttiff_plugin::register_exporter::<T>(reg)) }?;
    loaded
        .exporters
        .pop()
        .ok_or_else(|| "an exporter registered as something other than an exporter".to_string())
}

// ---------------------------------------------------------------- discovery

/// Load every plugin library on the search path into `registry`.
///
/// Problems are recorded on the registry rather than returned: one unloadable
/// library must not stop the others, and the user needs to be told which one
/// and why.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_all(registry: &mut Registry) {
    for dir in super::search_paths() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut files: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| super::discover::is_library(p))
            .collect();
        // Deterministic order, so which of two clashing plugins wins does not
        // depend on the filesystem.
        files.sort();
        for file in files {
            match load_library(&file) {
                Ok(loaded) => {
                    for p in loaded.plugins {
                        registry.add_loaded(p, Origin::Library);
                    }
                    for i in loaded.importers {
                        registry.add_loaded_importer(i, Origin::Library);
                    }
                    for e in loaded.exporters {
                        registry.add_loaded_exporter(e, Origin::Library);
                    }
                }
                Err(e) => registry.problems.push(format!(
                    "{}: {e}",
                    file.file_name().unwrap_or_default().to_string_lossy()
                )),
            }
        }
    }
}

/// What a library registered, collected while its query function runs.
#[derive(Default)]
struct Collector {
    plugins: Vec<LoadedPlugin>,
    importers: Vec<LoadedImporter>,
    exporters: Vec<LoadedExporter>,
    source: Option<PathBuf>,
    problems: Vec<String>,
}

/// Open one library and let it register itself.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_library(path: &Path) -> Result<Loaded, String> {
    // SAFETY: opening a library runs its initialisers, which is inherent to
    // loading a plugin at all; there is no safe version of this.
    let lib =
        unsafe { libloading::Library::new(path) }.map_err(|e| format!("could not load: {e}"))?;

    let query: libloading::Symbol<abi::FtQueryFn> = unsafe {
        lib.get(abi::QUERY_SYMBOL).map_err(|_| {
            format!(
                "not a FastTIFF plugin, or built for a different ABI: no `{}` symbol",
                String::from_utf8_lossy(&abi::QUERY_SYMBOL[..abi::QUERY_SYMBOL.len() - 1])
            )
        })?
    };
    let query = *query;

    // SAFETY: `query` came from this library's export table, so it has the
    // signature the symbol name promises.
    let loaded = unsafe { register_from(query, path) };
    if loaded.is_ok() {
        // Deliberately leaked: see the module docs on never unloading.
        std::mem::forget(lib);
    }
    loaded
}

/// Everything `load_library` does except finding the function: run a plugin's
/// query entry point and adapt whatever it registers.
///
/// Split out because it is where all the risk lives — every string, descriptor
/// and vtable a plugin hands over is validated here, while `dlopen` and `dlsym`
/// above are two library calls with nothing to get wrong. Tests reach this
/// directly with a query function linked into the test binary, which is the
/// only way to exercise the marshalling against a *freshly compiled* plugin:
/// `cargo test` does not rebuild a `cdylib`, so a test that could only go
/// through `load_library` would keep passing against a stale artifact.
///
/// # Safety
/// `query` must be a real [`FtQueryFn`](abi::FtQueryFn) — in practice, one
/// produced by `fasttiff_plugin::export_plugin!` — and the code behind it must
/// stay loaded for as long as anything it registers is used.
pub unsafe fn register_from(query: abi::FtQueryFn, source: &Path) -> Result<Loaded, String> {
    register_with(Some(source.to_path_buf()), |reg| query(reg))
}

/// The body of every registration: build the host's registrar, hand it to
/// `register`, and adapt what comes back.
///
/// `register` is a library's query function, or — for a plugin compiled into
/// the app — the same `fasttiff_plugin` registration that query function would
/// have run. Either way the descriptors arrive through the callbacks below and
/// are checked by them, so a built-in is validated exactly as a library is.
///
/// # Safety
/// Whatever `register` registers must stay loaded for as long as it is used.
unsafe fn register_with(
    source: Option<PathBuf>,
    register: impl FnOnce(&mut abi::FtRegistrar) -> abi::FtStatus,
) -> Result<Loaded, String> {
    let mut collector = Collector {
        source: source.clone(),
        ..Default::default()
    };
    let mut reg = abi::FtRegistrar {
        struct_size: std::mem::size_of::<abi::FtRegistrar>() as u32,
        host_abi_minor: abi::ABI_MINOR,
        ctx: &mut collector as *mut Collector as *mut std::ffi::c_void,
        plugin_abi_minor: 0,
        _pad: 0,
        add_plugin: add_plugin_cb,
        add_importer: add_importer_cb,
        add_exporter: add_exporter_cb,
    };

    // A panic must not unwind out of the plugin and through this frame.
    let status = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| register(&mut reg)))
        .map_err(|_| "panicked while registering".to_string())?;

    if status != abi::FtStatus::Ok {
        return Err(format!("registration failed: {status:?}"));
    }
    // Specific complaints first: "registered nothing" is true whenever a
    // descriptor was refused, and is the least useful thing to say about it.
    if !collector.problems.is_empty() {
        return Err(collector.problems.join("; "));
    }
    if collector.plugins.is_empty()
        && collector.importers.is_empty()
        && collector.exporters.is_empty()
    {
        return Err("loaded, but registered nothing".into());
    }
    // A plugin built against a newer minor version than this host is fine —
    // that is what the additive rule buys — but it is worth saying, because it
    // is the first thing to suspect if the plugin then behaves oddly.
    if reg.plugin_abi_minor > abi::ABI_MINOR {
        log::info!(
            "{}: built against plugin ABI 1.{}, this host provides 1.{}; \
             anything newer than 1.{} is ignored",
            source
                .as_deref()
                .map(|s| s.display().to_string())
                .unwrap_or_else(|| "a built-in plugin".into()),
            reg.plugin_abi_minor,
            abi::ABI_MINOR,
            abi::ABI_MINOR
        );
    }
    // Everything one registration added was built together, against the one
    // minor it wrote; recorded on each, which is where the host asks.
    let minor = reg.plugin_abi_minor;
    for p in &mut collector.plugins {
        p.plugin_abi_minor = minor;
    }
    for i in &mut collector.importers {
        i.plugin_abi_minor = minor;
    }
    for e in &mut collector.exporters {
        e.plugin_abi_minor = minor;
    }

    Ok(Loaded {
        plugins: collector.plugins,
        importers: collector.importers,
        exporters: collector.exporters,
    })
}

/// Copy a borrowed plugin string, refusing anything that is not one.
///
/// # Safety
/// `s` must be a valid `FtStr` for the duration of this call.
unsafe fn owned(s: abi::FtStr, what: &str, problems: &mut Vec<String>) -> String {
    match s.as_str() {
        Some(v) => v.to_string(),
        None => {
            problems.push(format!("{what} is not valid UTF-8"));
            String::new()
        }
    }
}

unsafe extern "C" fn add_plugin_cb(
    ctx: *mut std::ffi::c_void,
    desc: *const abi::FtPluginDesc,
) -> abi::FtStatus {
    let Some(c) = (ctx as *mut Collector).as_mut() else {
        return abi::FtStatus::BadArgument;
    };
    // The size check comes *before* the reference, not after it: `&*desc` on a
    // descriptor built to an older, smaller layout is undefined behaviour the
    // moment it exists, whether or not the missing fields are ever read. See
    // `abi::fits`.
    if desc.is_null() {
        return abi::FtStatus::BadArgument;
    }
    if !abi::fits(desc) {
        c.problems
            .push("a plugin descriptor is older than this ABI".into());
        return abi::FtStatus::BadArgument;
    }
    let d = &*desc;
    if d.vtable.is_null() {
        c.problems.push("a plugin registered a null vtable".into());
        return abi::FtStatus::BadArgument;
    }
    if !abi::fits(d.vtable) {
        c.problems
            .push("a plugin's vtable is older than this ABI".into());
        return abi::FtStatus::BadArgument;
    }
    let vt = &*d.vtable;

    let info = PluginInfo {
        id: owned(d.id, "a plugin id", &mut c.problems),
        name: owned(d.name, "a plugin name", &mut c.problems),
        menu_path: owned(d.menu_path, "a plugin menu path", &mut c.problems),
        version: owned(d.version, "a plugin version", &mut c.problems),
        author: owned(d.author, "a plugin author", &mut c.problems),
        description: owned(d.description, "a plugin description", &mut c.problems),
    };
    c.plugins.push(LoadedPlugin {
        info,
        vtable: *vt,
        source: c.source.clone(),
        // The registration's, set once it has returned.
        plugin_abi_minor: 0,
    });
    abi::FtStatus::Ok
}

unsafe extern "C" fn add_importer_cb(
    ctx: *mut std::ffi::c_void,
    desc: *const abi::FtImporterDesc,
) -> abi::FtStatus {
    let Some(c) = (ctx as *mut Collector).as_mut() else {
        return abi::FtStatus::BadArgument;
    };
    // Checked before the reference is formed; see `add_plugin_cb`.
    if desc.is_null() {
        return abi::FtStatus::BadArgument;
    }
    if !abi::fits(desc) {
        c.problems
            .push("an importer descriptor is older than this ABI".into());
        return abi::FtStatus::BadArgument;
    }
    let d = &*desc;
    if d.vtable.is_null() {
        c.problems
            .push("an importer registered a null vtable".into());
        return abi::FtStatus::BadArgument;
    }
    if !abi::fits(d.vtable) {
        c.problems
            .push("an importer's vtable is older than this ABI".into());
        return abi::FtStatus::BadArgument;
    }
    let vt = &*d.vtable;

    let Some(file_types) = file_types_of(
        d.file_types,
        d.file_type_count,
        "an importer",
        &mut c.problems,
    ) else {
        return abi::FtStatus::BadArgument;
    };

    let info = PluginInfo {
        id: owned(d.id, "an importer id", &mut c.problems),
        name: owned(d.name, "an importer name", &mut c.problems),
        menu_path: String::new(),
        version: owned(d.version, "an importer version", &mut c.problems),
        author: owned(d.author, "an importer author", &mut c.problems),
        description: owned(d.description, "an importer description", &mut c.problems),
    };
    c.importers.push(LoadedImporter {
        info,
        file_types,
        vtable: *vt,
        source: c.source.clone(),
        plugin_abi_minor: 0,
    });
    abi::FtStatus::Ok
}

unsafe extern "C" fn add_exporter_cb(
    ctx: *mut std::ffi::c_void,
    desc: *const abi::FtExporterDesc,
) -> abi::FtStatus {
    let Some(c) = (ctx as *mut Collector).as_mut() else {
        return abi::FtStatus::BadArgument;
    };
    // Checked before the reference is formed; see `add_plugin_cb`.
    if desc.is_null() {
        return abi::FtStatus::BadArgument;
    }
    if !abi::fits(desc) {
        c.problems
            .push("an exporter descriptor is older than this ABI".into());
        return abi::FtStatus::BadArgument;
    }
    let d = &*desc;
    if d.vtable.is_null() {
        c.problems
            .push("an exporter registered a null vtable".into());
        return abi::FtStatus::BadArgument;
    }
    if !abi::fits(d.vtable) {
        c.problems
            .push("an exporter's vtable is older than this ABI".into());
        return abi::FtStatus::BadArgument;
    }
    let vt = &*d.vtable;

    let Some(file_types) = file_types_of(
        d.file_types,
        d.file_type_count,
        "an exporter",
        &mut c.problems,
    ) else {
        return abi::FtStatus::BadArgument;
    };

    let info = PluginInfo {
        id: owned(d.id, "an exporter id", &mut c.problems),
        name: owned(d.name, "an exporter name", &mut c.problems),
        menu_path: String::new(),
        version: owned(d.version, "an exporter version", &mut c.problems),
        author: owned(d.author, "an exporter author", &mut c.problems),
        description: owned(d.description, "an exporter description", &mut c.problems),
    };
    c.exporters.push(LoadedExporter {
        info,
        file_types,
        vtable: *vt,
        source: c.source.clone(),
        plugin_abi_minor: 0,
    });
    abi::FtStatus::Ok
}

/// Copy the file types a descriptor declares, or `None` if the list is not one.
///
/// Shared by importers and exporters: both descriptors end in the same
/// `(*const FtFileType, u64)` pair, and a foreign one needs the same checks
/// whichever it came from. `what` names the kind in the message, which is the
/// only thing that differs between the two.
///
/// # Safety
/// `types` must be null, or point at `count` `FtFileType`s that stay valid for
/// the duration of this call.
unsafe fn file_types_of(
    types: *const abi::FtFileType,
    count: u64,
    what: &str,
    problems: &mut Vec<String>,
) -> Option<Vec<FileType>> {
    // A file-type count past anything real is a corrupt descriptor.
    const MAX_TYPES: u64 = 256;
    const MAX_EXTS: u64 = 256;
    if count > MAX_TYPES {
        problems.push(format!("{what} declares an absurd number of file types"));
        return None;
    }
    let mut out = Vec::new();
    if types.is_null() {
        return Some(out);
    }
    for i in 0..count {
        // Indexed with this side's stride, which is sound only because
        // `FtFileType` is an *arrayed* struct and therefore frozen in size
        // — see its doc comment. A struct reached through an array cannot
        // use the append-a-field rule: the stride is baked into the writer's
        // pointer arithmetic and the reader's, and the two would silently
        // disagree.
        let element = types.add(i as usize);
        if !abi::fits(element) || (*element).extension_count > MAX_EXTS {
            problems.push(format!("{what} declares a malformed file type"));
            return None;
        }
        let t = &*element;
        let mut exts = Vec::new();
        if !t.extensions.is_null() {
            for j in 0..t.extension_count {
                let e = *t.extensions.add(j as usize);
                if let Some(s) = e.as_str() {
                    exts.push(s.to_lowercase());
                }
            }
        }
        out.push(FileType {
            description: owned(t.description, "a file type description", problems),
            extensions: exts,
        });
    }
    Some(out)
}

// ------------------------------------------------------------- host callbacks

/// The first plugin ABI minor whose [`FtPixelType`](abi::FtPixelType) has
/// `U32`, `I32` and `F64`.
const WIDE_TYPES_MINOR: u32 = 10;

/// The sample type a plugin built against ABI minor `minor` is told a stack
/// of `ty` has: `ty` itself, unless the plugin predates the wide types, which
/// it would not know. Such a plugin is told `F32` for a `U32`, `I32` or `F64`
/// stack, as every plugin was before there were wide types — and reads it as
/// it did then, in `f32`, its native read included (see
/// [`cb_read_plane_native`]).
///
/// A library that wrote no minor when it registered says 0, and is held to
/// the oldest contract.
pub(crate) fn reported_type(ty: PixelType, minor: u32) -> PixelType {
    match ty {
        PixelType::U32 | PixelType::I32 | PixelType::F64 if minor < WIDE_TYPES_MINOR => {
            PixelType::F32
        }
        other => other,
    }
}

/// The first plugin ABI minor whose region record has polygons, polylines
/// and points ([`abi::FT_SHAPE_POLYGON`] and after), with their vertices
/// behind `selection_vertices`. A plugin built before is sent each such
/// region as the tight box of the pixels it covers ([`selection_record`]).
const VERTEX_SELECTIONS_MINOR: u32 = 11;

/// The host state a running plugin can reach, behind the C table.
///
/// No plane buffer of its own: the plane readers decode straight into the
/// buffer the *plugin* passed (see [`plugin_plane`]), so a read costs the
/// decode and nothing else — no plane-sized staging here, and no copy across.
struct HostCell<'a> {
    inner: &'a mut dyn HostContext,
    name: String,
    path: String,
    /// The ABI minor the plugin registered at, which decides the sample
    /// types it may be told of ([`reported_type`]).
    minor: u32,
}

impl<'a> HostCell<'a> {
    fn new(inner: &'a mut dyn HostContext, name: String, path: String, minor: u32) -> Self {
        HostCell {
            inner,
            name,
            path,
            minor,
        }
    }

    /// The stack's shape as the plugin is told it: the run's host's, in the
    /// sample type the plugin knows ([`reported_type`]).
    fn image(&self) -> fasttiff_plugin_api::ImageInfo {
        let image = self.inner.image();
        fasttiff_plugin_api::ImageInfo {
            pixel_type: reported_type(image.pixel_type, self.minor),
            ..image
        }
    }
}

/// What a C table's `ctx` points at: a value its callbacks reach one call at
/// a time.
///
/// The contract (see `fasttiff_plugin_abi::FtHost`) is that a plugin makes
/// every host and sink call from the thread that called it, one at a time.
/// This is what the host does about one that does not. Each callback
/// [enters](enter) the value before it forms a reference to it and leaves as
/// it returns; one that finds it already entered — the plugin is calling from
/// a second thread while the first call is still going — touches nothing and
/// returns its failure value, and the call that started the plugin reports
/// the broken rule once the plugin returns (see [`Gated::broken`]). Without
/// it, a plugin reading a plane on one thread while pushing one on another
/// had two `&mut` to the same host at once, the sink reaching it too.
///
/// The cost is an atomic swap and a store per callback, against the decode
/// or the write each one does.
struct Gated<T> {
    busy: std::sync::atomic::AtomicBool,
    /// Set when a call found the value in use.
    broke: std::sync::atomic::AtomicBool,
    value: std::cell::UnsafeCell<T>,
}

impl<T> Gated<T> {
    fn new(value: T) -> Self {
        Gated {
            busy: Default::default(),
            broke: Default::default(),
            value: std::cell::UnsafeCell::new(value),
        }
    }

    /// The `ctx` to hand a plugin. Only ever read through as `&Gated`: the
    /// value is reached through the cell, never through a `&mut` to this.
    fn ctx(&self) -> *mut std::ffi::c_void {
        self as *const Self as *mut std::ffi::c_void
    }

    /// Whether a call ever arrived while another was in progress.
    fn broken(&self) -> bool {
        self.broke.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn into_inner(self) -> T {
        self.value.into_inner()
    }
}

/// The value behind a [`Gated`], for the length of one callback.
struct Entered<'a, T> {
    busy: &'a std::sync::atomic::AtomicBool,
    value: &'a mut T,
}

impl<T> std::ops::Deref for Entered<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.value
    }
}

impl<T> std::ops::DerefMut for Entered<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.value
    }
}

impl<T> Drop for Entered<'_, T> {
    fn drop(&mut self) {
        self.busy.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// Enter the [`Gated`] value `ctx` points at, or `None` when it is null or
/// another call is inside it.
///
/// # Safety
/// `ctx` must be null or point at a live `Gated<T>` of this `T`, and the
/// result must not outlive the callback it was entered for.
unsafe fn enter<'a, T>(ctx: *mut std::ffi::c_void) -> Option<Entered<'a, T>> {
    // A shared reference only, which another thread's `Entered` does not
    // conflict with: everything it mutates is behind the `UnsafeCell`.
    let g = (ctx as *const Gated<T>).as_ref()?;
    if g.busy.swap(true, std::sync::atomic::Ordering::Acquire) {
        g.broke.store(true, std::sync::atomic::Ordering::Relaxed);
        return None;
    }
    Some(Entered {
        busy: &g.busy,
        // SAFETY: `busy` was false and is now ours, so no other `Entered` —
        // the only thing that dereferences the cell — exists until this one
        // drops and clears it.
        value: &mut *g.value.get(),
    })
}

/// What a run reports when its plugin broke the one-call-at-a-time rule.
const CONCURRENT_CALLS: &str = "called the host from two threads at once. Every host and \
     sink call must come from the thread the run was called on, one at a time";

/// Run `f`, converting a panic in the *host's own* callback into a status.
///
/// The host's callbacks are called from plugin frames, so a panic here would
/// unwind through `extern "C"` exactly as a plugin's would.
fn host_guard<F: FnOnce() -> abi::FtStatus>(f: F) -> abi::FtStatus {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(abi::FtStatus::Panic)
}

unsafe extern "C" fn cb_image_info(
    ctx: *mut std::ffi::c_void,
    out: *mut abi::FtImageInfo,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(c) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // In the types the plugin knows: a value of an open enum it was built
        // before is one it would read as another type, of another size.
        let i = c.image();
        // Filled through `write_prefix`, which writes only as many bytes as the
        // plugin said it allocated. Assigning through `&mut *out` would write
        // this ABI's whole struct into whatever an older plugin provided.
        let filled = abi::FtImageInfo {
            struct_size: 0, // replaced with the caller's own inside write_prefix
            width: i.width,
            height: i.height,
            samples_per_pixel: i.samples_per_pixel as u32,
            channels: i.channels as u64,
            slices: i.slices as u64,
            frames: i.frames as u64,
            pixel_type: match i.pixel_type {
                PixelType::U8 => abi::FtPixelType::U8,
                PixelType::U16 => abi::FtPixelType::U16,
                PixelType::I16 => abi::FtPixelType::I16,
                PixelType::F32 => abi::FtPixelType::F32,
                PixelType::U32 => abi::FtPixelType::U32,
                PixelType::I32 => abi::FtPixelType::I32,
                PixelType::F64 => abi::FtPixelType::F64,
            },
            _pad: 0,
        };
        if abi::write_prefix(out, filled) {
            abi::FtStatus::Ok
        } else {
            abi::FtStatus::BadArgument
        }
    })
}

unsafe extern "C" fn cb_view_params(
    ctx: *mut std::ffi::c_void,
    out: *mut abi::FtViewParams,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(c) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        let v = c.inner.view();
        // Through `write_prefix`; see `cb_image_info`.
        let filled = abi::FtViewParams {
            struct_size: 0,
            volume_view: u32::from(v.volume_view),
            frame_index: v.frame_index as u64,
            shown_channels: v.channels.len() as u64,
            volume_mode: match v.volume.mode {
                fasttiff_plugin_api::VolumeMode::Dvr => 1,
                fasttiff_plugin_api::VolumeMode::Surface => 2,
                _ => 0,
            },
            _pad: 0,
            density: v.volume.density,
            iso: v.volume.iso,
            eye: v.volume.eye,
            forward: v.volume.forward,
            up: v.volume.up,
            right: v.volume.right,
        };
        if abi::write_prefix(out, filled) {
            abi::FtStatus::Ok
        } else {
            abi::FtStatus::BadArgument
        }
    })
}

unsafe extern "C" fn cb_channel_view(
    ctx: *mut std::ffi::c_void,
    index: u64,
    out: *mut abi::FtChannelView,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(c) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        match c.inner.view().channels.get(index as usize) {
            Some(cv) => {
                // Through `write_prefix`; see `cb_image_info`.
                let filled = abi::FtChannelView {
                    struct_size: 0,
                    _pad0: 0,
                    min: cv.min,
                    max: cv.max,
                    enabled: u32::from(cv.enabled),
                    _pad: 0,
                };
                if abi::write_prefix(out, filled) {
                    abi::FtStatus::Ok
                } else {
                    abi::FtStatus::BadArgument
                }
            }
            None => abi::FtStatus::OutOfRange,
        }
    })
}

unsafe extern "C" fn cb_stack_name(ctx: *mut std::ffi::c_void) -> abi::FtStr {
    match enter::<HostCell>(ctx) {
        Some(c) => abi::FtStr::from_str(&c.name),
        None => abi::FtStr::EMPTY,
    }
}

unsafe extern "C" fn cb_stack_path(ctx: *mut std::ffi::c_void) -> abi::FtStr {
    match enter::<HostCell>(ctx) {
        Some(c) => abi::FtStr::from_str(&c.path),
        None => abi::FtStr::EMPTY,
    }
}

unsafe extern "C" fn cb_read_plane_f32(
    ctx: *mut std::ffi::c_void,
    c: u64,
    z: u64,
    t: u64,
    out: *mut f32,
    cap: u64,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut cell) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // SAFETY: `out` and `cap` are the plugin's, under the contract
        // `plugin_plane` states, and the slice lives only for this callback.
        read_plane_for(&mut cell, (c, z, t), out, cap, |h, p, s| {
            h.read_plane_f32_into(p, s)
        })
    })
}

unsafe extern "C" fn cb_read_plane_u16(
    ctx: *mut std::ffi::c_void,
    c: u64,
    z: u64,
    t: u64,
    out: *mut u16,
    cap: u64,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut cell) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // SAFETY: as in `cb_read_plane_f32`.
        read_plane_for(&mut cell, (c, z, t), out, cap, |h, p, s| {
            h.read_plane_u16_into(p, s)
        })
    })
}

/// A plane as `f64`, in the file's units, into the plugin's buffer
/// (`FtHost::read_plane_f64`): `cb_read_plane_f32` without `f32`'s rounding.
unsafe extern "C" fn cb_read_plane_f64(
    ctx: *mut std::ffi::c_void,
    c: u64,
    z: u64,
    t: u64,
    out: *mut f64,
    cap: u64,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut cell) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // SAFETY: as in `cb_read_plane_f32`.
        read_plane_for(&mut cell, (c, z, t), out, cap, |h, p, s| {
            h.read_plane_f64_into(p, s)
        })
    })
}

/// Whether a plane can be read, before the plugin allocates for it
/// (`FtHost::check_plane`): the run's host's `check_plane`, which refuses a
/// plane the file cannot hold.
unsafe extern "C" fn cb_check_plane(
    ctx: *mut std::ffi::c_void,
    c: u64,
    z: u64,
    t: u64,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(cell) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // As in `read_plane_for`: an index `usize` cannot hold names no plane.
        let index = |i: u64| usize::try_from(i).ok();
        let (Some(c), Some(z), Some(t)) = (index(c), index(z), index(t)) else {
            return abi::FtStatus::OutOfRange;
        };
        match cell.inner.check_plane(Plane::new(c, z, t)) {
            Ok(_) => abi::FtStatus::Ok,
            Err(PluginError::OutOfRange(_)) => abi::FtStatus::OutOfRange,
            Err(_) => abi::FtStatus::Error,
        }
    })
}

/// A plane in the stack's own sample type, into the plugin's buffer
/// (`FtHost::read_plane_native`).
///
/// The sample is the type `cb_image_info` told the plugin, so that is what
/// the buffer is checked against: aligned for it, and `cap_bytes` holding a
/// plane of it. Counted in whole samples, a capacity that is a plane's bytes
/// and no more is a plane; one byte short is a sample short. The checks are
/// `read_plane_for`'s, so a buffer that fails one is refused before anything
/// is decoded or written.
///
/// A plugin built before the wide types was told `F32` for a `U32`, `I32` or
/// `F64` stack ([`reported_type`]), and an `F32` stack's samples are its
/// values as `f32`: so that is what it is given, the run's host's `f32`
/// read, four bytes a sample. Never the stack's own samples, which would be
/// another type, and for `F64` twice the size of the buffer it was told to
/// make.
unsafe extern "C" fn cb_read_plane_native(
    ctx: *mut std::ffi::c_void,
    c: u64,
    z: u64,
    t: u64,
    out: *mut std::ffi::c_void,
    cap_bytes: u64,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut cell) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        let at = (c, z, t);
        let held_back = cell.image().pixel_type != cell.inner.image().pixel_type;
        // SAFETY (each arm): `out` and `cap_bytes` are the plugin's, under
        // the contract `plugin_plane` states, read as samples of the type the
        // plugin was told; the slice lives only for this callback.
        match cell.image().pixel_type {
            PixelType::U8 => {
                read_plane_for(&mut cell, at, out.cast::<u8>(), cap_bytes, |h, p, s| {
                    h.read_plane_native(p, NativeMut::U8(s))
                })
            }
            PixelType::U16 | PixelType::I16 => read_plane_for(
                &mut cell,
                at,
                out.cast::<u16>(),
                cap_bytes / 2,
                |h, p, s| h.read_plane_native(p, NativeMut::U16(s)),
            ),
            PixelType::F32 if held_back => read_plane_for(
                &mut cell,
                at,
                out.cast::<f32>(),
                cap_bytes / 4,
                |h, p, s| h.read_plane_f32_into(p, s),
            ),
            PixelType::F32 => read_plane_for(
                &mut cell,
                at,
                out.cast::<f32>(),
                cap_bytes / 4,
                |h, p, s| h.read_plane_native(p, NativeMut::F32(s)),
            ),
            PixelType::U32 | PixelType::I32 => read_plane_for(
                &mut cell,
                at,
                out.cast::<u32>(),
                cap_bytes / 4,
                |h, p, s| h.read_plane_native(p, NativeMut::U32(s)),
            ),
            PixelType::F64 => read_plane_for(
                &mut cell,
                at,
                out.cast::<f64>(),
                cap_bytes / 8,
                |h, p, s| h.read_plane_native(p, NativeMut::F64(s)),
            ),
        }
    })
}

/// A box of a plane as `f32`, into the plugin's buffer
/// (`FtHost::read_region_f32`): the run's host's region read, which decodes
/// only the strips or tiles under the box.
#[allow(clippy::too_many_arguments)] // the C signature, one argument a field
unsafe extern "C" fn cb_read_region_f32(
    ctx: *mut std::ffi::c_void,
    c: u64,
    z: u64,
    t: u64,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    out: *mut f32,
    cap: u64,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut cell) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // SAFETY: as in `cb_read_plane_f32`, for the box's samples.
        read_region_for(
            &mut cell,
            (c, z, t),
            (x, y, w, h),
            out,
            cap,
            |h, p, r, s| h.read_region_f32_into(p, r, s),
        )
    })
}

/// A box of a plane as `f64` (`FtHost::read_region_f64`), likewise.
#[allow(clippy::too_many_arguments)] // the C signature
unsafe extern "C" fn cb_read_region_f64(
    ctx: *mut std::ffi::c_void,
    c: u64,
    z: u64,
    t: u64,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    out: *mut f64,
    cap: u64,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut cell) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // SAFETY: as in `cb_read_region_f32`.
        read_region_for(
            &mut cell,
            (c, z, t),
            (x, y, w, h),
            out,
            cap,
            |h, p, r, s| h.read_region_f64_into(p, r, s),
        )
    })
}

/// A box of a plane in the stack's own sample type
/// (`FtHost::read_region_native`): [`cb_read_plane_native`] for the box,
/// checked and held back as that is — a plugin told `F32` for a wide stack
/// is given the box's `f32` values.
#[allow(clippy::too_many_arguments)] // the C signature
unsafe extern "C" fn cb_read_region_native(
    ctx: *mut std::ffi::c_void,
    c: u64,
    z: u64,
    t: u64,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    out: *mut std::ffi::c_void,
    cap_bytes: u64,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut cell) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        let (at, region) = ((c, z, t), (x, y, w, h));
        let held_back = cell.image().pixel_type != cell.inner.image().pixel_type;
        // SAFETY (each arm): as in `cb_read_plane_native`, for the box.
        match cell.image().pixel_type {
            PixelType::U8 => read_region_for(
                &mut cell,
                at,
                region,
                out.cast::<u8>(),
                cap_bytes,
                |h, p, r, s| h.read_region_native(p, r, NativeMut::U8(s)),
            ),
            PixelType::U16 | PixelType::I16 => read_region_for(
                &mut cell,
                at,
                region,
                out.cast::<u16>(),
                cap_bytes / 2,
                |h, p, r, s| h.read_region_native(p, r, NativeMut::U16(s)),
            ),
            PixelType::F32 if held_back => read_region_for(
                &mut cell,
                at,
                region,
                out.cast::<f32>(),
                cap_bytes / 4,
                |h, p, r, s| h.read_region_f32_into(p, r, s),
            ),
            PixelType::F32 => read_region_for(
                &mut cell,
                at,
                region,
                out.cast::<f32>(),
                cap_bytes / 4,
                |h, p, r, s| h.read_region_native(p, r, NativeMut::F32(s)),
            ),
            PixelType::U32 | PixelType::I32 => read_region_for(
                &mut cell,
                at,
                region,
                out.cast::<u32>(),
                cap_bytes / 4,
                |h, p, r, s| h.read_region_native(p, r, NativeMut::U32(s)),
            ),
            PixelType::F64 => read_region_for(
                &mut cell,
                at,
                region,
                out.cast::<f64>(),
                cap_bytes / 8,
                |h, p, r, s| h.read_region_native(p, r, NativeMut::F64(s)),
            ),
        }
    })
}

/// One region read for a plugin: [`read_plane_for`] for the box `w * h`
/// samples long. The buffer is checked first, as a plane read's is; then a
/// box with no pixel or past the plane's edge is out of range, as a plane
/// outside the stack is, before the run's host is asked.
///
/// # Safety
/// As [`plugin_plane`], for `out` and `cap`.
unsafe fn read_region_for<T>(
    cell: &mut HostCell,
    (c, z, t): (u64, u64, u64),
    region: (u32, u32, u32, u32),
    out: *mut T,
    cap: u64,
    read: impl FnOnce(
        &mut dyn HostContext,
        Plane,
        (u32, u32, u32, u32),
        &mut [T],
    ) -> Result<(), PluginError>,
) -> abi::FtStatus {
    let (_, _, w, h) = region;
    // In `u64`, where it cannot overflow; a count no `usize` holds is no
    // buffer's, and `plugin_plane` refuses it as one too large.
    let need = usize::try_from(u64::from(w) * u64::from(h)).unwrap_or(usize::MAX);
    // SAFETY: the caller's.
    let Some(out) = (unsafe { plugin_plane(out, cap, need) }) else {
        return abi::FtStatus::BadArgument;
    };
    let index = |i: u64| usize::try_from(i).ok();
    let (Some(c), Some(z), Some(t)) = (index(c), index(z), index(t)) else {
        return abi::FtStatus::OutOfRange;
    };
    if cell.inner.image().region_len(region).is_none() {
        return abi::FtStatus::OutOfRange;
    }
    match read(&mut *cell.inner, Plane::new(c, z, t), region, out) {
        Ok(()) => abi::FtStatus::Ok,
        Err(PluginError::OutOfRange(_)) => abi::FtStatus::OutOfRange,
        Err(_) => abi::FtStatus::Error,
    }
}

/// One plane read for a plugin: its buffer checked, then the run's host
/// decoding straight into it.
///
/// What comes back `Ok` was written whole: the inner host's slice read
/// promises it, and the slice is exactly the plane, so there is no short read
/// to report as a success. A buffer that cannot be the plane is refused before
/// anything is decoded or written.
///
/// # Safety
/// As [`plugin_plane`], for `out` and `cap`.
unsafe fn read_plane_for<T>(
    cell: &mut HostCell,
    (c, z, t): (u64, u64, u64),
    out: *mut T,
    cap: u64,
    read: impl FnOnce(&mut dyn HostContext, Plane, &mut [T]) -> Result<(), PluginError>,
) -> abi::FtStatus {
    let need = cell.inner.image().plane_len();
    // SAFETY: the caller's.
    let Some(out) = (unsafe { plugin_plane(out, cap, need) }) else {
        return abi::FtStatus::BadArgument;
    };
    // An index this target's `usize` cannot hold names no plane of any
    // stack; truncating it could name a real one.
    let index = |i: u64| usize::try_from(i).ok();
    let (Some(c), Some(z), Some(t)) = (index(c), index(z), index(t)) else {
        return abi::FtStatus::OutOfRange;
    };
    match read(&mut *cell.inner, Plane::new(c, z, t), out) {
        Ok(()) => abi::FtStatus::Ok,
        Err(PluginError::OutOfRange(_)) => abi::FtStatus::OutOfRange,
        Err(_) => abi::FtStatus::Error,
    }
}

/// The plugin's buffer as the slice a plane is decoded into, or `None` when
/// it cannot be one. Checked in this order, before anything is written:
/// - null;
/// - `cap` (in samples) short of the plane's `need`: the plugin states its
///   buffer's capacity, and writing past it would be an overflow in the
///   *plugin's* memory, caused by the host;
/// - misaligned for `T`, which no Rust slice may be;
/// - a plane too large to be one allocation (`isize::MAX` bytes), which no
///   honest `cap` can cover.
///
/// # Safety
/// When `out` passes those checks, it must point at `cap` initialised `T`s
/// that the plugin owns and does not touch until the callback returns — the
/// contract `FtHost::read_plane_f32` states — and the slice must not outlive
/// the callback. Initialised because a slice over uninitialised memory is
/// undefined behaviour whether or not it is read; the host never reads what
/// it held, only samples it has written itself.
unsafe fn plugin_plane<'b, T>(out: *mut T, cap: u64, need: usize) -> Option<&'b mut [T]> {
    if out.is_null() || cap < need as u64 || !out.is_aligned() {
        return None;
    }
    if need
        .checked_mul(std::mem::size_of::<T>())
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return None;
    }
    // SAFETY: non-null and aligned, checked above; `need` elements are at
    // most `cap`, which the caller vouches are initialised, the plugin's, and
    // not aliased for the callback; and `need` of them fit in `isize` bytes.
    Some(unsafe { std::slice::from_raw_parts_mut(out, need) })
}

/// The `n` samples a plugin pushed at `data` as a slice of `T`, or `None`
/// when `data` is not aligned for `T` — which no Rust slice may be, whether
/// or not it is read — checked as [`plugin_plane`] checks a buffer.
///
/// # Safety
/// `data` must be non-null and point at `n` initialised `T`s, `n` of which
/// fit in `isize` bytes, that the plugin does not write until the callback
/// returns — the contract `FtSink::push_plane` states — and the slice must
/// not outlive the callback.
unsafe fn pushed<'b, T>(data: *const std::ffi::c_void, n: usize) -> Option<&'b [T]> {
    let data = data.cast::<T>();
    // SAFETY: aligned, checked first; the rest is the caller's.
    data.is_aligned()
        .then(|| unsafe { std::slice::from_raw_parts(data, n) })
}

unsafe extern "C" fn cb_stack_info(
    ctx: *mut std::ffi::c_void,
    out: *mut abi::FtStackInfo,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(c) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        let i = c.inner.stack_info();
        let mut present = 0u32;
        let mut flag = |set: bool, bit: u32| {
            if set {
                present |= bit;
            }
        };
        flag(i.spacing.x.is_some(), abi::FT_HAS_SPACING_X);
        flag(i.spacing.y.is_some(), abi::FT_HAS_SPACING_Y);
        flag(i.spacing.z.is_some(), abi::FT_HAS_SPACING_Z);
        flag(i.frame_interval_s.is_some(), abi::FT_HAS_FRAME_INTERVAL);
        flag(i.calibration.is_some(), abi::FT_HAS_CALIBRATION);
        flag(c.inner.frame_axis_is_z(), abi::FT_FRAME_AXIS_IS_Z);
        let (c0, c1) = i.calibration.unwrap_or((0.0, 0.0));
        let filled = abi::FtStackInfo {
            struct_size: 0,
            mode: match i.mode {
                fasttiff_plugin_api::DisplayMode::Composite => 1,
                fasttiff_plugin_api::DisplayMode::Color => 2,
                _ => 0,
            },
            present,
            _pad: 0,
            spacing_x: i.spacing.x.unwrap_or(0.0),
            spacing_y: i.spacing.y.unwrap_or(0.0),
            spacing_z: i.spacing.z.unwrap_or(0.0),
            frame_interval_s: i.frame_interval_s.unwrap_or(0.0),
            calibration_offset: c0,
            calibration_scale: c1,
        };
        if abi::write_prefix(out, filled) {
            abi::FtStatus::Ok
        } else {
            abi::FtStatus::BadArgument
        }
    })
}

unsafe extern "C" fn cb_stack_string(
    ctx: *mut std::ffi::c_void,
    which: u32,
    index: u64,
) -> abi::FtStr {
    let Some(c) = enter::<HostCell>(ctx) else {
        return abi::FtStr::EMPTY;
    };
    // Borrowed from the `StackInfo` the cell holds, which outlives the call —
    // the contract requires the plugin to copy before returning, and it does.
    let s = match which {
        abi::FT_STRING_UNIT => c.inner.stack_info().unit.as_deref(),
        abi::FT_STRING_DESCRIPTION => c.inner.stack_info().description.as_deref(),
        abi::FT_STRING_CHANNEL_NAME => c
            .inner
            .stack_info()
            .channel_names
            .get(index as usize)
            .map(|n| n.as_str()),
        // A selector this host does not know: an empty string is the right
        // answer, because every string here is optional anyway.
        _ => None,
    };
    s.map(abi::FtStr::from_str).unwrap_or(abi::FtStr::EMPTY)
}

/// A region as the region record carries it to a plugin registered at ABI
/// minor `minor`, for a `width`x`height` image.
///
/// A rectangle or an ellipse whose box starts on the image, or past its right
/// or bottom edge, goes as itself. From [`VERTEX_SELECTIONS_MINOR`] a
/// polygon, a polyline or points goes as itself too: its shape, its vertex
/// count and line width, and as its box the tight box of the pixels it
/// covers on the image — the box a region read of it fetches — with the
/// vertices behind `selection_vertices`. So does an ellipse reaching above or
/// left of the image, where the record's unsigned corner cannot go: its two
/// vertices are its box's corners. Anything the record has no words for —
/// those four to a plugin built before — goes as that tight box, a
/// rectangle: the only thing a reader that does not know the shape can
/// honestly use, and for a polyline without the room its bounds leave around
/// the stroke. A rectangle reaching above or left of the image goes so to
/// every plugin, and is no other shape for it: the part of a rectangle on
/// the image is a rectangle.
///
/// A box that covers no pixel of the image is a 1x1 box just past its
/// bottom-right corner, which covers none either. The record's extent cannot
/// be zero, and leaving the region out would number every region after it
/// one lower in the plugin than in the host's outlines.
fn selection_record(
    roi: &fasttiff_plugin_api::Roi,
    width: u32,
    height: u32,
    minor: u32,
) -> abi::FtRoi {
    use fasttiff_plugin_api::Shape;
    let b = roi.bounds();
    let tight = || {
        roi.spans(width, height)
            .bounds()
            .unwrap_or((width, height, 1, 1))
    };
    let vertices = sent_vertices(roi, minor).and_then(|v| u32::try_from(v.len()).ok());
    let (shape, (x, y, w, h), line_width, vertex_count) = match (roi.shape(), vertices) {
        (Shape::Rect | Shape::Ellipse, _) if b.x0 >= 0 && b.y0 >= 0 => {
            let shape = if roi.shape() == Shape::Ellipse {
                abi::FT_SHAPE_ELLIPSE
            } else {
                abi::FT_SHAPE_RECT
            };
            (
                shape,
                (b.x0 as u32, b.y0 as u32, b.width(), b.height()),
                0,
                0,
            )
        }
        (Shape::Ellipse, Some(n)) => (abi::FT_SHAPE_ELLIPSE, tight(), 0, n),
        (Shape::Polygon, Some(n)) => (abi::FT_SHAPE_POLYGON, tight(), 0, n),
        (Shape::Polyline { width }, Some(n)) => (abi::FT_SHAPE_POLYLINE, tight(), width, n),
        (Shape::Points, Some(n)) => (abi::FT_SHAPE_POINTS, tight(), 0, n),
        _ => (abi::FT_SHAPE_RECT, tight(), 0, 0),
    };
    abi::FtRoi {
        // Overwritten by `write_prefix` with the plugin's own, which is what
        // describes the allocation being written into.
        struct_size: 0,
        shape,
        x,
        y,
        w,
        h,
        line_width,
        vertex_count,
    }
}

/// The vertices `selection_vertices` gives a plugin registered at minor
/// `minor` for `roi`, from [`VERTEX_SELECTIONS_MINOR`]: a polygon's, a
/// polyline's or points' own; and an ellipse's box's top-left corner and the
/// corner past its bottom-right pixel, for one whose box reaches above or
/// left of the image, which the record's unsigned corner cannot hold. `None`
/// for every other region, and for every region before that minor, all of
/// which go as their box; and for one with more than the record's `u32`
/// count holds, which no region drawn or read has.
fn sent_vertices(
    roi: &fasttiff_plugin_api::Roi,
    minor: u32,
) -> Option<std::borrow::Cow<'_, [fasttiff_plugin_api::Vertex]>> {
    use fasttiff_plugin_api::Shape;
    if minor < VERTEX_SELECTIONS_MINOR {
        return None;
    }
    let vertices = match roi.shape() {
        Shape::Polygon | Shape::Polyline { .. } | Shape::Points => {
            std::borrow::Cow::Borrowed(roi.vertices())
        }
        Shape::Ellipse => {
            let b = roi.bounds();
            if b.x0 >= 0 && b.y0 >= 0 {
                return None;
            }
            std::borrow::Cow::Owned(vec![(b.x0, b.y0), (b.x1, b.y1)])
        }
        Shape::Rect => return None,
    };
    u32::try_from(vertices.len()).is_ok().then_some(vertices)
}

unsafe extern "C" fn cb_selection_count(ctx: *mut std::ffi::c_void) -> u64 {
    match enter::<HostCell>(ctx) {
        // Every region crosses, so the plugin's numbering is the host's.
        Some(c) => c.inner.selection().len() as u64,
        // Zero is the honest answer for a context that is not there, and it is
        // also the harmless one: the api reads no regions as "the whole frame".
        None => 0,
    }
}

unsafe extern "C" fn cb_selection_roi(
    ctx: *mut std::ffi::c_void,
    index: u64,
    out: *mut abi::FtRoi,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(c) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // Before the index is looked at: somewhere to put the answer is the
        // caller's side of the contract, and a plugin that passed nowhere has
        // a bug whatever index it asked for. Checking the index first would
        // report that bug as an out-of-range region, which is a different
        // thing and sends the author looking in the wrong place.
        if out.is_null() {
            return abi::FtStatus::BadArgument;
        }
        let Some(roi) = usize::try_from(index)
            .ok()
            .and_then(|i| c.inner.selection().get(i))
        else {
            return abi::FtStatus::OutOfRange;
        };
        let image = c.inner.image();
        let filled = selection_record(roi, image.width, image.height, c.minor);
        if abi::write_prefix(out, filled) {
            abi::FtStatus::Ok
        } else {
            abi::FtStatus::BadArgument
        }
    })
}

/// The vertices of region `index` into the plugin's buffer
/// (`FtHost::selection_vertices`): as many as its record's `vertex_count`
/// says, which is 0 for a rectangle or an ellipse and for every region of a
/// plugin built before [`VERTEX_SELECTIONS_MINOR`].
///
/// The index first, unlike `cb_selection_roi`'s null check: whether a null
/// buffer is a bug depends on the region, as one with no vertices takes
/// none. The buffer is written through its pointer, sample by sample, never
/// formed into a slice, so it need not be initialised, as the contract says.
unsafe extern "C" fn cb_selection_vertices(
    ctx: *mut std::ffi::c_void,
    index: u64,
    out: *mut i32,
    cap: u64,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(c) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        let Some(roi) = usize::try_from(index)
            .ok()
            .and_then(|i| c.inner.selection().get(i))
        else {
            return abi::FtStatus::OutOfRange;
        };
        let Some(vertices) = sent_vertices(roi, c.minor).filter(|v| !v.is_empty()) else {
            return abi::FtStatus::Ok;
        };
        // Two `i32`s a vertex, counted in `u64`, where it cannot overflow.
        let need = 2 * vertices.len() as u64;
        if out.is_null() || cap < need || !out.is_aligned() {
            return abi::FtStatus::BadArgument;
        }
        for (i, &(x, y)) in vertices.iter().enumerate() {
            // SAFETY: `out` is non-null and aligned, checked above, and the
            // plugin's for `cap` `i32`s under the contract; `2 * i + 1` is
            // below `need`, which is at most `cap`.
            unsafe {
                out.add(2 * i).write(x);
                out.add(2 * i + 1).write(y);
            }
        }
        abi::FtStatus::Ok
    })
}

unsafe extern "C" fn cb_param_count(ctx: *mut std::ffi::c_void) -> u64 {
    match enter::<HostCell>(ctx) {
        Some(c) => c.inner.pending_params().len() as u64,
        None => 0,
    }
}

unsafe extern "C" fn cb_param_value(
    ctx: *mut std::ffi::c_void,
    index: u64,
    out: *mut abi::FtValue,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(c) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // Somewhere to put the answer before which answer: see `cb_selection_roi`.
        if out.is_null() {
            return abi::FtStatus::BadArgument;
        }
        let pending = c.inner.pending_params();
        let Some((key, value)) = pending.at(index as usize) else {
            return abi::FtStatus::OutOfRange;
        };
        // The strings are borrowed from the host's own `Params`, which
        // outlives this call — the plugin copies them before returning, as
        // the contract says. Nothing here allocates, so there is nothing for
        // the plugin to free.
        let text = match value {
            ParamValue::Text(t) | ParamValue::Path(t) => t.as_str(),
            _ => "",
        };
        let mut filled = abi::FtValue {
            // Overwritten by `write_prefix` with the plugin's own.
            struct_size: 0,
            kind: abi::FtParamKind::Label,
            key: abi::FtStr::from_str(key),
            i: 0,
            f: 0.0,
            b: 0,
            _pad: 0,
            s: abi::FtStr::from_str(text),
        };
        match value {
            ParamValue::Int(i) => {
                filled.kind = abi::FtParamKind::Int;
                filled.i = *i;
            }
            ParamValue::Float(f) => {
                filled.kind = abi::FtParamKind::Float;
                filled.f = *f;
            }
            ParamValue::Bool(b) => {
                filled.kind = abi::FtParamKind::Bool;
                filled.b = u32::from(*b);
            }
            ParamValue::Choice(c) => {
                filled.kind = abi::FtParamKind::Choice;
                filled.i = *c as i64;
            }
            ParamValue::Text(_) => filled.kind = abi::FtParamKind::Text,
            ParamValue::Path(_) => filled.kind = abi::FtParamKind::Path,
        }
        if abi::write_prefix(out, filled) {
            abi::FtStatus::Ok
        } else {
            abi::FtStatus::BadArgument
        }
    })
}

unsafe extern "C" fn cb_channel_lut(
    ctx: *mut std::ffi::c_void,
    index: u64,
    out: *mut u8,
    cap: u64,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(c) = enter::<HostCell>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // Somewhere to put the answer before which answer: see `cb_selection_roi`.
        // A buffer short of a whole table is refused rather than filled in
        // part — half a table is not a colour scale.
        if out.is_null() || cap < abi::FT_LUT_BYTES {
            return abi::FtStatus::BadArgument;
        }
        let Some(lut) = c.inner.view().luts.get(index as usize) else {
            return abi::FtStatus::OutOfRange;
        };
        // `Lut` is 256 `[u8; 3]`: 768 contiguous bytes, red, green, blue.
        std::ptr::copy_nonoverlapping(lut.as_ptr().cast::<u8>(), out, abi::FT_LUT_BYTES as usize);
        abi::FtStatus::Ok
    })
}

unsafe extern "C" fn cb_animating(ctx: *mut std::ffi::c_void) -> u32 {
    match enter::<HostCell>(ctx) {
        Some(c) => u32::from(c.inner.animating()),
        None => 0,
    }
}

unsafe extern "C" fn cb_progress(ctx: *mut std::ffi::c_void, fraction: f32) -> u32 {
    match enter::<HostCell>(ctx) {
        Some(mut c) => {
            let keep = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                c.inner.progress(fraction)
            }))
            .unwrap_or(false);
            u32::from(keep)
        }
        None => 0,
    }
}

unsafe extern "C" fn cb_log(ctx: *mut std::ffi::c_void, message: abi::FtStr) {
    if let Some(mut c) = enter::<HostCell>(ctx) {
        if let Some(m) = message.as_str() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| c.inner.log(m)));
        }
    }
}

/// The C table over `cell`.
///
/// Over a shared reference to the [`Gated`] cell, so that a run can hand the
/// same cell to its result sink too (see [`LoadedPlugin::run`]): every
/// callback, the sink's included, reaches it one call at a time through
/// [`enter`], and nothing holds a `&mut` to it in between.
fn host_table(cell: &Gated<HostCell>) -> abi::FtHost {
    abi::FtHost {
        struct_size: std::mem::size_of::<abi::FtHost>() as u32,
        _pad: 0,
        ctx: cell.ctx(),
        image_info: cb_image_info,
        view_params: cb_view_params,
        channel_view: cb_channel_view,
        stack_name: cb_stack_name,
        stack_path: cb_stack_path,
        read_plane_f32: cb_read_plane_f32,
        read_plane_u16: cb_read_plane_u16,
        progress: cb_progress,
        log: cb_log,
        stack_info: cb_stack_info,
        stack_string: cb_stack_string,
        selection_count: cb_selection_count,
        selection_roi: cb_selection_roi,
        param_count: cb_param_count,
        param_value: cb_param_value,
        channel_lut: cb_channel_lut,
        animating: cb_animating,
        read_plane_native: cb_read_plane_native,
        read_plane_f64: cb_read_plane_f64,
        check_plane: cb_check_plane,
        selection_vertices: cb_selection_vertices,
        read_region_native: cb_read_region_native,
        read_region_f32: cb_read_region_f32,
        read_region_f64: cb_read_region_f64,
    }
}

// ------------------------------------------------------------------- sinks

/// Takes what a plugin pushes, inside the call that pushes it.
///
/// A result's planes go one of two ways. When the host the run was given
/// [streams results](HostContext::streams_results) — the app's does — each
/// plane is handed straight on to it as it arrives, and it writes the plane
/// into the result's file; nothing is kept here, and a result is never whole
/// in memory on either side. Otherwise each plane is copied here and the run
/// ends with the whole [`ImageResult`], which is what every host got before.
/// The plugin cannot tell the two apart, and does not need to: in both, the
/// plane is the host's before `push_plane` returns.
#[derive(Default)]
struct ResultSink {
    width: u32,
    height: u32,
    channels: usize,
    slices: usize,
    frames: usize,
    pixel_type: Option<PixelType>,
    name: String,
    /// The planes, kept when the host does not stream. Empty when it does.
    planes: Vec<PlaneData>,
    /// The run's [`HostCell`], when its host streams results: pushed planes
    /// go to `inner` rather than into `planes`. The same pointer the host
    /// table's `ctx` is, so the two never hold competing borrows of it.
    stream: Option<std::ptr::NonNull<std::ffi::c_void>>,
    /// Planes pushed so far, whichever way they went.
    pushed: usize,
    /// Whether the streaming host has been told of the result. Not at
    /// `begin_image`, but at the first plane: a plugin may declare again
    /// until then, and the colours and names it describes the result with
    /// usually follow `begin_image`, so the host is told the result once,
    /// whole. A description that changes after that is passed on as it
    /// arrives (see [`restate`]).
    begun: bool,
    kind: Option<abi::FtOutcomeKind>,
    text: String,
    problem: Option<String>,
    /// What an importer said about the file it parsed. `None` when the plugin
    /// did not say, which is the normal case for a filter.
    info: Option<StackInfo>,
    /// Per-channel colours, by index. Sparse: a plugin may colour some
    /// channels and leave the rest to the host.
    colors: std::collections::BTreeMap<u64, [u8; 3]>,
    /// Per-channel names, by index, kept with `info` — see [`Self::take_info`].
    names: std::collections::BTreeMap<u64, String>,
    /// Full tables supplied for result channels. Unlike `colors`, these retain
    /// non-ramp tables such as Fire or a segmentation palette.
    luts: std::collections::BTreeMap<u64, Lut>,
    /// Completed non-streamed members of a multi-document outcome.
    documents: Vec<DocumentResult>,
    /// The chart being declared, once `begin_plot` has been called.
    plot: Option<PlotSink>,
    /// The animation being declared, once `set_animation` has been called.
    animation: Option<Animation>,
    /// The table being declared, once `begin_table` has been called.
    table: Option<TableSink>,
}

/// A table, accumulating: what `begin_table` named, the columns pushed so
/// far, and whether `end_table` closed it.
struct TableSink {
    table: Table,
    ended: bool,
    /// Cells copied so far, against [`MAX_TABLE_CELLS`].
    cells: u64,
    /// Bytes of text copied so far, against [`MAX_TABLE_TEXT`].
    text: u64,
}

/// More columns than any table anyone reads; bounds a runaway loop a column
/// at a time, as [`MAX_SERIES`] does a plot's series.
const MAX_TABLE_COLUMNS: usize = 4096;

/// Cells in a whole table, across every column: 256 MiB of numbers. Room
/// for ImageJ's eleven measurement columns over three million rows — a
/// hundred regions over thirty thousand planes — and far short of a plugin
/// that has started allocating by mistake. (Such a table takes seconds to
/// save as CSV — a million rows of ten columns took 0.9 s in a release build
/// — which the app does on a worker.)
const MAX_TABLE_CELLS: u64 = 1 << 25;

/// Bytes of text in a whole table, across every text cell: 256 MiB, room for
/// a label of eighty characters on each of three million rows.
const MAX_TABLE_TEXT: u64 = 1 << 28;

/// A chart, accumulating. Separate from the image fields above because a run
/// produces one or the other, never both, and sharing a `name` between them
/// would let a plugin declare an image and finish it as a plot.
struct PlotSink {
    title: String,
    x_label: String,
    y_label: String,
    x_start: f64,
    x_step: f64,
    wants: SelectionKind,
    series: Vec<Series>,
    /// Points pushed so far, against [`MAX_PLOT_VALUES`].
    values: u64,
}

/// More curves than any legend can carry, and more than any plugin means to
/// push. Bounds a runaway loop one series at a time.
const MAX_SERIES: usize = 4096;

/// Points in a whole chart, across every series. Ten times past the largest
/// plot anyone draws — fifty thousand timepoints across thirty regions — and
/// far short of a plugin that has started allocating by mistake.
const MAX_PLOT_VALUES: u64 = 1 << 24;

unsafe extern "C" fn sink_begin(
    ctx: *mut std::ffi::c_void,
    width: u32,
    height: u32,
    channels: u64,
    slices: u64,
    frames: u64,
    pixel_type: abi::FtPixelType,
    name: abi::FtStr,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<ResultSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // A declared size that cannot exist must be refused before anything is
        // allocated from it.
        let px = (width as u64).checked_mul(height as u64);
        let planes = channels
            .checked_mul(slices)
            .and_then(|v| v.checked_mul(frames));
        let (Some(px), Some(planes)) = (px, planes) else {
            s.problem = Some("the plugin declared an impossible result size".into());
            return abi::FtStatus::BadArgument;
        };
        if width == 0 || height == 0 || planes == 0 {
            s.problem = Some("the plugin declared an empty result".into());
            return abi::FtStatus::BadArgument;
        }
        // 16 Gsamples is far past any real image and short of overflowing.
        if px.saturating_mul(planes) > (1u64 << 34) {
            s.problem = Some("the plugin declared a result too large to be real".into());
            return abi::FtStatus::BadArgument;
        }
        // Declaring again before any plane only restates the result. After
        // one, it would be a second result the first's planes belong to.
        if s.pushed > 0 {
            s.problem = Some(super::result::SECOND_RESULT.into());
            return abi::FtStatus::BadArgument;
        }
        s.width = width;
        s.height = height;
        s.channels = channels as usize;
        s.slices = slices as usize;
        s.frames = frames as usize;
        s.pixel_type = Some(match pixel_type {
            abi::FtPixelType::U8 => PixelType::U8,
            abi::FtPixelType::U16 => PixelType::U16,
            abi::FtPixelType::F32 => PixelType::F32,
            // Signed samples travel in the unsigned lane as raw bits — see
            // `PlaneData` — so the declaration is kept and `push_plane` below
            // reads the same sixteen bits as `u16`. The writer then emits them
            // as `SampleType::I16`, which is the same bit pattern again.
            abi::FtPixelType::I16 => PixelType::I16,
            // And the same for 32 bits, in the `U32` lane.
            abi::FtPixelType::U32 => PixelType::U32,
            abi::FtPixelType::I32 => PixelType::I32,
            abi::FtPixelType::F64 => PixelType::F64,
            other => {
                s.problem = Some(format!(
                    "the plugin declared a sample format this version of \
                     FastTIFF does not know ({other:?})"
                ));
                return abi::FtStatus::BadArgument;
            }
        });
        s.name = name.as_str().unwrap_or("plugin result").to_string();
        s.planes.clear();
        abi::FtStatus::Ok
    })
}

unsafe extern "C" fn sink_push_plane(
    ctx: *mut std::ffi::c_void,
    data: *const std::ffi::c_void,
    len: u64,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<ResultSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        let Some(ty) = s.pixel_type else {
            s.problem = Some("the plugin pushed a plane before declaring the result".into());
            return abi::FtStatus::BadArgument;
        };
        let want = s.width as u64 * s.height as u64;
        if data.is_null() || len != want {
            s.problem = Some(format!(
                "the plugin pushed a plane of {len} samples where {want} were declared"
            ));
            return abi::FtStatus::BadArgument;
        }
        let expect = s.channels.max(1) * s.slices.max(1) * s.frames.max(1);
        if s.pushed >= expect {
            s.problem = Some(format!(
                "the plugin pushed more than the {expect} planes it declared"
            ));
            return abi::FtStatus::BadArgument;
        }
        let n = len as usize;
        // Borrowed for this call only: the plugin's memory is not the host's
        // to hold on to. U16 and I16 are both sixteen bits in the `U16` lane,
        // U32 and I32 thirty-two in `U32`; which of them they mean is what the
        // declared `pixel_type` says.
        let plane = match ty {
            PixelType::U8 => pushed(data, n).map(PlaneRef::U8),
            PixelType::U16 | PixelType::I16 => pushed(data, n).map(PlaneRef::U16),
            PixelType::F32 => pushed(data, n).map(PlaneRef::F32),
            PixelType::U32 | PixelType::I32 => pushed(data, n).map(PlaneRef::U32),
            PixelType::F64 => pushed(data, n).map(PlaneRef::F64),
        };
        let Some(plane) = plane else {
            s.problem = Some(format!(
                "the plugin pushed a plane at an address not aligned for {ty:?} samples"
            ));
            return abi::FtStatus::BadArgument;
        };
        match s.stream {
            // Straight on to the host, which writes it and is done with it
            // before this returns — no copy here, and nothing kept.
            Some(cell) => {
                // SAFETY: the run's own gated `HostCell`, alive for the whole
                // call (see `LoadedPlugin::run`), and entered like any host
                // callback: a push made while another thread of the plugin is
                // inside a host call is refused rather than sharing the host.
                let Some(mut cell) = enter::<HostCell>(cell.as_ptr()) else {
                    return abi::FtStatus::Error;
                };
                let host = &mut *cell.inner;
                if !s.begun {
                    if let Err(e) = host.begin_image(&s.spec()) {
                        s.problem = Some(format!("the result could not be started: {e}"));
                        return abi::FtStatus::Error;
                    }
                    s.begun = true;
                }
                if let Err(e) = host.push_plane(plane) {
                    s.problem = Some(format!("plane {} of the result: {e}", s.pushed));
                    return abi::FtStatus::Error;
                }
            }
            // Copied, inside the call.
            None => s.planes.push(plane.to_plane_data()),
        }
        s.pushed += 1;
        abi::FtStatus::Ok
    })
}

/// Pass a change to the result's description on to a streaming host that has
/// already begun writing it — a colour, a name or metadata set after the
/// first plane, which the C contract has always allowed. The host writes the
/// description when it finishes the file, so what is said last is what the
/// file says. Nothing to do otherwise: a host that has not begun is told the
/// whole description at the first plane, and one that does not stream gets
/// it with the planes at the end.
///
/// # Safety
/// `s.stream`, when set, must be the run's gated `HostCell`, alive for the
/// call.
unsafe fn restate(s: &mut ResultSink) -> abi::FtStatus {
    let (Some(cell), true) = (s.stream, s.begun) else {
        return abi::FtStatus::Ok;
    };
    let Some(mut cell) = enter::<HostCell>(cell.as_ptr()) else {
        return abi::FtStatus::Error;
    };
    match cell.inner.describe_image(&s.spec()) {
        Ok(()) => abi::FtStatus::Ok,
        Err(e) => {
            s.problem = Some(format!("the result's description was refused: {e}"));
            abi::FtStatus::Error
        }
    }
}

unsafe extern "C" fn sink_begin_plot(
    ctx: *mut std::ffi::c_void,
    title: abi::FtStr,
    x_label: abi::FtStr,
    y_label: abi::FtStr,
    x_start: f64,
    x_step: f64,
    wants: abi::FtSelectionKind,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<ResultSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // An axis that is not a number cannot be drawn against, and every
        // point would land at the same non-place — a chart that looks empty
        // rather than wrong. Refused where it can still be explained.
        if !x_start.is_finite() || !x_step.is_finite() {
            s.problem = Some("the plugin declared a plot whose x axis is not a number".into());
            return abi::FtStatus::BadArgument;
        }
        s.plot = Some(PlotSink {
            title: title.as_str().unwrap_or("Plot").to_string(),
            x_label: x_label.as_str().unwrap_or("").to_string(),
            y_label: y_label.as_str().unwrap_or("").to_string(),
            x_start,
            x_step,
            // A tool from a newer ABI: offering none is the only honest
            // answer, since this host has no idea what the gesture would be.
            // The chart still draws; it just will not be recomputed.
            wants: match wants {
                abi::FtSelectionKind::Regions => SelectionKind::Regions,
                _ => SelectionKind::None,
            },
            series: Vec::new(),
            values: 0,
        });
        abi::FtStatus::Ok
    })
}

unsafe extern "C" fn sink_push_series(
    ctx: *mut std::ffi::c_void,
    label: abi::FtStr,
    values: *const f32,
    len: u64,
    color: u32,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<ResultSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        let Some(p) = s.plot.as_mut() else {
            s.problem = Some("the plugin pushed a series before declaring the plot".into());
            return abi::FtStatus::BadArgument;
        };
        if p.series.len() >= MAX_SERIES {
            s.problem = Some(format!("the plugin pushed more than {MAX_SERIES} series"));
            return abi::FtStatus::BadArgument;
        }
        p.values = p.values.saturating_add(len);
        if p.values > MAX_PLOT_VALUES {
            s.problem = Some("the plugin declared a plot too large to be real".into());
            return abi::FtStatus::BadArgument;
        }
        // A series may legitimately be empty — a region the plugin measured
        // nothing in — and then the pointer is never read, exactly as an empty
        // `FtStr`'s is not.
        let v = if len == 0 {
            Vec::new()
        } else if values.is_null() {
            s.problem = Some("the plugin pushed a series with no values behind it".into());
            return abi::FtStatus::BadArgument;
        } else {
            // Copied here, inside the call: the plugin's memory is not the
            // host's to hold on to.
            std::slice::from_raw_parts(values, len as usize).to_vec()
        };
        p.series.push(Series {
            label: label.as_str().unwrap_or("").to_string(),
            values: v,
            // Every value in `0x00RRGGBB` is a colour; only the sentinel is
            // not, so anything else is taken at face value.
            color: (color != abi::FT_COLOR_NONE).then_some([
                (color >> 16) as u8,
                (color >> 8) as u8,
                color as u8,
            ]),
        });
        abi::FtStatus::Ok
    })
}

unsafe extern "C" fn sink_set_outcome(
    ctx: *mut std::ffi::c_void,
    kind: abi::FtOutcomeKind,
    text: abi::FtStr,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<ResultSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        s.kind = Some(kind);
        s.text = text.as_str().unwrap_or("").to_string();
        abi::FtStatus::Ok
    })
}

unsafe extern "C" fn sink_set_channel_lut(
    ctx: *mut std::ffi::c_void,
    index: u64,
    data: *const u8,
    len: u64,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<ResultSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        if index > 4096 {
            return abi::FtStatus::OutOfRange;
        }
        if data.is_null() || len != abi::FT_LUT_BYTES {
            s.problem = Some("the plugin supplied a lookup table of the wrong size".into());
            return abi::FtStatus::BadArgument;
        }
        let data = std::slice::from_raw_parts(data, len as usize);
        let (rgb, rest) = data.as_chunks::<3>();
        debug_assert!(rest.is_empty());
        let mut lut = [[0u8; 3]; 256];
        for (out, rgb) in lut.iter_mut().zip(rgb) {
            *out = [rgb[0], rgb[1], rgb[2]];
        }
        s.luts.insert(index, lut);
        abi::FtStatus::Ok
    })
}

unsafe extern "C" fn sink_finish_document(ctx: *mut std::ffi::c_void) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<ResultSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        match s.finish_document() {
            Ok(()) => abi::FtStatus::Ok,
            Err(e) => {
                s.problem = Some(e.to_string());
                abi::FtStatus::BadArgument
            }
        }
    })
}

unsafe extern "C" fn sink_set_info(
    ctx: *mut std::ffi::c_void,
    info: *const abi::FtStackInfo,
    unit: abi::FtStr,
    description: abi::FtStr,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<ResultSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // Checked before the reference is formed; see `add_plugin_cb`.
        if !abi::fits(info) {
            return abi::FtStatus::BadArgument;
        }
        let i = &*info;
        let opt = |flag: u32, v: f64| (i.present & flag != 0).then_some(v);
        let text = |s: abi::FtStr| s.as_str().filter(|v| !v.is_empty()).map(|v| v.to_string());
        s.info = Some(StackInfo {
            // The host fills in the name and path: it knows which file it asked
            // for, and a plugin naming a *different* one is not something to
            // take at face value.
            name: String::new(),
            path: None,
            mode: match i.mode {
                1 => fasttiff_plugin_api::DisplayMode::Composite,
                2 => fasttiff_plugin_api::DisplayMode::Color,
                _ => fasttiff_plugin_api::DisplayMode::Grayscale,
            },
            unit: text(unit),
            spacing: fasttiff_plugin_api::Spacing {
                x: opt(abi::FT_HAS_SPACING_X, i.spacing_x),
                y: opt(abi::FT_HAS_SPACING_Y, i.spacing_y),
                z: opt(abi::FT_HAS_SPACING_Z, i.spacing_z),
            },
            frame_interval_s: opt(abi::FT_HAS_FRAME_INTERVAL, i.frame_interval_s),
            channel_names: Vec::new(),
            calibration: (i.present & abi::FT_HAS_CALIBRATION != 0)
                .then_some((i.calibration_offset, i.calibration_scale)),
            description: text(description),
        });
        restate(&mut s)
    })
}

unsafe extern "C" fn sink_set_channel(
    ctx: *mut std::ffi::c_void,
    index: u64,
    _name: abi::FtStr,
    rgb: u32,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<ResultSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // More channels than any real image, so a runaway loop cannot fill
        // memory one entry at a time.
        if index > 4096 {
            return abi::FtStatus::OutOfRange;
        }
        s.colors
            .insert(index, [(rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8]);
        restate(&mut s)
    })
}

unsafe extern "C" fn sink_set_channel_name(
    ctx: *mut std::ffi::c_void,
    index: u64,
    name: abi::FtStr,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<ResultSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // The same bound as a colour, for the same reason.
        if index > 4096 {
            return abi::FtStatus::OutOfRange;
        }
        let Some(n) = name.as_str() else {
            s.problem = Some("the plugin named a channel with something that is not text".into());
            return abi::FtStatus::BadArgument;
        };
        s.names.insert(index, n.to_string());
        restate(&mut s)
    })
}

unsafe extern "C" fn sink_set_animation(
    ctx: *mut std::ffi::c_void,
    fps: f32,
    output: u32,
    path: abi::FtStr,
    poses: *const f32,
    pose_count: u64,
    floats_per_pose: u64,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<ResultSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // A stride shorter than a rotation cannot hold one, and a longer one
        // is a newer minor's pose with fields this host steps over. Bounded
        // too, so a corrupt stride cannot turn a few poses into gigabytes.
        if !(abi::FT_POSE_FLOATS..=64).contains(&floats_per_pose) {
            s.problem = Some(format!(
                "the plugin declared an animation with {floats_per_pose} numbers per \
                 pose, where this version of FastTIFF reads {}",
                abi::FT_POSE_FLOATS
            ));
            return abi::FtStatus::BadArgument;
        }
        // Refused before anything is copied: the count is the plugin's word,
        // and the copy below is sized from it.
        if pose_count == 0 || pose_count > Animation::MAX_POSES as u64 {
            s.problem = Some(format!(
                "the plugin declared an animation of {pose_count} poses; one needs \
                 between 1 and {}",
                Animation::MAX_POSES
            ));
            return abi::FtStatus::BadArgument;
        }
        if poses.is_null() {
            s.problem = Some("the plugin declared an animation with no poses behind it".into());
            return abi::FtStatus::BadArgument;
        }
        let save = || AnimationOutput::SaveTiff {
            path: path.as_str().unwrap_or("").to_string(),
        };
        let (output, resolution) = match output {
            abi::FT_ANIMATION_NEW_WINDOW => (AnimationOutput::NewWindow, MovieResolution::Max),
            abi::FT_ANIMATION_NEW_WINDOW_VIEW_SIZE => {
                (AnimationOutput::NewWindow, MovieResolution::Window)
            }
            abi::FT_ANIMATION_PLAY => (AnimationOutput::Play, MovieResolution::Max),
            abi::FT_ANIMATION_SAVE_TIFF => (save(), MovieResolution::Max),
            abi::FT_ANIMATION_SAVE_TIFF_WINDOW => (save(), MovieResolution::Window),
            // A destination from a newer ABI. Playing it instead would do
            // something the user did not ask for; saying so does not.
            other => {
                s.problem = Some(format!(
                    "the plugin asked for its animation to go somewhere this version \
                     of FastTIFF does not know ({other}); the plugin needs a newer FastTIFF"
                ));
                return abi::FtStatus::BadArgument;
            }
        };
        // Copied here, inside the call: the plugin's memory is not the host's
        // to hold on to. Only the first nine numbers of each pose are this
        // minor's; the rest are stepped over.
        let all = std::slice::from_raw_parts(poses, (pose_count * floats_per_pose) as usize);
        let poses = all
            .chunks_exact(floats_per_pose as usize)
            .map(|f| {
                Pose::from_matrix([[f[0], f[1], f[2]], [f[3], f[4], f[5]], [f[6], f[7], f[8]]])
            })
            .collect();
        let mut animation = Animation::new(poses, fps).resolution(resolution);
        animation.output = output;
        s.animation = Some(animation);
        abi::FtStatus::Ok
    })
}

unsafe extern "C" fn sink_begin_table(
    ctx: *mut std::ffi::c_void,
    title: abi::FtStr,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<ResultSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // One table a run. A second would be a second result, which no
        // outcome carries — and a host that kept the last would throw the
        // first away without a word.
        if s.table.is_some() {
            return s.refuse_table("the plugin began a second table; a run returns one");
        }
        let Some(title) = title.as_str() else {
            return s.refuse_table("the plugin titled its table with something that is not text");
        };
        s.table = Some(TableSink {
            table: Table::new(title),
            ended: false,
            cells: 0,
            text: 0,
        });
        abi::FtStatus::Ok
    })
}

unsafe extern "C" fn sink_push_column_f64(
    ctx: *mut std::ffi::c_void,
    name: abi::FtStr,
    unit: abi::FtStr,
    values: *const f64,
    len: u64,
) -> abi::FtStatus {
    push_column(ctx, name, unit, len, |_, n, _| {
        copied(values, n).map(ColumnData::F64)
    })
}

unsafe extern "C" fn sink_push_column_i64(
    ctx: *mut std::ffi::c_void,
    name: abi::FtStr,
    unit: abi::FtStr,
    values: *const i64,
    len: u64,
) -> abi::FtStatus {
    push_column(ctx, name, unit, len, |_, n, _| {
        copied(values, n).map(ColumnData::I64)
    })
}

unsafe extern "C" fn sink_push_column_str(
    ctx: *mut std::ffi::c_void,
    name: abi::FtStr,
    unit: abi::FtStr,
    values: *const abi::FtStr,
    len: u64,
) -> abi::FtStatus {
    push_column(ctx, name, unit, len, |t, n, name| {
        // SAFETY: the plugin's `n` cells, under `push_column_str`'s contract;
        // `pushed` checks they are aligned before a slice is made of them.
        let cells = match n {
            0 => &[][..],
            _ if values.is_null() => return Err(NO_VALUES.into()),
            _ => unsafe { pushed::<abi::FtStr>(values.cast(), n) }.ok_or(MISALIGNED_COLUMN)?,
        };
        let mut out = Vec::with_capacity(n);
        for (row, cell) in cells.iter().enumerate() {
            // Counted before a cell is read, so a cell claiming a gigabyte is
            // refused rather than copied.
            t.text = t.text.saturating_add(cell.len);
            if t.text > MAX_TABLE_TEXT {
                return Err(too_much_text());
            }
            // SAFETY: the cell is the plugin's, valid for this call.
            match unsafe { cell.as_str() } {
                Some(v) => out.push(v.to_string()),
                None => return Err(format!("row {row} of the column \"{name}\" is not text")),
            }
        }
        Ok(ColumnData::Str(out))
    })
}

unsafe extern "C" fn sink_end_table(ctx: *mut std::ffi::c_void) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<ResultSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        let why = match s.table.as_mut() {
            Some(t) if !t.ended => {
                t.ended = true;
                return abi::FtStatus::Ok;
            }
            Some(_) => "the plugin ended its table twice",
            None => "the plugin ended a table it never began",
        };
        s.refuse_table(why)
    })
}

/// Why a column was refused, for the reasons every kind of column shares.
const NO_VALUES: &str = "the plugin pushed a column with no values behind it";
const MISALIGNED_COLUMN: &str =
    "the plugin pushed a column at an address not aligned for its values";

/// Why a table past [`MAX_TABLE_CELLS`] was refused, naming the limit: a real
/// measurement can reach it, and is owed more than "too large".
fn too_many_cells() -> String {
    format!(
        "the plugin's table has more than {} cells, the most a plugin may return",
        grouped(MAX_TABLE_CELLS)
    )
}

/// Why a table past [`MAX_TABLE_TEXT`] was refused.
fn too_much_text() -> String {
    format!(
        "the plugin's table has more than {} MiB of text, the most a plugin may return",
        MAX_TABLE_TEXT >> 20
    )
}

/// `33554432` -> `"33,554,432"`.
fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, d) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(d);
    }
    out
}

/// Take one column, under the rules every kind shares: a table begun and not
/// yet ended, a name and a unit that are text, as many values as the columns
/// before it, and room left for them. `copy` copies the plugin's `n` values
/// once all that holds, given the table and the column's name, and says why
/// when it cannot.
///
/// # Safety
/// `ctx` must be the run's gated [`ResultSink`], and `copy` must read only
/// what the callback's contract lets it.
unsafe fn push_column(
    ctx: *mut std::ffi::c_void,
    name: abi::FtStr,
    unit: abi::FtStr,
    len: u64,
    copy: impl FnOnce(&mut TableSink, usize, &str) -> Result<ColumnData, String>,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<ResultSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        match take_column(&mut s, name, unit, len, copy) {
            Ok(()) => abi::FtStatus::Ok,
            Err(why) => s.refuse_table(why),
        }
    })
}

/// [`push_column`]'s checks and copy, the reason for a refusal returned.
///
/// # Safety
/// As [`push_column`]: `name` and `unit` are the plugin's, valid for the call.
unsafe fn take_column(
    s: &mut ResultSink,
    name: abi::FtStr,
    unit: abi::FtStr,
    len: u64,
    copy: impl FnOnce(&mut TableSink, usize, &str) -> Result<ColumnData, String>,
) -> Result<(), String> {
    let Some(t) = s.table.as_mut() else {
        return Err("the plugin pushed a column before declaring the table".into());
    };
    if t.ended {
        return Err("the plugin pushed a column after ending its table".into());
    }
    if t.table.columns.len() >= MAX_TABLE_COLUMNS {
        return Err(format!(
            "the plugin pushed more than {MAX_TABLE_COLUMNS} columns"
        ));
    }
    let (Some(name), Some(unit)) = (name.as_str(), unit.as_str()) else {
        return Err(
            "the plugin named a column, or its unit, with something that is not text".into(),
        );
    };
    // The first column says how many rows there are; `Table::validate`'s
    // words for one that disagrees.
    let rows = t.table.rows() as u64;
    if !t.table.columns.is_empty() && len != rows {
        return Err(format!(
            "column \"{name}\" has {len} values where the table has {rows} rows"
        ));
    }
    // Refused before anything is copied: the length is the plugin's word,
    // and the copy is sized from it.
    t.cells = t.cells.saturating_add(len);
    if t.cells > MAX_TABLE_CELLS {
        return Err(too_many_cells());
    }
    let data = copy(t, len as usize, name)?;
    t.table.columns.push(Column {
        name: name.to_string(),
        unit: unit.to_string(),
        data,
    });
    Ok(())
}

/// The plugin's `n` values at `values`, copied: none when `n` is zero, with
/// the pointer never read, and a refusal when there are some and it is null
/// or misaligned.
///
/// # Safety
/// When `values` passes those checks, it must point at `n` initialised `T`s,
/// `n` of which fit in `isize` bytes, as `push_column_f64` states.
unsafe fn copied<T: Copy>(values: *const T, n: usize) -> Result<Vec<T>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if values.is_null() {
        return Err(NO_VALUES.into());
    }
    // SAFETY: non-null, and `pushed` checks the alignment; the rest is the
    // caller's.
    unsafe { pushed::<T>(values.cast(), n) }
        .map(<[T]>::to_vec)
        .ok_or_else(|| MISALIGNED_COLUMN.into())
}

fn sink_table(sink: &Gated<ResultSink>) -> abi::FtSink {
    abi::FtSink {
        struct_size: std::mem::size_of::<abi::FtSink>() as u32,
        _pad: 0,
        ctx: sink.ctx(),
        begin_image: sink_begin,
        push_plane: sink_push_plane,
        set_outcome: sink_set_outcome,
        set_info: sink_set_info,
        set_channel: sink_set_channel,
        begin_plot: sink_begin_plot,
        push_series: sink_push_series,
        set_channel_name: sink_set_channel_name,
        set_animation: sink_set_animation,
        set_channel_lut: sink_set_channel_lut,
        finish_document: sink_finish_document,
        begin_table: sink_begin_table,
        push_column_f64: sink_push_column_f64,
        push_column_i64: sink_push_column_i64,
        push_column_str: sink_push_column_str,
        end_table: sink_end_table,
    }
}

impl ResultSink {
    /// Refuse a table call, keeping the first reason: a plugin that goes on
    /// past a refusal is refused again for what followed from it — an
    /// `end_table` after a refused `begin_table` ends "a table it never
    /// began" — and the user is owed the cause.
    fn refuse_table(&mut self, why: impl Into<String>) -> abi::FtStatus {
        self.problem.get_or_insert_with(|| why.into());
        abi::FtStatus::BadArgument
    }

    /// Dense tables up to the highest declared result channel.
    fn result_luts(&self) -> Vec<Lut> {
        match self.luts.keys().next_back() {
            Some(&highest) => (0..=highest)
                .map(|i| self.luts.get(&i).copied().unwrap_or([[0; 3]; 256]))
                .collect(),
            None => Vec::new(),
        }
    }

    /// Forget one completed image's declaration so the next one starts clean.
    fn clear_image(&mut self) {
        self.width = 0;
        self.height = 0;
        self.channels = 0;
        self.slices = 0;
        self.frames = 0;
        self.pixel_type = None;
        self.name.clear();
        self.planes.clear();
        self.pushed = 0;
        self.begun = false;
        self.info = None;
        self.colors.clear();
        self.names.clear();
        self.luts.clear();
    }

    /// Finish one member of a multi-document outcome. The writer is closed at
    /// this boundary, so each channel owns an independent finished TIFF before
    /// the plugin starts the next one.
    fn finish_document(&mut self) -> Result<(), PluginError> {
        let spec = self.spec();
        spec.validate()?;
        if Some(self.pushed) != spec.plane_count() {
            return Err(spec.count_mismatch(self.pushed));
        }
        let luts = self.result_luts();
        if !luts.is_empty() && luts.len() != spec.channels.max(1) {
            return Err(PluginError::failed(
                "the plugin supplied lookup tables for only some result channels",
            ));
        }
        if let Some(cell) = self.stream {
            // The sink holds the run's gated host cell, live for this call;
            // entering it keeps the callback lane exclusive.
            let Some(mut cell) = (unsafe { enter::<HostCell>(cell.as_ptr()) }) else {
                return Err(PluginError::failed(CONCURRENT_CALLS));
            };
            cell.inner.set_result_luts(luts)?;
            cell.inner.finish_document()?;
        } else {
            let image = spec.with_planes(std::mem::take(&mut self.planes));
            image.validate()?;
            self.documents.push(DocumentResult { image, luts });
        }
        self.clear_image();
        Ok(())
    }
    /// The result's metadata, with the channel names it was given.
    ///
    /// A name lives in `StackInfo::channel_names`, so it is kept only where
    /// there is a `StackInfo` to keep it in — what `set_info` declared. Making
    /// one up to hold a name would also make up a display mode, and a
    /// multi-channel result that declares nothing is composited, where an
    /// invented default would show it in grey.
    ///
    /// Dense up to the highest index named, an unnamed channel in between kept
    /// as an empty string, so the list arrives as the plugin had it.
    fn take_info(&mut self) -> Option<StackInfo> {
        let info = self.info_with_names();
        self.info = None;
        info
    }

    /// [`take_info`](Self::take_info), leaving it in place.
    fn info_with_names(&self) -> Option<StackInfo> {
        let mut info = self.info.clone()?;
        if let Some(&highest) = self.names.keys().next_back() {
            info.channel_names = (0..=highest)
                .map(|i| self.names.get(&i).cloned().unwrap_or_default())
                .collect();
        }
        Some(info)
    }

    /// The result as declared so far: `begin_image`'s shape, and the colours,
    /// metadata and names that came with it.
    fn spec(&self) -> ImageSpec {
        // Dense, up to the highest channel the plugin coloured: the result
        // carries a colour per channel or none at all, and a half-filled list
        // would silently mean "black" for the rest.
        let channel_colors = match self.colors.keys().next_back() {
            Some(&highest) => (0..=highest)
                .map(|i| {
                    self.colors
                        .get(&i)
                        .copied()
                        .unwrap_or_else(|| fast_tiff_lib::metadata::composite_color(i as usize))
                })
                .collect(),
            None => Vec::new(),
        };
        ImageSpec {
            width: self.width,
            height: self.height,
            channels: self.channels,
            slices: self.slices,
            frames: self.frames,
            pixel_type: self.pixel_type.unwrap_or(PixelType::U16),
            channel_colors,
            // What the plugin said about its own result, when it said
            // anything. An importer has already taken this (see
            // `LoadedImporter::import`, which does so explicitly *before*
            // calling `finish`), so this is a filter's metadata and nothing
            // else — the calibration a geometry-preserving filter carried over
            // from its source.
            metadata: self.info_with_names(),
            name: self.name.clone(),
        }
    }

    /// Turn what was pushed into an outcome, or say what was wrong with it.
    fn finish(self, name: &str) -> Result<Outcome, PluginError> {
        if let Some(p) = self.problem {
            return Err(PluginError::failed(p));
        }
        let Some(kind) = self.kind else {
            return Err(PluginError::failed(format!(
                "{name} returned without saying what to do with its result"
            )));
        };
        match kind {
            abi::FtOutcomeKind::Nothing => Ok(Outcome::Nothing),
            abi::FtOutcomeKind::Message => Ok(Outcome::Message(self.text)),
            abi::FtOutcomeKind::Plot => {
                let Some(p) = self.plot else {
                    return Err(PluginError::failed(format!(
                        "{name} asked for a plot to be shown without declaring one"
                    )));
                };
                Ok(Outcome::Plot(Box::new(Plot {
                    title: p.title,
                    x_label: p.x_label,
                    y_label: p.y_label,
                    x_start: p.x_start,
                    x_step: p.x_step,
                    series: p.series,
                    wants: p.wants,
                })))
            }
            abi::FtOutcomeKind::Animate => {
                let Some(animation) = self.animation else {
                    return Err(PluginError::failed(format!(
                        "{name} asked for an animation to be played without declaring one"
                    )));
                };
                // Checked here as an image is, whatever the plugin checked on
                // its side: a host that drew a skewed pose would show the
                // volume distorted and blame nobody.
                animation.validate()?;
                Ok(Outcome::Animate(Box::new(animation)))
            }
            abi::FtOutcomeKind::StopAnimation => Ok(Outcome::StopAnimation),
            abi::FtOutcomeKind::SelectRegion => Ok(Outcome::SelectRegion { prompt: self.text }),
            abi::FtOutcomeKind::Table => match self.table {
                Some(t) if t.ended => {
                    // Every column was held to the first one's length as it
                    // came; checked whole here as an image is, whatever the
                    // plugin checked on its side.
                    t.table.validate().map_err(PluginError::failed)?;
                    Ok(Outcome::Table(t.table))
                }
                Some(_) => Err(PluginError::failed(format!(
                    "{name} asked for its table to be shown without ending it"
                ))),
                None => Err(PluginError::failed(format!(
                    "{name} asked for a table to be shown without declaring one"
                ))),
            },
            abi::FtOutcomeKind::NewDocuments => {
                if self.pushed != 0 || self.pixel_type.is_some() {
                    return Err(PluginError::failed(
                        "the plugin ended multiple documents without finishing the last one",
                    ));
                }
                if self.stream.is_some() {
                    return Ok(Outcome::Streamed {
                        target: StreamTarget::NewDocuments,
                    });
                }
                if self.documents.is_empty() {
                    return Err(PluginError::failed(
                        "the plugin asked to open several documents but supplied none",
                    ));
                }
                Ok(Outcome::NewDocuments(self.documents))
            }
            abi::FtOutcomeKind::NewDocument
            | abi::FtOutcomeKind::SaveToFile
            | abi::FtOutcomeKind::ReplaceDocument => {
                let spec = self.spec();
                // Streamed: the planes are the host's already, so all there is
                // to check is that they all came — in the words a kept result
                // that miscounted gets — and say where they go.
                if self.stream.is_some() {
                    spec.validate()?;
                    if Some(self.pushed) != spec.plane_count() {
                        return Err(spec.count_mismatch(self.pushed));
                    }
                    return Ok(Outcome::Streamed {
                        target: match kind {
                            abi::FtOutcomeKind::NewDocument => StreamTarget::NewDocument,
                            abi::FtOutcomeKind::ReplaceDocument => StreamTarget::ReplaceDocument,
                            _ => StreamTarget::SaveToFile { path: self.text },
                        },
                    });
                }
                let image = spec.with_planes(self.planes);
                // The plugin may simply have pushed too few planes; the host
                // checks rather than trusting the declaration.
                image.validate()?;
                match kind {
                    abi::FtOutcomeKind::NewDocument => Ok(Outcome::NewDocument(Box::new(image))),
                    abi::FtOutcomeKind::ReplaceDocument => {
                        Ok(Outcome::ReplaceDocument(Box::new(image)))
                    }
                    _ => Ok(Outcome::SaveToFile {
                        image: Box::new(image),
                        path: self.text,
                    }),
                }
            }
            // A kind from a newer ABI. The plugin did the work and expects
            // something to happen to the result; quietly doing nothing would
            // look like a plugin that silently fails.
            other => Err(PluginError::failed(format!(
                "{name} asked for something this version of FastTIFF does not \
                 know how to do ({other:?}); the plugin needs a newer FastTIFF"
            ))),
        }
    }
}

/// Collects a plugin's declared dialog.
#[derive(Default)]
struct DeclSink {
    decls: Vec<ParamDecl>,
    /// Why a control was refused, for the user — the plugin only learns
    /// `BadArgument`, and passes that back without a reason of its own.
    problem: Option<String>,
}

impl DeclSink {
    fn refuse(&mut self, why: impl Into<String>) -> abi::FtStatus {
        self.problem.get_or_insert_with(|| why.into());
        abi::FtStatus::BadArgument
    }
}

unsafe extern "C" fn decl_push(
    ctx: *mut std::ffi::c_void,
    decl: *const abi::FtParamDecl,
) -> abi::FtStatus {
    host_guard(|| {
        let Some(mut s) = enter::<DeclSink>(ctx) else {
            return abi::FtStatus::BadArgument;
        };
        // Checked before the reference is formed; see `add_plugin_cb`.
        if !abi::fits(decl) {
            return s.refuse("its dialog declares a control older than this ABI");
        }
        let d = &*decl;
        // A dialog with thousands of controls is a runaway loop, not a dialog.
        if s.decls.len() >= 256 {
            return s.refuse("its dialog declares more than 256 controls");
        }
        let Some(key) = d.key.as_str() else {
            return s.refuse("a control in its dialog has a key that is not text");
        };
        let label = d.label.as_str().unwrap_or("").to_string();
        let help = d
            .help
            .as_str()
            .filter(|h| !h.is_empty())
            .map(|h| h.to_string());

        let mut unknown = false;
        let kind = match d.kind {
            abi::FtParamKind::Int => ParamKind::Int {
                default: d.i_default,
                min: d.i_min,
                max: d.i_max,
            },
            abi::FtParamKind::Float => ParamKind::Float {
                default: d.f_default,
                min: d.f_min,
                max: d.f_max,
            },
            abi::FtParamKind::Bool => ParamKind::Bool {
                default: d.b_default != 0,
            },
            abi::FtParamKind::Choice | abi::FtParamKind::Radio => {
                // A container can offer thousands of dataset paths in a dropdown.
                // Radio buttons are all drawn at once and keep their smaller limit.
                let limit = if d.kind == abi::FtParamKind::Choice {
                    65_536
                } else {
                    1024
                };
                if d.option_count > limit {
                    return s.refuse(format!(
                        "the choice \"{key}\" offers more than {limit} options"
                    ));
                }
                let mut options = Vec::new();
                if !d.options.is_null() {
                    for i in 0..d.option_count {
                        match (*d.options.add(i as usize)).as_str() {
                            Some(o) => options.push(o.to_string()),
                            None => {
                                return s.refuse(format!(
                                    "an option of the choice \"{key}\" is not text"
                                ))
                            }
                        }
                    }
                }
                let default = d.i_default.max(0) as usize;
                if d.kind == abi::FtParamKind::Radio {
                    ParamKind::Radio { default, options }
                } else {
                    ParamKind::Choice { default, options }
                }
            }
            abi::FtParamKind::Text => ParamKind::Text {
                default: d.s_default.as_str().unwrap_or("").to_string(),
            },
            abi::FtParamKind::Path => ParamKind::Path {
                default: d.s_default.as_str().unwrap_or("").to_string(),
                save: d.save != 0,
            },
            abi::FtParamKind::Label => ParamKind::Label,
            abi::FtParamKind::Section => ParamKind::Section,
            abi::FtParamKind::Action => ParamKind::Action,
            // A control kind from a newer ABI. Dropping it would show the user
            // a dialog quietly missing a setting the plugin expects them to
            // make; refusing the whole dialog would hide the reason. A label in
            // the control's own place says exactly what is wrong, where the
            // user is looking.
            _ => {
                unknown = true;
                ParamKind::Label
            }
        };
        // Set by the arm above rather than by comparing against the highest
        // kind this host knows. The comparison was `> Label`, and adding
        // `Section` after it would have labelled every section heading "needs
        // a newer FastTIFF" on the very host that had just learned to draw
        // one. A flag set where the decision is actually made cannot drift.
        let label = if unknown {
            format!("{label} — needs a newer FastTIFF")
        } else {
            label
        };
        s.decls.push(ParamDecl {
            key: key.to_string(),
            label,
            help,
            kind,
        });
        abi::FtStatus::Ok
    })
}

fn decl_sink_table(sink: &Gated<DeclSink>) -> abi::FtParamSink {
    abi::FtParamSink {
        struct_size: std::mem::size_of::<abi::FtParamSink>() as u32,
        _pad: 0,
        ctx: sink.ctx(),
        push: decl_push,
    }
}

/// Turn `Params` into the flat array the ABI passes.
///
/// The returned strings must outlive the borrowed `FtValue`s, so both are
/// returned together and the caller keeps them alive across the call.
fn values_to_c(params: &Params) -> (Vec<abi::FtValue>, Vec<(String, String)>) {
    let mut owned: Vec<(String, String)> = Vec::new();
    for (k, v) in params.iter() {
        let s = match v {
            ParamValue::Text(t) | ParamValue::Path(t) => t.clone(),
            _ => String::new(),
        };
        owned.push((k.to_string(), s));
    }
    let values = params
        .iter()
        .zip(owned.iter())
        .map(|((_, v), (k, s))| {
            let mut out = abi::FtValue {
                struct_size: std::mem::size_of::<abi::FtValue>() as u32,
                kind: abi::FtParamKind::Label,
                key: abi::FtStr::from_str(k),
                i: 0,
                f: 0.0,
                b: 0,
                _pad: 0,
                s: abi::FtStr::from_str(s),
            };
            match v {
                ParamValue::Int(i) => {
                    out.kind = abi::FtParamKind::Int;
                    out.i = *i;
                }
                ParamValue::Float(f) => {
                    out.kind = abi::FtParamKind::Float;
                    out.f = *f;
                }
                ParamValue::Bool(b) => {
                    out.kind = abi::FtParamKind::Bool;
                    out.b = u32::from(*b);
                }
                ParamValue::Choice(c) => {
                    out.kind = abi::FtParamKind::Choice;
                    out.i = *c as i64;
                }
                ParamValue::Text(_) => out.kind = abi::FtParamKind::Text,
                ParamValue::Path(_) => out.kind = abi::FtParamKind::Path,
            }
            out
        })
        .collect();
    (values, owned)
}

/// Read a plugin's `last_error`, defensively.
unsafe fn last_error_of(f: unsafe extern "C" fn() -> abi::FtStr, fallback: &str) -> String {
    let s = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f()))
        .ok()
        .and_then(|s| s.as_str().map(|v| v.to_string()))
        .unwrap_or_default();
    if s.trim().is_empty() {
        fallback.to_string()
    } else {
        s
    }
}

/// What to say when a plugin panicked.
///
/// The plugin's guard stores only the panic payload, because it does not know
/// its own name or which file it was loaded from; this side knows both and
/// nothing about the panic. Neither half is much use alone: "panicked" does not
/// say which of six installed plugins to remove, and the payload does not say
/// where to look. A built-in has no file, and then its name is the whole answer.
fn panic_message(name: &str, source: Option<&Path>, detail: String) -> String {
    let detail = detail.trim();
    let from = source
        .map(|s| format!(" (from {})", s.display()))
        .unwrap_or_default();
    if detail.is_empty() {
        format!("{name} panicked{from}")
    } else {
        format!("{name} panicked{from}: {detail}")
    }
}

/// What a call that did not end `Ok` means — one answer for every entry point.
///
/// This was a `match` per call site, and they had drifted apart: an importer
/// that asked for a missing plane said "failed (OutOfRange)" where a filter
/// said it was out of range, and a cancelled import said "failed (Cancelled)".
/// `cannot` is what `Unsupported` means for this kind of call, for a plugin
/// that gave no reason of its own.
///
/// A cancelled *run* does not come here: that is an outcome, not an error.
/// The other calls have no cancelled outcome to give, so an import or export
/// the user stopped is reported as one that did not happen.
///
/// # Safety
/// `last_error` must be the plugin's own entry point.
unsafe fn failure(
    status: abi::FtStatus,
    last_error: unsafe extern "C" fn() -> abi::FtStr,
    name: &str,
    source: Option<&Path>,
    cannot: &str,
) -> PluginError {
    match status {
        abi::FtStatus::Unsupported => PluginError::unsupported(last_error_of(last_error, cannot)),
        abi::FtStatus::OutOfRange => PluginError::OutOfRange(last_error_of(
            last_error,
            "asked for a plane that does not exist",
        )),
        abi::FtStatus::Cancelled => PluginError::unsupported("cancelled"),
        abi::FtStatus::Panic => {
            PluginError::failed(panic_message(name, source, last_error_of(last_error, "")))
        }
        other => PluginError::failed(last_error_of(last_error, &format!("failed ({other:?})"))),
    }
}

/// Ask for a dialog through `params`, or say why there is not one.
///
/// # Safety
/// `params` must call the plugin's own entry point with the sink it is given,
/// and `last_error` must be that plugin's.
unsafe fn ask_dialog(
    params: impl FnOnce(*const abi::FtParamSink) -> abi::FtStatus,
    last_error: unsafe extern "C" fn() -> abi::FtStr,
    name: &str,
    source: Option<&Path>,
) -> Result<Vec<ParamDecl>, PluginError> {
    let sink = Gated::new(DeclSink::default());
    let table = decl_sink_table(&sink);
    // The plugin's own shim catches its panics; this is the second line, for a
    // plugin that was not built with `fasttiff-plugin`.
    let st = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| params(&table)))
        .unwrap_or(abi::FtStatus::Panic);
    if sink.broken() {
        return Err(PluginError::failed(format!("{name} {CONCURRENT_CALLS}")));
    }
    let sink = sink.into_inner();
    if st == abi::FtStatus::Ok {
        return Ok(sink.decls);
    }
    // The host's reason, when it was the host that refused a control: the
    // plugin was only told `BadArgument`, and has nothing better to add.
    if let Some(p) = sink.problem {
        return Err(PluginError::failed(format!(
            "{name} could not declare its dialog: {p}"
        )));
    }
    Err(failure(
        st,
        last_error,
        name,
        source,
        "has no dialog for this stack",
    ))
}

/// The host table for a dialog: read-only, over a `&dyn` host, for a plugin
/// that registered at ABI minor `minor`.
///
/// `params` takes `&dyn HostContext`, but the C table is uniform over `&mut`;
/// [`ReadOnly`] is what makes the one usable as the other, and everything it
/// lets a plugin reach from here only reads.
fn with_dialog_host(
    host: &dyn HostContext,
    name: &str,
    minor: u32,
    f: impl FnOnce(&abi::FtHost) -> Result<Vec<ParamDecl>, PluginError>,
) -> Result<Vec<ParamDecl>, PluginError> {
    let mut shim = ReadOnly(host);
    // Both read `host` immutably, so they are taken before the mutable borrow
    // the cell holds for the rest of the call.
    let cell_name = host.stack_info().name.clone();
    let cell_path = host.stack_info().path.clone().unwrap_or_default();
    let cell = Gated::new(HostCell::new(&mut shim, cell_name, cell_path, minor));
    let table = host_table(&cell);
    let declared = f(&table);
    if cell.broken() {
        return Err(PluginError::failed(format!("{name} {CONCURRENT_CALLS}")));
    }
    declared
}

impl LoadedPlugin {
    /// The plugin's dialog, or why it could not declare one.
    ///
    /// The fallible form of [`Plugin::params`], which has nowhere to put a
    /// failure and answers with no controls — and a plugin with no controls is
    /// run at once, which is the wrong thing to do with one whose dialog has
    /// just failed. The app asks this instead, and stops with the reason.
    pub fn dialog(&self, host: &dyn HostContext) -> Result<Vec<ParamDecl>, PluginError> {
        with_dialog_host(host, &self.info.name, self.plugin_abi_minor, |table| {
            // SAFETY: `table` and the sink `ask_dialog` builds are locals that
            // outlive the call.
            unsafe {
                ask_dialog(
                    |sink| (self.vtable.params)(table, sink),
                    self.vtable.last_error,
                    &self.info.name,
                    self.source(),
                )
            }
        })
    }
}

impl Plugin for LoadedPlugin {
    fn info(&self) -> PluginInfo {
        self.info.clone()
    }

    /// The dialog, a failure answered with none; see [`LoadedPlugin::dialog`].
    fn params(&self, host: &dyn HostContext) -> Vec<ParamDecl> {
        self.dialog(host).unwrap_or_default()
    }

    fn run(&mut self, host: &mut dyn HostContext, params: &Params) -> Result<Outcome, PluginError> {
        let name = self.info.name.clone();
        // `_owned` holds the strings the `FtValue`s point at. The leading
        // underscore keeps it alive to the end of this scope — a bare `_` would
        // drop it here and leave every key and text value dangling for the
        // whole call.
        let (values, _owned) = values_to_c(params);
        // Both read `host` immutably, so they are taken before the
        // mutable borrow the cell holds for the rest of the call.
        let cell_name = host.stack_info().name.clone();
        let cell_path = host.stack_info().path.clone().unwrap_or_default();
        let streams = host.streams_results();
        let cell = Gated::new(HostCell::new(
            host,
            cell_name,
            cell_path,
            self.plugin_abi_minor,
        ));
        // One cell, for the host table and — when the host takes results
        // plane by plane — the result sink, which hands each plane to the same
        // host the plugin is reading from. Both reach it only through
        // `enter`, one call at a time.
        let table = host_table(&cell);
        let sink = Gated::new(ResultSink {
            stream: streams
                .then(|| std::ptr::NonNull::new(cell.ctx()))
                .flatten(),
            ..Default::default()
        });
        let sink_table = sink_table(&sink);

        // SAFETY: every pointer handed over refers to a local that outlives
        // this call, and the plugin copies nothing it is not given.
        let st = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            (self.vtable.run)(
                &table,
                if values.is_empty() {
                    std::ptr::null()
                } else {
                    values.as_ptr()
                },
                values.len() as u64,
                &sink_table,
            )
        }))
        .unwrap_or(abi::FtStatus::Panic);

        // Whatever the plugin went on to say, a call refused for arriving
        // while another was in progress is the reason it did not work.
        if cell.broken() || sink.broken() {
            return Err(PluginError::failed(format!("{name} {CONCURRENT_CALLS}")));
        }
        let sink = sink.into_inner();
        match st {
            abi::FtStatus::Ok => sink.finish(&name),
            abi::FtStatus::Cancelled => Ok(Outcome::Cancelled),
            // The host's reason, when it was the host that refused a plane or
            // could not write it: the plugin only learnt a status, and its own
            // message can say no more than that.
            abi::FtStatus::Error | abi::FtStatus::BadArgument if sink.problem.is_some() => {
                Err(PluginError::failed(sink.problem.unwrap_or_default()))
            }
            // SAFETY: the plugin's own `last_error`, copied before returning.
            other => Err(unsafe {
                failure(
                    other,
                    self.vtable.last_error,
                    &name,
                    self.source(),
                    "not applicable to this stack",
                )
            }),
        }
    }
}

/// A `HostContext` with no stack behind it, wrapping an [`ImportHost`].
///
/// An importer runs before anything is open, so there is nothing to answer
/// `image()` or `read_plane_*` with. But it still needs the other half of the
/// table: a long import must be able to report progress, be cancelled, and log
/// — and the ABI has exactly one host table, so the choice is this or passing
/// null and throwing all three away.
struct ImportOnly<'a>(&'a mut dyn ImportHost);

impl HostContext for ImportOnly<'_> {
    // Not forwarded, and the default's empty slice is the true answer: an
    // importer runs before anything is open, so there is no picture to have
    // drawn a region on.
    fn image(&self) -> fasttiff_plugin_api::ImageInfo {
        // Zero, honestly: there is no image yet. `plane_len()` is then 0, so
        // the pixel readers below refuse every request rather than appearing to
        // offer a 1x1 one.
        fasttiff_plugin_api::ImageInfo {
            width: 0,
            height: 0,
            channels: 0,
            slices: 0,
            frames: 0,
            samples_per_pixel: 0,
            pixel_type: PixelType::U16,
        }
    }
    fn view(&self) -> &fasttiff_plugin_api::ViewParams {
        // A default view, built once: there is no viewer state to describe
        // before the file has been read.
        static EMPTY: std::sync::OnceLock<fasttiff_plugin_api::ViewParams> =
            std::sync::OnceLock::new();
        EMPTY.get_or_init(|| fasttiff_plugin_api::ViewParams {
            frame_index: 0,
            volume_view: false,
            channels: Vec::new(),
            luts: Vec::new(),
            volume: fasttiff_plugin_api::VolumeView {
                mode: fasttiff_plugin_api::VolumeMode::Mip,
                density: 1.0,
                iso: 0.5,
                eye: [0.0; 3],
                forward: [0.0, 0.0, 1.0],
                up: [0.0, 1.0, 0.0],
                right: [1.0, 0.0, 0.0],
            },
        })
    }
    fn stack_info(&self) -> &StackInfo {
        static EMPTY: std::sync::OnceLock<StackInfo> = std::sync::OnceLock::new();
        EMPTY.get_or_init(StackInfo::default)
    }
    fn read_plane_u16_into(&mut self, _p: Plane, _o: &mut [u16]) -> Result<(), PluginError> {
        Err(PluginError::unsupported(
            "no stack is open during an import",
        ))
    }
    fn read_plane_f32_into(&mut self, _p: Plane, _o: &mut [f32]) -> Result<(), PluginError> {
        Err(PluginError::unsupported(
            "no stack is open during an import",
        ))
    }
    // Refused here rather than by the default, which would read `f32` first:
    // the answer is the same, and no buffer is made for a plane that is not.
    fn read_plane_native(&mut self, _p: Plane, _o: NativeMut<'_>) -> Result<(), PluginError> {
        Err(PluginError::unsupported(
            "no stack is open during an import",
        ))
    }
    fn read_plane_f64_into(&mut self, _p: Plane, _o: &mut [f64]) -> Result<(), PluginError> {
        Err(PluginError::unsupported(
            "no stack is open during an import",
        ))
    }
    // And the region reads, whose defaults would make a plane first.
    fn read_region_f32_into(
        &mut self,
        _p: Plane,
        _r: (u32, u32, u32, u32),
        _o: &mut [f32],
    ) -> Result<(), PluginError> {
        Err(PluginError::unsupported(
            "no stack is open during an import",
        ))
    }
    fn read_region_f64_into(
        &mut self,
        _p: Plane,
        _r: (u32, u32, u32, u32),
        _o: &mut [f64],
    ) -> Result<(), PluginError> {
        Err(PluginError::unsupported(
            "no stack is open during an import",
        ))
    }
    fn read_region_native(
        &mut self,
        _p: Plane,
        _r: (u32, u32, u32, u32),
        _o: NativeMut<'_>,
    ) -> Result<(), PluginError> {
        Err(PluginError::unsupported(
            "no stack is open during an import",
        ))
    }
    // No plane is in a stack that is not there. The default would find
    // (0, 0, 0) in the zero-sized `image()` above, every count of which
    // counts as one, and answer that it can be read.
    fn check_plane(&self, _p: Plane) -> Result<usize, PluginError> {
        Err(PluginError::OutOfRange(
            "no stack is open during an import".into(),
        ))
    }
    fn progress(&mut self, fraction: f32) -> bool {
        self.0.progress(fraction)
    }
    fn log(&mut self, message: &str) {
        self.0.log(message)
    }
}

/// Lets a `&dyn HostContext` be used where the C table needs `&mut dyn`.
///
/// Only the read-only callbacks are reachable during `params`; the pixel
/// readers take `&mut self` on the trait and are not called there.
struct ReadOnly<'a>(&'a dyn HostContext);

impl HostContext for ReadOnly<'_> {
    fn frame_axis_is_z(&self) -> bool {
        self.0.frame_axis_is_z()
    }
    fn image(&self) -> fasttiff_plugin_api::ImageInfo {
        self.0.image()
    }
    // Forwarded like everything a dialog reads. This shim implements the
    // trait by hand, so a method that gains a default body is a method this
    // silently answers *for* the host it wraps — with the default's empty
    // slice rather than what the host actually has. Anything added to
    // `HostContext` that a dialog can read has to be added here too.
    //
    // What is left to the defaults is left on purpose: the four that stream
    // a result (`streams_results`, `begin_image`, `push_plane`,
    // `describe_image`). A dialog has no result, so "not plane by plane" is
    // the true answer here whatever the host behind it would say during a
    // run.
    fn selection(&self) -> fasttiff_plugin_api::Selection<'_> {
        self.0.selection()
    }
    // The one this shim exists for. A dialog is declared through it, and the
    // values the dialog holds are what a plugin reads to decide which controls
    // to declare — so leaving this to the default, which it was, meant no
    // plugin behind the boundary could have a dialog that followed its own
    // choices, ABI 1.3 notwithstanding.
    fn pending_params(&self) -> &Params {
        self.0.pending_params()
    }
    // And the one ABI 1.5 added, for the same reason as the two above: a panel
    // whose button reads Play or Stop decides which while its dialog is being
    // declared, which is exactly when this shim is in the way.
    fn animating(&self) -> bool {
        self.0.animating()
    }
    fn view(&self) -> &fasttiff_plugin_api::ViewParams {
        self.0.view()
    }
    fn stack_info(&self) -> &StackInfo {
        self.0.stack_info()
    }
    // Minor 10 put this on the table a dialog is declared through, so it is
    // forwarded with the rest: the default answers only from `image()`, which
    // would tell a dialog that a plane the host knows the file cannot hold is
    // there to read.
    fn check_plane(&self, plane: Plane) -> Result<usize, PluginError> {
        self.0.check_plane(plane)
    }
    fn read_plane_u16_into(&mut self, _p: Plane, _o: &mut [u16]) -> Result<(), PluginError> {
        Err(PluginError::failed(
            "pixels cannot be read while declaring a dialog",
        ))
    }
    fn read_plane_f32_into(&mut self, _p: Plane, _o: &mut [f32]) -> Result<(), PluginError> {
        Err(PluginError::failed(
            "pixels cannot be read while declaring a dialog",
        ))
    }
    // As the two above, and not left to the defaults, which would make a
    // plane's worth of `f32` before the read beneath it refused.
    fn read_plane_native(&mut self, _p: Plane, _o: NativeMut<'_>) -> Result<(), PluginError> {
        Err(PluginError::failed(
            "pixels cannot be read while declaring a dialog",
        ))
    }
    fn read_plane_f64_into(&mut self, _p: Plane, _o: &mut [f64]) -> Result<(), PluginError> {
        Err(PluginError::failed(
            "pixels cannot be read while declaring a dialog",
        ))
    }
    // And the region reads, whose defaults would make a plane first.
    fn read_region_f32_into(
        &mut self,
        _p: Plane,
        _r: (u32, u32, u32, u32),
        _o: &mut [f32],
    ) -> Result<(), PluginError> {
        Err(PluginError::failed(
            "pixels cannot be read while declaring a dialog",
        ))
    }
    fn read_region_f64_into(
        &mut self,
        _p: Plane,
        _r: (u32, u32, u32, u32),
        _o: &mut [f64],
    ) -> Result<(), PluginError> {
        Err(PluginError::failed(
            "pixels cannot be read while declaring a dialog",
        ))
    }
    fn read_region_native(
        &mut self,
        _p: Plane,
        _r: (u32, u32, u32, u32),
        _o: NativeMut<'_>,
    ) -> Result<(), PluginError> {
        Err(PluginError::failed(
            "pixels cannot be read while declaring a dialog",
        ))
    }
    fn progress(&mut self, _f: f32) -> bool {
        true
    }
    fn log(&mut self, _m: &str) {}
}

impl LoadedImporter {
    /// The importer's dialog for `path`, or why it could not declare one. See
    /// [`LoadedPlugin::dialog`].
    pub fn dialog(&self, path: &Path) -> Result<Vec<ParamDecl>, PluginError> {
        let p = path.to_string_lossy().to_string();
        // SAFETY: the path and the sink `ask_dialog` builds outlive the call.
        unsafe {
            ask_dialog(
                |sink| (self.vtable.params)(abi::FtStr::from_str(&p), sink),
                self.vtable.last_error,
                &self.info.name,
                self.source(),
            )
        }
    }
}

impl Importer for LoadedImporter {
    fn info(&self) -> PluginInfo {
        self.info.clone()
    }

    fn file_types(&self) -> Vec<FileType> {
        self.file_types.clone()
    }

    fn probe(&self, path: &Path, head: &[u8]) -> Confidence {
        let p = path.to_string_lossy().to_string();
        let c = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            (self.vtable.probe)(abi::FtStr::from_str(&p), head.as_ptr(), head.len() as u64)
        }))
        .unwrap_or(abi::FtConfidence::No.0);
        match c {
            2 => Confidence::Certain,
            1 => Confidence::Maybe,
            _ => Confidence::No,
        }
    }

    /// The dialog, a failure answered with none; see [`LoadedImporter::dialog`].
    fn params(&self, path: &Path) -> Vec<ParamDecl> {
        self.dialog(path).unwrap_or_default()
    }

    fn import(
        &mut self,
        request: &ImportRequest,
        host: &mut dyn ImportHost,
    ) -> Result<ImportResult, PluginError> {
        let name = self.info.name.clone();
        let p = request.path.to_string_lossy().to_string();
        // Kept alive for the call; see the note in `Plugin::run`.
        let (values, _owned) = values_to_c(&request.params);
        let sink = Gated::new(ResultSink::default());
        let sink_table = sink_table(&sink);

        // An import has no stack, but it still needs progress, cancellation and
        // logging, so it gets a host table whose pixel readers refuse rather
        // than no table at all.
        let mut shim = ImportOnly(host);
        let cell = Gated::new(HostCell::new(
            &mut shim,
            String::new(),
            p.clone(),
            self.plugin_abi_minor,
        ));
        let table = host_table(&cell);

        let st = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            (self.vtable.import)(
                abi::FtStr::from_str(&p),
                if values.is_empty() {
                    std::ptr::null()
                } else {
                    values.as_ptr()
                },
                values.len() as u64,
                &table,
                &sink_table,
            )
        }))
        .unwrap_or(abi::FtStatus::Panic);

        if cell.broken() || sink.broken() {
            return Err(PluginError::failed(format!("{name} {CONCURRENT_CALLS}")));
        }
        let mut sink = sink.into_inner();
        if st != abi::FtStatus::Ok {
            // SAFETY: the plugin's own `last_error`, copied before returning.
            return Err(unsafe {
                failure(
                    st,
                    self.vtable.last_error,
                    &name,
                    self.source(),
                    "cannot read this file",
                )
            });
        }
        // Taken before `finish` consumes the sink: an importer's metadata is
        // the *file's*, and belongs on the import rather than on the image.
        let declared = sink.take_info();
        match sink.finish(&name)? {
            Outcome::NewDocument(image) => Ok(ImportResult {
                // What the importer read out of the file, with the name and path
                // filled in by the host — which is the side that knows them.
                info: Some(StackInfo {
                    name: image.name.clone(),
                    path: Some(p),
                    ..declared.unwrap_or_default()
                }),
                image: *image,
            }),
            _ => Err(PluginError::failed(format!(
                "{name} did not return an image"
            ))),
        }
    }
}

impl LoadedExporter {
    /// The exporter's dialog, or why it could not declare one. See
    /// [`LoadedPlugin::dialog`].
    pub fn dialog(&self, host: &dyn HostContext) -> Result<Vec<ParamDecl>, PluginError> {
        with_dialog_host(host, &self.info.name, self.plugin_abi_minor, |table| {
            // SAFETY: as in `LoadedPlugin::dialog`.
            unsafe {
                ask_dialog(
                    |sink| (self.vtable.params)(table, sink),
                    self.vtable.last_error,
                    &self.info.name,
                    self.source(),
                )
            }
        })
    }
}

impl Exporter for LoadedExporter {
    fn info(&self) -> PluginInfo {
        self.info.clone()
    }

    fn file_types(&self) -> Vec<FileType> {
        self.file_types.clone()
    }

    /// The dialog, a failure answered with none; see [`LoadedExporter::dialog`].
    fn params(&self, host: &dyn HostContext) -> Vec<ParamDecl> {
        self.dialog(host).unwrap_or_default()
    }

    fn export(
        &mut self,
        request: &ExportRequest,
        host: &mut dyn HostContext,
    ) -> Result<(), PluginError> {
        let name = self.info.name.clone();
        let p = request.path.to_string_lossy().to_string();
        // Kept alive for the call; see the note in `Plugin::run`.
        let (values, _owned) = values_to_c(&request.params);
        // Both read `host` immutably, so they are taken before the
        // mutable borrow the cell holds for the rest of the call.
        let cell_name = host.stack_info().name.clone();
        let cell_path = host.stack_info().path.clone().unwrap_or_default();
        let cell = Gated::new(HostCell::new(
            host,
            cell_name,
            cell_path,
            self.plugin_abi_minor,
        ));
        let table = host_table(&cell);

        // Nothing comes back but a status: the plugin wrote the file itself.
        let st = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            (self.vtable.export)(
                abi::FtStr::from_str(&p),
                if values.is_empty() {
                    std::ptr::null()
                } else {
                    values.as_ptr()
                },
                values.len() as u64,
                &table,
            )
        }))
        .unwrap_or(abi::FtStatus::Panic);

        if cell.broken() {
            return Err(PluginError::failed(format!("{name} {CONCURRENT_CALLS}")));
        }
        match st {
            abi::FtStatus::Ok => Ok(()),
            // SAFETY: the plugin's own `last_error`, copied before returning.
            other => Err(unsafe {
                failure(
                    other,
                    self.vtable.last_error,
                    &name,
                    self.source(),
                    "cannot write this stack",
                )
            }),
        }
    }
}

#[cfg(test)]
#[path = "library_tests.rs"]
mod tests;
