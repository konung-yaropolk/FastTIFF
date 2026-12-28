//! Turning Rust plugin types into C vtables, and values back again.
//!
//! The shims here are generic `extern "C"` functions: `params_shim::<Invert>`
//! is a perfectly good `unsafe extern "C" fn` pointer, which is what lets one
//! generic implementation serve every plugin without a macro generating a
//! module per type.
//!
//! **The host copies everything during the registering call.** Descriptors,
//! vtables, strings and planes are all borrowed for the duration of the call
//! that supplies them and copied by the host before it returns. That is what
//! keeps allocation from crossing the boundary, and it means a plugin may build
//! its descriptor on the stack.

use crate::abi::*;
use crate::api::{
    Animation, AnimationOutput, ColumnData, Confidence, ExportRequest, Exporter, ImportHost,
    ImportRequest, Importer, MovieResolution, Outcome, ParamDecl, ParamKind, ParamValue, Params,
    PixelType, PlaneRef, Plugin, SelectionKind, StreamTarget,
};
use crate::{guard, status_of, CHost};

// ---------------------------------------------------------------- registering

/// Register one plugin type with the host.
///
/// Each of the three registrations writes [`ABI_MINOR`](crate::abi::ABI_MINOR)
/// into `reg.plugin_abi_minor`, as [`registrar_of`] does into the host's own
/// table: what this plugin was built against, so a host registering it in its
/// own process, with no query function between, learns it too.
pub fn register_plugin<T: Plugin + Default + 'static>(reg: &mut FtRegistrar) -> FtStatus {
    reg.plugin_abi_minor = crate::abi::ABI_MINOR;
    let info = T::default().info();
    let vt = FtPluginVtable {
        struct_size: core::mem::size_of::<FtPluginVtable>() as u32,
        _pad: 0,
        params: params_shim::<T>,
        run: run_shim::<T>,
        last_error: crate::last_error_shim,
    };
    let desc = FtPluginDesc {
        struct_size: core::mem::size_of::<FtPluginDesc>() as u32,
        _pad: 0,
        id: FtStr::from_str(&info.id),
        name: FtStr::from_str(&info.name),
        menu_path: FtStr::from_str(&info.menu_path),
        version: FtStr::from_str(&info.version),
        author: FtStr::from_str(&info.author),
        description: FtStr::from_str(&info.description),
        vtable: &vt,
    };
    // SAFETY: `desc` and everything it borrows outlive this call, and the host
    // copies during it.
    unsafe { (reg.add_plugin)(reg.ctx, &desc) }
}

/// Register one importer type with the host.
pub fn register_importer<T: Importer + Default + 'static>(reg: &mut FtRegistrar) -> FtStatus {
    reg.plugin_abi_minor = crate::abi::ABI_MINOR;
    let probe = T::default();
    let info = probe.info();
    let types = probe.file_types();

    // Extensions must stay alive while the descriptor is read, so they are
    // flattened here rather than built inside the loop below.
    let ext_storage: Vec<Vec<FtStr>> = types
        .iter()
        .map(|t| t.extensions.iter().map(|e| FtStr::from_str(e)).collect())
        .collect();
    let c_types: Vec<FtFileType> = types
        .iter()
        .zip(ext_storage.iter())
        .map(|(t, exts)| FtFileType {
            struct_size: core::mem::size_of::<FtFileType>() as u32,
            _pad: 0,
            description: FtStr::from_str(&t.description),
            extensions: exts.as_ptr(),
            extension_count: exts.len() as u64,
        })
        .collect();

    let vt = FtImporterVtable {
        struct_size: core::mem::size_of::<FtImporterVtable>() as u32,
        _pad: 0,
        probe: probe_shim::<T>,
        params: import_params_shim::<T>,
        import: import_shim::<T>,
        last_error: crate::last_error_shim,
    };
    let desc = FtImporterDesc {
        struct_size: core::mem::size_of::<FtImporterDesc>() as u32,
        _pad: 0,
        id: FtStr::from_str(&info.id),
        name: FtStr::from_str(&info.name),
        version: FtStr::from_str(&info.version),
        author: FtStr::from_str(&info.author),
        description: FtStr::from_str(&info.description),
        file_types: c_types.as_ptr(),
        file_type_count: c_types.len() as u64,
        vtable: &vt,
    };
    // SAFETY: as above — everything borrowed here outlives the call.
    unsafe { (reg.add_importer)(reg.ctx, &desc) }
}

/// The host's registrar, in a shape this plugin can read whatever version it
/// was built for.
///
/// The same problem [`CHost::new`](crate::CHost::new) solves, for the table on
/// the other side of the call. A plugin built after a field was appended has a
/// *bigger* `FtRegistrar` than an older host allocates, so `&mut *reg` — a
/// reference to the plugin's whole struct over the host's shorter allocation —
/// is undefined behaviour on creation, before a field of it is read. Requiring
/// the sizes to match instead would be worse in a different way: it refuses to
/// load a plugin whose filters and importers the old host could have run
/// perfectly well, which is the opposite of what appending a field is for.
///
/// So the declared bytes are copied and the uncovered tail is filled with a
/// stub that declines. `plugin_abi_minor` is written back through a pointer to
/// that one field, which every version of the table has.
///
/// # Safety
/// `reg` must point at a registrar the host allocated, valid for its own
/// declared size, for the duration of the call.
pub unsafe fn registrar_of(reg: *mut FtRegistrar) -> Result<FtRegistrar, FtStatus> {
    if !crate::abi::covers(reg as *const FtRegistrar, FtRegistrar::CORE) {
        crate::last_error::set("the host's registrar is too small to be a FastTIFF plugin host");
        return Err(FtStatus::BadArgument);
    }
    let declared = crate::abi::declared_size(reg as *const FtRegistrar) as usize;

    // Not `zeroed()`: the tail is function pointers, and a null one is not a
    // valid function pointer whether or not it is ever called.
    let mut buf = core::mem::MaybeUninit::<FtRegistrar>::uninit();
    core::ptr::copy_nonoverlapping(
        (reg as *const FtRegistrar).cast::<u8>(),
        buf.as_mut_ptr().cast::<u8>(),
        declared.min(core::mem::size_of::<FtRegistrar>()),
    );
    // Every byte the copy did not receive must be written before it can be
    // assumed initialised. That holds today because `add_exporter` is the whole
    // uncovered tail — a fact `FtRegistrar::WITH_EXPORTERS == size_of` pins in
    // the ABI crate. The next appended field needs its own stub here, and the
    // pinned assertion is what will fail if one is added without it.
    if !crate::abi::covers(reg as *const FtRegistrar, FtRegistrar::WITH_EXPORTERS) {
        core::ptr::addr_of_mut!((*buf.as_mut_ptr()).add_exporter).write(no_exporters);
    }

    // Written back to the host's own memory, not to the copy — it is how the
    // host learns which trailing fields this plugin knows about. Through a
    // pointer to the field rather than a reference to the struct, because the
    // struct may be shorter than this one; the field is inside `CORE`.
    core::ptr::addr_of_mut!((*reg).plugin_abi_minor).write(crate::abi::ABI_MINOR);
    Ok(buf.assume_init())
}

/// The stub written over `add_exporter` on a host that predates it. Reached
/// only if [`register_exporter`]'s own check is ever removed.
unsafe extern "C" fn no_exporters(
    _ctx: *mut core::ffi::c_void,
    _d: *const FtExporterDesc,
) -> FtStatus {
    FtStatus::Unsupported
}

/// The stubs written over an [`FtSink`] tail the host does not have. Each is
/// guarded by its own `ft_covers!` at the call site, so none is ever reached;
/// they exist because a value with an uninitialised byte in it is undefined
/// behaviour whether or not that byte is read.
unsafe extern "C" fn no_set_info(
    _ctx: *mut core::ffi::c_void,
    _info: *const FtStackInfo,
    _unit: FtStr,
    _description: FtStr,
) -> FtStatus {
    FtStatus::Unsupported
}

unsafe extern "C" fn no_set_channel(
    _ctx: *mut core::ffi::c_void,
    _index: u64,
    _name: FtStr,
    _rgb: u32,
) -> FtStatus {
    FtStatus::Unsupported
}

unsafe extern "C" fn no_begin_plot(
    _ctx: *mut core::ffi::c_void,
    _title: FtStr,
    _x_label: FtStr,
    _y_label: FtStr,
    _x_start: f64,
    _x_step: f64,
    _wants: FtSelectionKind,
) -> FtStatus {
    FtStatus::Unsupported
}

unsafe extern "C" fn no_push_series(
    _ctx: *mut core::ffi::c_void,
    _label: FtStr,
    _values: *const f32,
    _len: u64,
    _color: u32,
) -> FtStatus {
    FtStatus::Unsupported
}

unsafe extern "C" fn no_set_channel_name(
    _ctx: *mut core::ffi::c_void,
    _index: u64,
    _name: FtStr,
) -> FtStatus {
    FtStatus::Unsupported
}

unsafe extern "C" fn no_set_animation(
    _ctx: *mut core::ffi::c_void,
    _fps: f32,
    _output: u32,
    _path: FtStr,
    _poses: *const f32,
    _pose_count: u64,
    _floats_per_pose: u64,
) -> FtStatus {
    FtStatus::Unsupported
}

unsafe extern "C" fn no_set_channel_lut(
    _ctx: *mut core::ffi::c_void,
    _index: u64,
    _data: *const u8,
    _len: u64,
) -> FtStatus {
    FtStatus::Unsupported
}

unsafe extern "C" fn no_finish_document(_ctx: *mut core::ffi::c_void) -> FtStatus {
    FtStatus::Unsupported
}

unsafe extern "C" fn no_begin_table(_ctx: *mut core::ffi::c_void, _title: FtStr) -> FtStatus {
    FtStatus::Unsupported
}

unsafe extern "C" fn no_push_column_f64(
    _ctx: *mut core::ffi::c_void,
    _name: FtStr,
    _unit: FtStr,
    _values: *const f64,
    _len: u64,
) -> FtStatus {
    FtStatus::Unsupported
}

unsafe extern "C" fn no_push_column_i64(
    _ctx: *mut core::ffi::c_void,
    _name: FtStr,
    _unit: FtStr,
    _values: *const i64,
    _len: u64,
) -> FtStatus {
    FtStatus::Unsupported
}

unsafe extern "C" fn no_push_column_str(
    _ctx: *mut core::ffi::c_void,
    _name: FtStr,
    _unit: FtStr,
    _values: *const FtStr,
    _len: u64,
) -> FtStatus {
    FtStatus::Unsupported
}

unsafe extern "C" fn no_end_table(_ctx: *mut core::ffi::c_void) -> FtStatus {
    FtStatus::Unsupported
}

/// The host's result sink, copied into a value this plugin may safely hold.
///
/// The same dance as [`registrar_of`], and for the same reason — but this one
/// is load-bearing rather than defensive, because [`FtSink`] has now grown
/// twice. A minor-1 host allocates six pointers' worth and a plugin built
/// today believes in eight, so the obvious spelling, `&*sink`, forms a
/// reference to eight pointers over an allocation holding six. That is
/// undefined behaviour at the moment the reference is created, before any
/// field is read and before any `covers` check can run. It has to be a copy,
/// bounded by what the host says it allocated.
///
/// The host's own `struct_size` is what gets copied, not overwritten with this
/// plugin's: every `ft_covers!` on the result therefore still asks about the
/// *host's* table, which is the whole point of holding one.
///
/// # Safety
/// `sink` must point at a sink the host allocated, valid for its own declared
/// size, for the duration of the call.
unsafe fn sink_of(sink: *const FtSink) -> Result<FtSink, FtStatus> {
    if !crate::abi::covers(sink, FtSink::CORE) {
        crate::last_error::set("the host's result sink is too small to be a FastTIFF plugin host");
        return Err(FtStatus::BadArgument);
    }
    let declared = crate::abi::declared_size(sink) as usize;
    let mut buf = core::mem::MaybeUninit::<FtSink>::uninit();
    core::ptr::copy_nonoverlapping(
        sink.cast::<u8>(),
        buf.as_mut_ptr().cast::<u8>(),
        declared.min(core::mem::size_of::<FtSink>()),
    );
    // Every field the copy did not reach, written in the order they were
    // appended. `offset_of!(FtSink, end_table) + p == size_of` is pinned in
    // the ABI crate, so the next appended field fails that assertion rather
    // than silently leaving a hole here.
    let p = buf.as_mut_ptr();
    if !crate::abi::ft_covers!(sink, FtSink, set_info) {
        core::ptr::addr_of_mut!((*p).set_info).write(no_set_info);
    }
    if !crate::abi::ft_covers!(sink, FtSink, set_channel) {
        core::ptr::addr_of_mut!((*p).set_channel).write(no_set_channel);
    }
    if !crate::abi::ft_covers!(sink, FtSink, begin_plot) {
        core::ptr::addr_of_mut!((*p).begin_plot).write(no_begin_plot);
    }
    if !crate::abi::ft_covers!(sink, FtSink, push_series) {
        core::ptr::addr_of_mut!((*p).push_series).write(no_push_series);
    }
    if !crate::abi::ft_covers!(sink, FtSink, set_channel_name) {
        core::ptr::addr_of_mut!((*p).set_channel_name).write(no_set_channel_name);
    }
    if !crate::abi::ft_covers!(sink, FtSink, set_animation) {
        core::ptr::addr_of_mut!((*p).set_animation).write(no_set_animation);
    }
    if !crate::abi::ft_covers!(sink, FtSink, set_channel_lut) {
        core::ptr::addr_of_mut!((*p).set_channel_lut).write(no_set_channel_lut);
    }
    if !crate::abi::ft_covers!(sink, FtSink, finish_document) {
        core::ptr::addr_of_mut!((*p).finish_document).write(no_finish_document);
    }
    if !crate::abi::ft_covers!(sink, FtSink, begin_table) {
        core::ptr::addr_of_mut!((*p).begin_table).write(no_begin_table);
    }
    if !crate::abi::ft_covers!(sink, FtSink, push_column_f64) {
        core::ptr::addr_of_mut!((*p).push_column_f64).write(no_push_column_f64);
    }
    if !crate::abi::ft_covers!(sink, FtSink, push_column_i64) {
        core::ptr::addr_of_mut!((*p).push_column_i64).write(no_push_column_i64);
    }
    if !crate::abi::ft_covers!(sink, FtSink, push_column_str) {
        core::ptr::addr_of_mut!((*p).push_column_str).write(no_push_column_str);
    }
    if !crate::abi::ft_covers!(sink, FtSink, end_table) {
        core::ptr::addr_of_mut!((*p).end_table).write(no_end_table);
    }
    Ok(buf.assume_init())
}

/// The host's dialog sink, copied for the same reason [`sink_of`] copies.
///
/// [`FtParamSink`] has never grown, so today the copy is exact and this is
/// only the check written where it can actually run: reading `struct_size`
/// through a reference that had to exist first is the bug it is meant to
/// catch.
///
/// # Safety
/// As [`sink_of`].
unsafe fn param_sink_of(sink: *const FtParamSink) -> Result<FtParamSink, FtStatus> {
    if !crate::abi::fits(sink) {
        crate::last_error::set("the host's dialog sink is older than this plugin's ABI");
        return Err(FtStatus::BadArgument);
    }
    Ok(core::ptr::read(sink))
}

/// Register one exporter type with the host.
///
/// `Ok` on a host too old to have exporters, not an error: `add_exporter` was
/// appended to the registrar in ABI minor 1, and a plugin that also carries
/// filters or importers should install those rather than failing to load
/// because one of the three has nowhere to go. The host says what it can take;
/// this believes it.
pub fn register_exporter<T: Exporter + Default + 'static>(reg: &mut FtRegistrar) -> FtStatus {
    reg.plugin_abi_minor = crate::abi::ABI_MINOR;
    // SAFETY: `covers` reads only the four-byte prologue, which every version
    // of the registrar has. Copying the struct first to look at `struct_size`
    // would be the very over-read this is checking for.
    if !unsafe { crate::abi::covers(reg as *const FtRegistrar, FtRegistrar::WITH_EXPORTERS) } {
        return FtStatus::Ok;
    }

    let probe = T::default();
    let info = probe.info();
    let types = probe.file_types();

    // Extensions must stay alive while the descriptor is read, so they are
    // flattened here rather than built inside the loop below.
    let ext_storage: Vec<Vec<FtStr>> = types
        .iter()
        .map(|t| t.extensions.iter().map(|e| FtStr::from_str(e)).collect())
        .collect();
    let c_types: Vec<FtFileType> = types
        .iter()
        .zip(ext_storage.iter())
        .map(|(t, exts)| FtFileType {
            struct_size: core::mem::size_of::<FtFileType>() as u32,
            _pad: 0,
            description: FtStr::from_str(&t.description),
            extensions: exts.as_ptr(),
            extension_count: exts.len() as u64,
        })
        .collect();

    let vt = FtExporterVtable {
        struct_size: core::mem::size_of::<FtExporterVtable>() as u32,
        _pad: 0,
        params: export_params_shim::<T>,
        export: export_shim::<T>,
        last_error: crate::last_error_shim,
    };
    let desc = FtExporterDesc {
        struct_size: core::mem::size_of::<FtExporterDesc>() as u32,
        _pad: 0,
        id: FtStr::from_str(&info.id),
        name: FtStr::from_str(&info.name),
        version: FtStr::from_str(&info.version),
        author: FtStr::from_str(&info.author),
        description: FtStr::from_str(&info.description),
        file_types: c_types.as_ptr(),
        file_type_count: c_types.len() as u64,
        vtable: &vt,
    };
    // SAFETY: as above — everything borrowed here outlives the call.
    unsafe { (reg.add_exporter)(reg.ctx, &desc) }
}

// --------------------------------------------------------------------- shims

unsafe extern "C" fn export_params_shim<T: Exporter + Default>(
    host: *const FtHost,
    sink: *const FtParamSink,
) -> FtStatus {
    guard(|| {
        if sink.is_null() {
            crate::last_error::set("the host passed no dialog sink");
            return FtStatus::BadArgument;
        }
        let h = match CHost::new(host) {
            Ok(h) => h,
            Err(s) => return s,
        };
        let decls = T::default().params(&h);
        match param_sink_of(sink) {
            Ok(s) => push_decls(&s, &decls),
            Err(e) => e,
        }
    })
}

unsafe extern "C" fn export_shim<T: Exporter + Default>(
    path: FtStr,
    values: *const FtValue,
    value_count: u64,
    host: *const FtHost,
) -> FtStatus {
    guard(|| {
        let Some(p) = path.as_str() else {
            crate::last_error::set("the host passed a path that is not UTF-8");
            return FtStatus::BadArgument;
        };
        let params = match values_from_c(values, value_count) {
            Some(v) => v,
            None => {
                crate::last_error::set(
                    "the host's dialog values could not be read; it may be built against \
                     a different plugin ABI",
                );
                return FtStatus::BadArgument;
            }
        };
        // Unlike an importer, an exporter always runs with something open, so
        // the host table is required rather than optional.
        let mut h = match CHost::new(host) {
            Ok(h) => h,
            Err(s) => return s,
        };
        let request = ExportRequest {
            path: std::path::PathBuf::from(p),
            params,
        };
        match T::default().export(&request, &mut h) {
            Ok(()) => FtStatus::Ok,
            // `status_of` records the message; setting it here as well would
            // be dead — and, if the order were ever reversed, would be the
            // double-framing its doc comment warns about.
            Err(e) => status_of(&e),
        }
    })
}

unsafe extern "C" fn params_shim<T: Plugin + Default>(
    host: *const FtHost,
    sink: *const FtParamSink,
) -> FtStatus {
    guard(|| {
        if sink.is_null() {
            crate::last_error::set("the host passed no dialog sink");
            return FtStatus::BadArgument;
        }
        let h = match CHost::new(host) {
            Ok(h) => h,
            Err(s) => return s,
        };
        let decls = T::default().params(&h);
        match param_sink_of(sink) {
            Ok(s) => push_decls(&s, &decls),
            Err(e) => e,
        }
    })
}

unsafe extern "C" fn run_shim<T: Plugin + Default>(
    host: *const FtHost,
    values: *const FtValue,
    value_count: u64,
    sink: *const FtSink,
) -> FtStatus {
    guard(|| {
        let sink = match sink_of(sink) {
            Ok(s) => s,
            Err(e) => return e,
        };
        // The sink goes into the host the plugin is handed, so a result can be
        // pushed through it while the run is still reading — which is all a
        // streamed result is. The copy is valid for this call, and so is the
        // `CHost`, which drops at the end of it.
        let mut h = match CHost::new(host) {
            Ok(h) => h.with_sink(sink),
            Err(s) => return s,
        };
        let params = match values_from_c(values, value_count) {
            Some(p) => p,
            None => {
                crate::last_error::set(
                    "the host's dialog values could not be read; it may be built against \
                     a different plugin ABI",
                );
                return FtStatus::BadArgument;
            }
        };
        match T::default().run(&mut h, &params) {
            Ok(o) => write_outcome(&sink, o),
            Err(e) => status_of(&e),
        }
    })
}

unsafe extern "C" fn probe_shim<T: Importer + Default>(
    path: FtStr,
    head: *const u8,
    head_len: u64,
) -> u32 {
    // Not `guard`: this returns a confidence, not a status, so a panic answers
    // "definitely not mine" — which is the safe direction, because the file
    // then goes to another importer or the built-in reader.
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(p) = path.as_str() else {
            return FtConfidence::No.0;
        };
        let bytes: &[u8] = if head.is_null() || head_len == 0 {
            &[]
        } else if head_len > (1 << 24) {
            // An absurd head length is a corrupt call, not a big file.
            return FtConfidence::No.0;
        } else {
            core::slice::from_raw_parts(head, head_len as usize)
        };
        match T::default().probe(std::path::Path::new(p), bytes) {
            Confidence::No => FtConfidence::No.0,
            Confidence::Maybe => FtConfidence::Maybe.0,
            Confidence::Certain => FtConfidence::Certain.0,
        }
    }));
    r.unwrap_or(FtConfidence::No.0)
}

unsafe extern "C" fn import_params_shim<T: Importer + Default>(
    path: FtStr,
    sink: *const FtParamSink,
) -> FtStatus {
    guard(|| {
        if sink.is_null() {
            return FtStatus::BadArgument;
        }
        let Some(p) = path.as_str() else {
            return FtStatus::BadArgument;
        };
        let decls = T::default().params(std::path::Path::new(p));
        match param_sink_of(sink) {
            Ok(s) => push_decls(&s, &decls),
            Err(e) => e,
        }
    })
}

unsafe extern "C" fn import_shim<T: Importer + Default>(
    path: FtStr,
    values: *const FtValue,
    value_count: u64,
    host: *const FtHost,
    sink: *const FtSink,
) -> FtStatus {
    guard(|| {
        let sink = match sink_of(sink) {
            Ok(s) => s,
            Err(e) => return e,
        };
        let Some(p) = path.as_str() else {
            return FtStatus::BadArgument;
        };
        let params = match values_from_c(values, value_count) {
            Some(v) => v,
            None => return FtStatus::BadArgument,
        };

        // An importer runs before anything is open, so the host table may be
        // absent; progress and logging then go nowhere, which is correct. A
        // table that is present is *copied* by its own declared size rather
        // than read whole — see `host_of`. Reading it whole is what this used
        // to do, and appending to `FtHost` turned that into a read past the end
        // of every already-shipped host's allocation.
        struct Progress(Option<FtHost>);
        impl ImportHost for Progress {
            fn progress(&mut self, f: f32) -> bool {
                match &self.0 {
                    Some(h) => unsafe { (h.progress)(h.ctx, f) != 0 },
                    None => true,
                }
            }
            fn log(&mut self, m: &str) {
                if let Some(h) = &self.0 {
                    unsafe { (h.log)(h.ctx, FtStr::from_str(m)) }
                }
            }
        }
        let mut ph = Progress(crate::host::host_of(host).ok());

        let request = ImportRequest {
            path: std::path::PathBuf::from(p),
            params,
        };
        match T::default().import(&request, &mut ph) {
            Ok(mut r) => {
                // What the importer said about the file, and failing that what
                // it said about the image — the same precedence the host's
                // encoder gives the pair. This used to send both, the image's
                // last, so on the host the image's won.
                let info = r.info.take().or_else(|| r.image.metadata.take());
                if let Some(n) = info.as_ref().map(|i| &i.name).filter(|n| !n.is_empty()) {
                    r.image.name = n.clone();
                }
                write_image(
                    &sink,
                    r.image,
                    info.as_ref(),
                    FtOutcomeKind::NewDocument,
                    "",
                )
            }
            Err(e) => status_of(&e),
        }
    })
}

// ---------------------------------------------------------------- marshalling

/// Hand the file's spacing, calibration and display mode to the host.
///
/// # Safety
/// `sink` must be a valid `FtSink` for the duration of the call.
unsafe fn write_stack_info(sink: &FtSink, info: &crate::api::StackInfo) -> FtStatus {
    let mut present = 0u32;
    let mut set = |cond: bool, bit: u32| {
        if cond {
            present |= bit;
        }
    };
    set(info.spacing.x.is_some(), FT_HAS_SPACING_X);
    set(info.spacing.y.is_some(), FT_HAS_SPACING_Y);
    set(info.spacing.z.is_some(), FT_HAS_SPACING_Z);
    set(info.frame_interval_s.is_some(), FT_HAS_FRAME_INTERVAL);
    set(info.calibration.is_some(), FT_HAS_CALIBRATION);
    let (c0, c1) = info.calibration.unwrap_or((0.0, 0.0));
    let c = FtStackInfo {
        struct_size: core::mem::size_of::<FtStackInfo>() as u32,
        mode: match info.mode {
            crate::api::DisplayMode::Composite => 1,
            crate::api::DisplayMode::Color => 2,
            _ => 0,
        },
        present,
        _pad: 0,
        spacing_x: info.spacing.x.unwrap_or(0.0),
        spacing_y: info.spacing.y.unwrap_or(0.0),
        spacing_z: info.spacing.z.unwrap_or(0.0),
        frame_interval_s: info.frame_interval_s.unwrap_or(0.0),
        calibration_offset: c0,
        calibration_scale: c1,
    };
    // Both strings are borrowed for the length of this call, which is all the
    // host needs: it copies before returning.
    (sink.set_info)(
        sink.ctx,
        &c,
        info.unit
            .as_deref()
            .map(FtStr::from_str)
            .unwrap_or(FtStr::EMPTY),
        info.description
            .as_deref()
            .map(FtStr::from_str)
            .unwrap_or(FtStr::EMPTY),
    )
}

/// Push a declaration list through the host's sink, one control at a time.
///
/// The size check that used to be here has moved to [`param_sink_of`], which
/// is where it can be made before the reference exists rather than after.
unsafe fn push_decls(sink: &FtParamSink, decls: &[ParamDecl]) -> FtStatus {
    for d in decls {
        // The option strings must outlive the push, so they live here.
        let opts: Vec<FtStr> = match &d.kind {
            ParamKind::Choice { options, .. } | ParamKind::Radio { options, .. } => {
                options.iter().map(|o| FtStr::from_str(o)).collect()
            }
            _ => Vec::new(),
        };
        let mut c = FtParamDecl {
            struct_size: core::mem::size_of::<FtParamDecl>() as u32,
            kind: FtParamKind::Label,
            key: FtStr::from_str(&d.key),
            label: FtStr::from_str(&d.label),
            help: d
                .help
                .as_deref()
                .map(FtStr::from_str)
                .unwrap_or(FtStr::EMPTY),
            i_default: 0,
            i_min: 0,
            i_max: 0,
            f_default: 0.0,
            f_min: 0.0,
            f_max: 0.0,
            b_default: 0,
            save: 0,
            s_default: FtStr::EMPTY,
            options: opts.as_ptr(),
            option_count: opts.len() as u64,
        };
        match &d.kind {
            ParamKind::Int { default, min, max } => {
                c.kind = FtParamKind::Int;
                c.i_default = *default;
                c.i_min = *min;
                c.i_max = *max;
            }
            ParamKind::Float { default, min, max } => {
                c.kind = FtParamKind::Float;
                c.f_default = *default;
                c.f_min = *min;
                c.f_max = *max;
            }
            ParamKind::Bool { default } => {
                c.kind = FtParamKind::Bool;
                c.b_default = u32::from(*default);
            }
            ParamKind::Choice { default, .. } => {
                c.kind = FtParamKind::Choice;
                c.i_default = *default as i64;
            }
            ParamKind::Radio { default, .. } => {
                c.kind = FtParamKind::Radio;
                c.i_default = *default as i64;
            }
            ParamKind::Text { default } => {
                c.kind = FtParamKind::Text;
                c.s_default = FtStr::from_str(default);
            }
            ParamKind::Path { default, save } => {
                c.kind = FtParamKind::Path;
                c.s_default = FtStr::from_str(default);
                c.save = u32::from(*save);
            }
            ParamKind::Label => c.kind = FtParamKind::Label,
            ParamKind::Section => c.kind = FtParamKind::Section,
            ParamKind::Action => c.kind = FtParamKind::Action,
        }
        let st = (sink.push)(sink.ctx, &c);
        if st != FtStatus::Ok {
            return st;
        }
    }
    FtStatus::Ok
}

/// Read the host's value array back into [`Params`].
///
/// # Safety
/// `values` must point at `count` valid `FtValue`s, or be null with `count` 0.
pub unsafe fn values_from_c(values: *const FtValue, count: u64) -> Option<Params> {
    let mut p = Params::new();
    if count == 0 {
        return Some(p);
    }
    if values.is_null() {
        return None;
    }
    // A count past anything a dialog could hold is a corrupt call.
    if count > 4096 {
        return None;
    }
    for i in 0..count as usize {
        // `FtValue` is arrayed, so its size is frozen and this side's stride is
        // the right one; the per-element check is still what makes forming the
        // reference sound. See `FtValue`'s doc comment.
        let element = values.add(i);
        if !crate::abi::fits(element) {
            return None;
        }
        let v = &*element;
        if let Some((key, value)) = value_from_c(v) {
            p.set(key, value);
        }
    }
    Some(p)
}

/// One of the host's values, or `None` for one this plugin cannot use.
///
/// `None` covers three cases that all mean the same thing here — a label or a
/// section, which carry no value; a kind from a host newer than the crate
/// this plugin was built against; and a string that is not valid UTF-8.
/// Skipping is right for all of them: the plugin never declared the control,
/// so it cannot want it, and failing the whole call over a value it does not
/// use would make every plugin break on a host upgrade.
///
/// # Safety
/// `v` must be a valid `FtValue` whose strings outlive the call.
pub(crate) unsafe fn value_from_c(v: &FtValue) -> Option<(String, ParamValue)> {
    let key = v.key.as_str()?.to_string();
    let value = match v.kind {
        FtParamKind::Int => ParamValue::Int(v.i),
        FtParamKind::Float => ParamValue::Float(v.f),
        FtParamKind::Bool => ParamValue::Bool(v.b != 0),
        FtParamKind::Choice => ParamValue::Choice(v.i.max(0) as usize),
        FtParamKind::Text => ParamValue::Text(v.s.as_str()?.to_string()),
        FtParamKind::Path => ParamValue::Path(v.s.as_str()?.to_string()),
        _ => return None,
    };
    Some((key, value))
}

/// Write an [`Outcome`] into the host's sink.
///
/// # Safety
/// `sink` must be a valid `FtSink` for the duration of the call.
pub unsafe fn write_outcome(sink: &FtSink, outcome: Outcome) -> FtStatus {
    // Only the core is required. Refusing a host that merely predates an
    // optional callback would fail the whole run with nothing to say — which
    // is exactly what it did before this check was narrowed.
    if !crate::abi::covers(sink as *const FtSink, FtSink::CORE) {
        crate::last_error::set("the host's result sink is too small to be a FastTIFF plugin host");
        return FtStatus::BadArgument;
    }
    match outcome {
        Outcome::Nothing => (sink.set_outcome)(sink.ctx, FtOutcomeKind::Nothing, FtStr::EMPTY),
        Outcome::Cancelled => FtStatus::Cancelled,
        Outcome::Message(m) => {
            (sink.set_outcome)(sink.ctx, FtOutcomeKind::Message, FtStr::from_str(&m))
        }
        Outcome::NewDocument(img) => write_result(sink, *img, FtOutcomeKind::NewDocument, ""),
        Outcome::NewDocuments(documents) => write_documents(sink, documents),
        Outcome::ReplaceDocument(img) => {
            write_result(sink, *img, FtOutcomeKind::ReplaceDocument, "")
        }
        Outcome::SaveToFile { image, path } => {
            write_result(sink, *image, FtOutcomeKind::SaveToFile, &path)
        }
        // The planes are already across — pushed during the run, through the
        // `CHost` this plugin was handed — so all that is left to say is
        // where they go. The host checks that they all arrived.
        Outcome::Streamed { target } => {
            let (kind, text) = stream_kind(&target);
            (sink.set_outcome)(sink.ctx, kind, FtStr::from_str(text))
        }
        Outcome::Plot(plot) => write_plot(sink, &plot),
        Outcome::Animate(animation) => write_animation(sink, &animation),
        // A host that predates animations cannot be running one of this
        // plugin's, so there is nothing to stop — and saying so as "nothing"
        // rather than as a kind it does not know is what keeps a Stop button
        // from reporting an error on a host where Play could never have worked.
        Outcome::StopAnimation => {
            let kind = if crate::abi::ft_covers!(sink as *const FtSink, FtSink, set_animation) {
                FtOutcomeKind::StopAnimation
            } else {
                FtOutcomeKind::Nothing
            };
            (sink.set_outcome)(sink.ctx, kind, FtStr::EMPTY)
        }
        Outcome::SelectRegion { prompt } => (sink.set_outcome)(
            sink.ctx,
            FtOutcomeKind::SelectRegion,
            FtStr::from_str(&prompt),
        ),
        Outcome::Table(table) => write_table(sink, &table),
    }
}

/// Declare a table, hand it over a column a call, close it, then say to show
/// it.
///
/// A column crosses in one call, as a series of a plot does: a table of a
/// hundred thousand rows is a handful of calls, and the host copies each
/// column once.
///
/// # Safety
/// `sink` must be a valid `FtSink` for the duration of the call.
unsafe fn write_table(sink: &FtSink, table: &crate::api::Table) -> FtStatus {
    // As for a plot: saying so beats a success nothing came of, and beats
    // refusing the plugin at load on a host that can run its other work.
    if !crate::abi::ft_covers!(sink as *const FtSink, FtSink, end_table) {
        crate::last_error::set(
            "this plugin returned a table, and this host is too old to show one; it \
             needs a FastTIFF built against plugin ABI 1.12 or newer",
        );
        return FtStatus::Unsupported;
    }
    // Checked on this side too, so a plugin hears of its own ragged table in
    // its own words rather than as the host refusing a column.
    if let Err(why) = table.validate() {
        crate::last_error::set(format!("the table \"{}\" is ragged: {why}", table.title));
        return FtStatus::BadArgument;
    }
    let st = (sink.begin_table)(sink.ctx, FtStr::from_str(&table.title));
    if st != FtStatus::Ok {
        return st;
    }
    for column in &table.columns {
        let name = FtStr::from_str(&column.name);
        let unit = FtStr::from_str(&column.unit);
        // An empty column pushes a dangling-but-aligned pointer with a zero
        // length, which the contract says the host never reads.
        let st = match &column.data {
            ColumnData::F64(v) => {
                (sink.push_column_f64)(sink.ctx, name, unit, v.as_ptr(), v.len() as u64)
            }
            ColumnData::I64(v) => {
                (sink.push_column_i64)(sink.ctx, name, unit, v.as_ptr(), v.len() as u64)
            }
            // The cells borrowed for the one call that copies them, and let
            // go before the next column's are made.
            ColumnData::Str(v) => {
                let cells: Vec<FtStr> = v.iter().map(|s| FtStr::from_str(s)).collect();
                (sink.push_column_str)(sink.ctx, name, unit, cells.as_ptr(), cells.len() as u64)
            }
        };
        if st != FtStatus::Ok {
            return st;
        }
    }
    let st = (sink.end_table)(sink.ctx);
    if st != FtStatus::Ok {
        return st;
    }
    (sink.set_outcome)(sink.ctx, FtOutcomeKind::Table, FtStr::EMPTY)
}

/// Declare an animation, then say to carry it out.
///
/// The poses cross in one call, as one flat run of floats with a stride,
/// rather than one call per pose: a pose is nine numbers and a cycle may be a
/// few thousand of them, so a call each would be the boundary's overhead paid
/// thousands of times for nothing. The stride is what lets a later minor
/// append to a pose without a new callback.
unsafe fn write_animation(sink: &FtSink, animation: &Animation) -> FtStatus {
    if !crate::abi::ft_covers!(sink as *const FtSink, FtSink, set_animation) {
        crate::last_error::set(
            "this plugin returned an animation, and this host is too old to play one;              it needs a FastTIFF built against plugin ABI 1.5 or newer",
        );
        return FtStatus::Unsupported;
    }
    // Checked here too, not only by the host, so a plugin learns about its own
    // mistake in its own words.
    if let Err(e) = animation.validate() {
        return status_of(&e);
    }
    let floats: Vec<f32> = animation
        .poses
        .iter()
        .flat_map(|p| p.rotation.iter().flatten().copied())
        .collect();
    let (output, path) = match &animation.output {
        AnimationOutput::NewWindow => (
            match animation.resolution {
                MovieResolution::Window => FT_ANIMATION_NEW_WINDOW_VIEW_SIZE,
                _ => FT_ANIMATION_NEW_WINDOW,
            },
            "",
        ),
        AnimationOutput::SaveTiff { path } => (
            match animation.resolution {
                MovieResolution::Window => FT_ANIMATION_SAVE_TIFF_WINDOW,
                _ => FT_ANIMATION_SAVE_TIFF,
            },
            path.as_str(),
        ),
        _ => (FT_ANIMATION_PLAY, ""),
    };
    let st = (sink.set_animation)(
        sink.ctx,
        animation.fps,
        output,
        FtStr::from_str(path),
        floats.as_ptr(),
        animation.poses.len() as u64,
        FT_POSE_FLOATS,
    );
    if st != FtStatus::Ok {
        return st;
    }
    (sink.set_outcome)(sink.ctx, FtOutcomeKind::Animate, FtStr::EMPTY)
}

/// Declare a chart, push every series, then say to show it.
///
/// The same shape as [`write_image`], for the same reason: a series is a label
/// and a run of floats, which is a push-per-item, and pushing means no
/// allocation crosses.
unsafe fn write_plot(sink: &FtSink, plot: &crate::api::Plot) -> FtStatus {
    // Minor 1 and older hosts have nowhere to put a chart. Saying so beats
    // both alternatives: returning `Ok` would look like a plugin that silently
    // does nothing, and refusing at *load* would keep a plugin's other work
    // from running on a host that can do all of it but this.
    if !crate::abi::ft_covers!(sink as *const FtSink, FtSink, push_series) {
        crate::last_error::set(
            "this plugin returned a plot, and this host is too old to show one; it \
             needs a FastTIFF built against plugin ABI 1.2 or newer",
        );
        return FtStatus::Unsupported;
    }
    let st = (sink.begin_plot)(
        sink.ctx,
        FtStr::from_str(&plot.title),
        FtStr::from_str(&plot.x_label),
        FtStr::from_str(&plot.y_label),
        plot.x_start,
        plot.x_step,
        match plot.wants {
            SelectionKind::Regions => FtSelectionKind::Regions,
            SelectionKind::None => FtSelectionKind::None,
        },
    );
    if st != FtStatus::Ok {
        return st;
    }
    for s in &plot.series {
        let color = match s.color {
            Some(c) => (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32,
            None => FT_COLOR_NONE,
        };
        // An empty series pushes a dangling-but-aligned pointer with a zero
        // length, which the contract says the host never reads — the same rule
        // `FtStr` has for an empty string.
        let st = (sink.push_series)(
            sink.ctx,
            FtStr::from_str(&s.label),
            s.values.as_ptr(),
            s.values.len() as u64,
            color,
        );
        if st != FtStatus::Ok {
            return st;
        }
    }
    (sink.set_outcome)(sink.ctx, FtOutcomeKind::Plot, FtStr::EMPTY)
}

/// A filter's image result: its own metadata goes with it.
unsafe fn write_result(
    sink: &FtSink,
    mut img: crate::api::ImageResult,
    kind: FtOutcomeKind,
    text: &str,
) -> FtStatus {
    let info = img.metadata.take();
    write_image(sink, img, info.as_ref(), kind, text)
}

/// Send several complete images. Each must be closed before the next begins:
/// a streaming host can then release its file instead of holding every channel
/// in memory while the plugin is still reading the source.
unsafe fn write_documents(sink: &FtSink, documents: Vec<crate::api::DocumentResult>) -> FtStatus {
    if documents.is_empty() {
        crate::last_error::set("a multi-document result has no documents");
        return FtStatus::BadArgument;
    }
    if !crate::abi::ft_covers!(sink as *const FtSink, FtSink, finish_document) {
        crate::last_error::set(
            "this plugin returned several documents, and this host is too old to open them; \
             it needs a FastTIFF built against plugin ABI 1.7 or newer",
        );
        return FtStatus::Unsupported;
    }
    for document in documents {
        let mut image = document.image;
        let info = image.metadata.take();
        let st = send_image(sink, image, info.as_ref(), &document.luts);
        if st != FtStatus::Ok {
            return st;
        }
        let st = (sink.finish_document)(sink.ctx);
        if st != FtStatus::Ok {
            return st;
        }
    }
    (sink.set_outcome)(sink.ctx, FtOutcomeKind::NewDocuments, FtStr::EMPTY)
}

/// Declare a result's shape, push every plane, then say what to do with it.
///
/// `info` is the metadata that travels with it: a filter's own, or what an
/// importer read out of the file.
///
/// The image is taken by value, and each plane is let go as soon as the host
/// has copied it. Pushing from a borrow kept the plugin's whole result alive
/// until its last plane was across, so for that moment the result existed
/// twice — which, for a registration that rewrote a recording the size of the
/// machine's memory, is the difference between finishing and not. The app's
/// own plugins go through here as well, so it is their memory too.
unsafe fn write_image(
    sink: &FtSink,
    img: crate::api::ImageResult,
    info: Option<&crate::api::StackInfo>,
    kind: FtOutcomeKind,
    text: &str,
) -> FtStatus {
    // Validated on this side too, not only the host's: a plugin that miscounts
    // should learn about it from its own error rather than from the host
    // refusing something it cannot explain.
    let st = send_image(sink, img, info, &[]);
    if st != FtStatus::Ok {
        return st;
    }
    (sink.set_outcome)(sink.ctx, kind, FtStr::from_str(text))
}

/// Declare and push an image, without deciding its final destination.
unsafe fn send_image(
    sink: &FtSink,
    img: crate::api::ImageResult,
    info: Option<&crate::api::StackInfo>,
    luts: &[crate::api::Lut],
) -> FtStatus {
    if let Err(e) = img.validate() {
        return status_of(&e);
    }
    let (spec, planes) = img.into_parts();
    let st = declare_image(sink, &spec, info);
    if st != FtStatus::Ok {
        return st;
    }
    if !luts.is_empty() && luts.len() != spec.channels.max(1) {
        crate::last_error::set("the result supplied a different number of LUTs than channels");
        return FtStatus::BadArgument;
    }
    let st = write_luts(sink, luts);
    if st != FtStatus::Ok {
        return st;
    }
    for p in planes {
        let st = push_plane(sink, p.as_plane_ref());
        if st != FtStatus::Ok {
            return st;
        }
    }
    FtStatus::Ok
}

pub(crate) unsafe fn write_luts(sink: &FtSink, luts: &[crate::api::Lut]) -> FtStatus {
    if !luts.is_empty() && !crate::abi::ft_covers!(sink as *const FtSink, FtSink, set_channel_lut) {
        crate::last_error::set(
            "this plugin returned channel lookup tables, and this host is too old to use them; \
                 it needs a FastTIFF built against plugin ABI 1.7 or newer",
        );
        return FtStatus::Unsupported;
    }
    for (i, lut) in luts.iter().enumerate() {
        let st = (sink.set_channel_lut)(
            sink.ctx,
            i as u64,
            lut.as_ptr().cast::<u8>(),
            crate::abi::FT_LUT_BYTES,
        );
        if st != FtStatus::Ok {
            return st;
        }
    }
    FtStatus::Ok
}

/// Declare a result to the host: its metadata, its shape, and its channels'
/// colours and names — everything but the planes, in the order every host has
/// been sent it in.
///
/// Before the planes by habit rather than by rule: the C contract lets a
/// description arrive at any point up to `set_outcome`, and a host that writes
/// planes into a file as they arrive writes the description last (see
/// [`describe_image`]). `info` is the metadata that travels with the result:
/// the spec's own for a filter, what an importer read for an import;
/// `spec.metadata` is not read.
///
/// What a returned image and a streamed one share, so the two cannot be
/// declared differently.
///
/// # Safety
/// `sink` must be a valid `FtSink` for the duration of the call.
pub(crate) unsafe fn declare_image(
    sink: &FtSink,
    spec: &crate::api::ImageSpec,
    info: Option<&crate::api::StackInfo>,
) -> FtStatus {
    let st = describe_info(sink, info);
    if st != FtStatus::Ok {
        return st;
    }
    // A wide type on a host older than minor 10 is a value it does not know,
    // which it refuses at `begin_image` with a message naming it, as it does
    // any type it does not know: nothing past that is sent.
    let ty = match spec.pixel_type {
        PixelType::U8 => FtPixelType::U8,
        PixelType::U16 => FtPixelType::U16,
        PixelType::I16 => FtPixelType::I16,
        PixelType::F32 => FtPixelType::F32,
        PixelType::U32 => FtPixelType::U32,
        PixelType::I32 => FtPixelType::I32,
        PixelType::F64 => FtPixelType::F64,
    };
    let st = (sink.begin_image)(
        sink.ctx,
        spec.width,
        spec.height,
        spec.channels as u64,
        spec.slices as u64,
        spec.frames as u64,
        ty,
        FtStr::from_str(&spec.name),
    );
    if st != FtStatus::Ok {
        return st;
    }
    describe_channels(sink, spec, info)
}

/// Say again what a result being streamed is: its metadata, its colours and
/// its channel names, after `begin_image` — what
/// [`HostContext::describe_image`](crate::api::HostContext::describe_image)
/// is across the boundary.
///
/// The same three callbacks a declaration makes, so they add to what the host
/// was told rather than replace it: a colour or a name once sent stays, and
/// metadata is replaced only by metadata.
///
/// # Safety
/// `sink` must be a valid `FtSink` for the duration of the call.
pub(crate) unsafe fn describe_image(sink: &FtSink, spec: &crate::api::ImageSpec) -> FtStatus {
    let info = spec.metadata.as_ref();
    let st = describe_info(sink, info);
    if st != FtStatus::Ok {
        return st;
    }
    describe_channels(sink, spec, info)
}

/// The metadata half of a description.
///
/// # Safety
/// `sink` must be a valid `FtSink` for the duration of the call.
unsafe fn describe_info(sink: &FtSink, info: Option<&crate::api::StackInfo>) -> FtStatus {
    // Skipped on a host that predates the callback: an image without its
    // calibration is still worth having, which is the same bargain
    // `set_channel` makes below.
    if let Some(info) = info {
        if crate::abi::ft_covers!(sink as *const FtSink, FtSink, set_info) {
            return write_stack_info(sink, info);
        }
    }
    FtStatus::Ok
}

/// The per-channel half of a description: colours and names.
///
/// # Safety
/// `sink` must be a valid `FtSink` for the duration of the call.
unsafe fn describe_channels(
    sink: &FtSink,
    spec: &crate::api::ImageSpec,
    info: Option<&crate::api::StackInfo>,
) -> FtStatus {
    // Colours before planes when declaring, so a host that refuses one has
    // not yet copied a gigabyte of pixels. Skipped entirely on a host that
    // predates the callback — the image is still right, it just comes out in
    // the host's default colours.
    if crate::abi::ft_covers!(sink as *const FtSink, FtSink, set_channel) {
        for (i, color) in spec.channel_colors.iter().enumerate() {
            let rgb = (color[0] as u32) << 16 | (color[1] as u32) << 8 | color[2] as u32;
            let st = (sink.set_channel)(sink.ctx, i as u64, FtStr::EMPTY, rgb);
            if st != FtStatus::Ok {
                return st;
            }
        }
    }
    // The names, every entry including empty ones, so the host rebuilds the
    // list exactly rather than one closed up around a gap. Skipped on a host
    // that predates the callback, as the colours are.
    if let Some(info) = info {
        if crate::abi::ft_covers!(sink as *const FtSink, FtSink, set_channel_name) {
            for (i, n) in info.channel_names.iter().enumerate() {
                let st = (sink.set_channel_name)(sink.ctx, i as u64, FtStr::from_str(n));
                if st != FtStatus::Ok {
                    return st;
                }
            }
        }
    }
    FtStatus::Ok
}

/// One plane, borrowed for the length of the call: the host copies or writes
/// it before returning.
///
/// # Safety
/// `sink` must be a valid `FtSink` for the duration of the call.
pub(crate) unsafe fn push_plane(sink: &FtSink, plane: PlaneRef<'_>) -> FtStatus {
    let (ptr, len) = match plane {
        PlaneRef::U8(v) => (v.as_ptr() as *const core::ffi::c_void, v.len() as u64),
        PlaneRef::U16(v) => (v.as_ptr() as *const core::ffi::c_void, v.len() as u64),
        PlaneRef::F32(v) => (v.as_ptr() as *const core::ffi::c_void, v.len() as u64),
        PlaneRef::U32(v) => (v.as_ptr() as *const core::ffi::c_void, v.len() as u64),
        PlaneRef::F64(v) => (v.as_ptr() as *const core::ffi::c_void, v.len() as u64),
    };
    (sink.push_plane)(sink.ctx, ptr, len)
}

/// The outcome kind, and its text, a streamed result is finished with: the
/// same three a returned image is, because to the host they are the same —
/// planes were pushed, and this says what to do with them.
fn stream_kind(target: &StreamTarget) -> (FtOutcomeKind, &str) {
    match target {
        StreamTarget::NewDocument => (FtOutcomeKind::NewDocument, ""),
        StreamTarget::NewDocuments => (FtOutcomeKind::NewDocuments, ""),
        StreamTarget::ReplaceDocument => (FtOutcomeKind::ReplaceDocument, ""),
        StreamTarget::SaveToFile { path } => (FtOutcomeKind::SaveToFile, path),
    }
}

#[cfg(test)]
#[path = "marshal_tests.rs"]
mod tests;
