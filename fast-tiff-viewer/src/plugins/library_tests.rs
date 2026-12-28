//! Plugins that lie.
//!
//! `plugins/example/tests/boundary.rs` proves the boundary is correct for a
//! plugin that behaves. This proves it is *safe* for one that does not — which is the case
//! that actually matters, because a plugin is third-party code the host has no
//! control over, and "it crashed the microscope software" is not an acceptable
//! outcome for any of it.
//!
//! Every fixture here is a deliberately hostile `ft_plugin_v1_query`, fed to
//! the real [`register_from`] with the real sinks and host callbacks. The
//! assertions are always the same two things: **the host does not crash**, and
//! **it says what was wrong**. Nothing here checks a pixel.
//!
//! The list is drawn from what a C boundary can actually be handed: a struct
//! from a different ABI version, a null where a pointer was promised, bytes
//! that are not UTF-8, a length that cannot be real, more data than was
//! declared, less data than was declared, and a panic.

use super::*;
use fasttiff_plugin_api::{
    HostContextExt, ImageInfo, ImageResult, NativeBuf, StackInfo, ViewParams, VolumeMode,
    VolumeView,
};

// ------------------------------------------------------------ a host to run in

/// The smallest thing that satisfies `HostContext`: one 2x2 plane of known
/// values, so a plugin reading pixels gets something and the host's range
/// checks have something to reject.
struct FakeHost {
    view: ViewParams,
    info: StackInfo,
    /// Set when the host is asked to stop, so a test can check the flag
    /// crossed rather than trusting that it did.
    cancel: bool,
    logged: Vec<String>,
    /// What the dialog holds, for the tests of a dialog that follows it.
    pending: Params,
}

impl Default for FakeHost {
    fn default() -> Self {
        FakeHost {
            view: ViewParams {
                frame_index: 0,
                volume_view: false,
                channels: Vec::new(),
                luts: Vec::new(),
                volume: VolumeView {
                    mode: VolumeMode::Mip,
                    density: 1.0,
                    iso: 0.5,
                    eye: [0.0; 3],
                    forward: [0.0, 0.0, 1.0],
                    up: [0.0, 1.0, 0.0],
                    right: [1.0, 0.0, 0.0],
                },
            },
            info: StackInfo {
                name: "fake".into(),
                ..Default::default()
            },
            cancel: false,
            logged: Vec::new(),
            pending: Params::new(),
        }
    }
}

impl HostContext for FakeHost {
    fn image(&self) -> ImageInfo {
        ImageInfo {
            width: 2,
            height: 2,
            channels: 1,
            slices: 1,
            frames: 1,
            samples_per_pixel: 1,
            pixel_type: PixelType::F32,
        }
    }
    fn view(&self) -> &ViewParams {
        &self.view
    }
    fn stack_info(&self) -> &StackInfo {
        &self.info
    }
    fn read_plane_u16_into(&mut self, p: Plane, out: &mut [u16]) -> Result<(), PluginError> {
        fake_plane(p, out, [1, 2, 3, 4])
    }
    fn read_plane_f32_into(&mut self, p: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        fake_plane(p, out, [1.0, 2.0, 3.0, 4.0])
    }
    fn progress(&mut self, _f: f32) -> bool {
        !self.cancel
    }
    fn log(&mut self, m: &str) {
        self.logged.push(m.to_string());
    }
    fn pending_params(&self) -> &Params {
        &self.pending
    }
}

/// [`FakeHost`]'s one plane, `values`, into `out`: refused as a host refuses
/// a plane it does not have, and a buffer that is not the plane.
fn fake_plane<T: Copy>(p: Plane, out: &mut [T], values: [T; 4]) -> Result<(), PluginError> {
    if p != Plane::new(0, 0, 0) {
        return Err(PluginError::OutOfRange(format!("{p:?}")));
    }
    if out.len() != values.len() {
        return Err(PluginError::failed("not a 2x2 plane"));
    }
    out.copy_from_slice(&values);
    Ok(())
}

// ------------------------------------------------------------------- fixtures

fn src() -> &'static Path {
    Path::new("hostile.dll")
}

/// Run a hostile query function through the real loader.
fn load(query: abi::FtQueryFn) -> Result<Loaded, String> {
    // SAFETY: each fixture below has the signature `FtQueryFn` names, and is
    // linked into this test binary for its whole life.
    unsafe { register_from(query, src()) }
}

const NO_DECLS: unsafe extern "C" fn(*const abi::FtHost, *const abi::FtParamSink) -> abi::FtStatus = {
    unsafe extern "C" fn f(_h: *const abi::FtHost, _s: *const abi::FtParamSink) -> abi::FtStatus {
        abi::FtStatus::Ok
    }
    f
};

/// The simplest valid control, for fixtures that only care how many arrive.
fn label_decl() -> abi::FtParamDecl {
    abi::FtParamDecl {
        struct_size: std::mem::size_of::<abi::FtParamDecl>() as u32,
        kind: abi::FtParamKind::Label,
        key: abi::FtStr::from_str("k"),
        label: abi::FtStr::from_str("l"),
        help: abi::FtStr::EMPTY,
        i_default: 0,
        i_min: 0,
        i_max: 0,
        f_default: 0.0,
        f_min: 0.0,
        f_max: 0.0,
        b_default: 0,
        save: 0,
        s_default: abi::FtStr::EMPTY,
        options: std::ptr::null(),
        option_count: 0,
    }
}

unsafe extern "C" fn no_error() -> abi::FtStr {
    abi::FtStr::EMPTY
}

/// A `last_error` that hands back bytes that are not UTF-8.
unsafe extern "C" fn garbage_error() -> abi::FtStr {
    static BAD: [u8; 3] = [0xFF, 0xFE, 0xFD];
    abi::FtStr {
        ptr: BAD.as_ptr(),
        len: 3,
    }
}

/// Every descriptor [`desc_for`] has built. A library's descriptor is one of
/// its statics and outlives every call into it, so these are never freed, and
/// held here they are reachable from a static, which Miri's leak check does not
/// count as a leak. So the check stays on for the host's side of the ABI
/// (`plugin-abi-miri` in `scripts/ci-local.sh`) and still fails anything the
/// host itself leaks. An `AtomicPtr` because it is `Send` whatever it points
/// at, which a raw pointer is not.
static KEPT: std::sync::Mutex<Vec<std::sync::atomic::AtomicPtr<abi::FtPluginDesc>>> =
    std::sync::Mutex::new(Vec::new());

/// Build a descriptor around a `run` function, with everything else valid.
fn desc_for(
    vtable: &'static abi::FtPluginVtable,
    id: &'static str,
) -> &'static mut abi::FtPluginDesc {
    let desc = Box::leak(Box::new(abi::FtPluginDesc {
        struct_size: std::mem::size_of::<abi::FtPluginDesc>() as u32,
        _pad: 0,
        id: abi::FtStr::from_str(id),
        name: abi::FtStr::from_str("Hostile"),
        menu_path: abi::FtStr::EMPTY,
        version: abi::FtStr::from_str("1"),
        author: abi::FtStr::EMPTY,
        description: abi::FtStr::EMPTY,
        vtable,
    }));
    // Never read through: it only keeps the allocation reachable.
    let kept = std::sync::atomic::AtomicPtr::new(&mut *desc as *mut abi::FtPluginDesc);
    KEPT.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(kept);
    desc
}

/// Register one plugin whose `run` is `$run`, then load it: a plugin of this
/// ABI's minor, or of `$minor`.
macro_rules! plugin_with_run {
    ($run:expr) => {
        plugin_with_run!($run, abi::ABI_MINOR)
    };
    ($run:expr, $minor:expr) => {{
        static VT: std::sync::OnceLock<abi::FtPluginVtable> = std::sync::OnceLock::new();
        let vt = VT.get_or_init(|| abi::FtPluginVtable {
            struct_size: std::mem::size_of::<abi::FtPluginVtable>() as u32,
            _pad: 0,
            params: NO_DECLS,
            run: $run,
            last_error: no_error,
        });
        let desc = desc_for(vt, "dev.test.hostile");
        let mut c = Collector {
            source: Some(src().to_path_buf()),
            ..Default::default()
        };
        // SAFETY: `desc` is a valid, fully-initialised descriptor that outlives
        // the call, which is all `add_plugin_cb` requires.
        let st = unsafe {
            add_plugin_cb(
                &mut c as *mut Collector as *mut std::ffi::c_void,
                desc as *const abi::FtPluginDesc,
            )
        };
        assert_eq!(st, abi::FtStatus::Ok, "{:?}", c.problems);
        let mut p = c.plugins.remove(0);
        // What `register_with` records once a registration returns.
        p.plugin_abi_minor = $minor;
        p
    }};
}

// ----------------------------------------------------------------- the tests

/// The most basic lie: claiming to be from a version of the ABI whose structs
/// are larger than the ones actually provided. Reading the fields past the end
/// would be reading whatever happened to follow in the plugin's memory.
#[test]
fn a_descriptor_shorter_than_this_abi_is_refused() {
    unsafe extern "C" fn query(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        static VT: abi::FtPluginVtable = abi::FtPluginVtable {
            // Correct size, so the descriptor is the only thing wrong.
            struct_size: 0,
            _pad: 0,
            params: NO_DECLS,
            run: ok_run,
            last_error: no_error,
        };
        let mut vt = VT;
        vt.struct_size = std::mem::size_of::<abi::FtPluginVtable>() as u32;
        let desc = abi::FtPluginDesc {
            // One byte short of this ABI's descriptor.
            struct_size: std::mem::size_of::<abi::FtPluginDesc>() as u32 - 1,
            _pad: 0,
            id: abi::FtStr::from_str("dev.test.short"),
            name: abi::FtStr::from_str("Short"),
            menu_path: abi::FtStr::EMPTY,
            version: abi::FtStr::EMPTY,
            author: abi::FtStr::EMPTY,
            description: abi::FtStr::EMPTY,
            vtable: &vt,
        };
        let r = &mut *reg;
        (r.add_plugin)(r.ctx, &desc);
        abi::FtStatus::Ok
    }
    let err = load(query).expect_err("a short descriptor must be refused");
    assert!(err.contains("older than this ABI"), "{err}");
}

#[test]
fn a_vtable_shorter_than_this_abi_is_refused() {
    unsafe extern "C" fn query(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        let vt = abi::FtPluginVtable {
            struct_size: 8, // just the header
            _pad: 0,
            params: NO_DECLS,
            run: ok_run,
            last_error: no_error,
        };
        let desc = abi::FtPluginDesc {
            struct_size: std::mem::size_of::<abi::FtPluginDesc>() as u32,
            _pad: 0,
            id: abi::FtStr::from_str("dev.test.shortvt"),
            name: abi::FtStr::EMPTY,
            menu_path: abi::FtStr::EMPTY,
            version: abi::FtStr::EMPTY,
            author: abi::FtStr::EMPTY,
            description: abi::FtStr::EMPTY,
            vtable: &vt,
        };
        let r = &mut *reg;
        (r.add_plugin)(r.ctx, &desc);
        abi::FtStatus::Ok
    }
    let err = load(query).expect_err("a short vtable must be refused");
    assert!(err.contains("vtable is older"), "{err}");
}

#[test]
fn a_null_vtable_is_refused_rather_than_called() {
    unsafe extern "C" fn query(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        let desc = abi::FtPluginDesc {
            struct_size: std::mem::size_of::<abi::FtPluginDesc>() as u32,
            _pad: 0,
            id: abi::FtStr::from_str("dev.test.null"),
            name: abi::FtStr::EMPTY,
            menu_path: abi::FtStr::EMPTY,
            version: abi::FtStr::EMPTY,
            author: abi::FtStr::EMPTY,
            description: abi::FtStr::EMPTY,
            vtable: std::ptr::null(),
        };
        let r = &mut *reg;
        (r.add_plugin)(r.ctx, &desc);
        abi::FtStatus::Ok
    }
    let err = load(query).expect_err("a null vtable must be refused");
    assert!(err.contains("null vtable"), "{err}");
}

#[test]
fn a_name_that_is_not_utf8_is_reported_rather_than_shown() {
    unsafe extern "C" fn query(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        static BAD: [u8; 4] = [b'a', 0xC3, 0x28, b'z'];
        static VT: abi::FtPluginVtable = abi::FtPluginVtable {
            struct_size: 0,
            _pad: 0,
            params: NO_DECLS,
            run: ok_run,
            last_error: no_error,
        };
        let mut vt = VT;
        vt.struct_size = std::mem::size_of::<abi::FtPluginVtable>() as u32;
        let desc = abi::FtPluginDesc {
            struct_size: std::mem::size_of::<abi::FtPluginDesc>() as u32,
            _pad: 0,
            id: abi::FtStr::from_str("dev.test.badname"),
            name: abi::FtStr {
                ptr: BAD.as_ptr(),
                len: 4,
            },
            menu_path: abi::FtStr::EMPTY,
            version: abi::FtStr::EMPTY,
            author: abi::FtStr::EMPTY,
            description: abi::FtStr::EMPTY,
            vtable: &vt,
        };
        let r = &mut *reg;
        (r.add_plugin)(r.ctx, &desc);
        abi::FtStatus::Ok
    }
    let err = load(query).expect_err("invalid UTF-8 must be refused");
    assert!(err.contains("not valid UTF-8"), "{err}");
}

/// A length no string can have, pointing at a valid byte. Constructing the
/// slice would read gigabytes of whatever follows.
#[test]
fn an_absurd_string_length_is_refused_rather_than_read() {
    unsafe extern "C" fn query(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        static ONE: [u8; 1] = *b"x";
        static VT: abi::FtPluginVtable = abi::FtPluginVtable {
            struct_size: 0,
            _pad: 0,
            params: NO_DECLS,
            run: ok_run,
            last_error: no_error,
        };
        let mut vt = VT;
        vt.struct_size = std::mem::size_of::<abi::FtPluginVtable>() as u32;
        let desc = abi::FtPluginDesc {
            struct_size: std::mem::size_of::<abi::FtPluginDesc>() as u32,
            _pad: 0,
            id: abi::FtStr::from_str("dev.test.longstr"),
            name: abi::FtStr {
                ptr: ONE.as_ptr(),
                len: u64::MAX,
            },
            menu_path: abi::FtStr::EMPTY,
            version: abi::FtStr::EMPTY,
            author: abi::FtStr::EMPTY,
            description: abi::FtStr::EMPTY,
            vtable: &vt,
        };
        let r = &mut *reg;
        (r.add_plugin)(r.ctx, &desc);
        abi::FtStatus::Ok
    }
    let err = load(query).expect_err("an absurd length must be refused");
    assert!(err.contains("not valid UTF-8"), "{err}");
}

#[test]
fn a_library_that_registers_nothing_says_so() {
    unsafe extern "C" fn query(_reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        abi::FtStatus::Ok
    }
    let err = load(query).expect_err("registering nothing is an error");
    assert!(err.contains("registered nothing"), "{err}");
}

#[test]
fn a_query_that_fails_is_reported_with_its_status() {
    unsafe extern "C" fn query(_reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        abi::FtStatus::Unsupported
    }
    let err = load(query).expect_err("a failed query must not load");
    assert!(err.contains("Unsupported"), "{err}");
}

/// A plugin that panicked while registering reports it, and is not loaded.
///
/// The fixture *returns* `Panic` rather than panicking, because a genuine
/// unwind cannot reach the host at all: since Rust 1.81 every `extern "C"`
/// function carries an abort shim, so a panic escaping a plugin's entry point
/// terminates the process inside the **plugin**, before any host frame runs.
/// No `catch_unwind` on this side can change that, which is precisely why
/// `fasttiff_plugin::export_plugin!` wraps every entry point in its own guard
/// and converts the panic to this status. `plugins/example/tests/boundary.rs`
/// tests that guard against the real example plugin; this tests what the host does with the
/// answer.
#[test]
fn a_query_that_reports_a_panic_is_not_loaded() {
    unsafe extern "C" fn query(_reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        abi::FtStatus::Panic
    }
    let err = load(query).expect_err("a panicking query must not load");
    assert!(err.contains("Panic"), "{err}");
}

// --- what a plugin can do once it is running -------------------------------

/// A `run` that behaves, for the fixtures that only care about registration.
unsafe extern "C" fn ok_run(
    _h: *const abi::FtHost,
    _v: *const abi::FtValue,
    _n: u64,
    sink: *const abi::FtSink,
) -> abi::FtStatus {
    let s = &*sink;
    (s.set_outcome)(s.ctx, abi::FtOutcomeKind::Nothing, abi::FtStr::EMPTY)
}

/// A panic during a run must name the plugin *and* the file it came from: with
/// several plugins installed, "something panicked" is not actionable.
#[test]
fn a_panic_inside_run_becomes_an_error_naming_the_plugin() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        _s: *const abi::FtSink,
    ) -> abi::FtStatus {
        // What a guarded plugin returns after catching its own panic; see
        // `a_query_that_reports_a_panic_is_not_loaded` for why it cannot
        // actually unwind to here.
        abi::FtStatus::Panic
    }
    let mut p = plugin_with_run!(run);
    let mut host = FakeHost::default();
    let err = p
        .run(&mut host, &Params::new())
        .expect_err("a panicking run must be an error");
    assert!(err.to_string().contains("panicked"), "{err}");
    assert!(err.to_string().contains("hostile.dll"), "{err}");
}

#[test]
fn a_run_that_pushes_more_planes_than_it_declared_is_stopped() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        (s.begin_image)(
            s.ctx,
            2,
            2,
            1,
            1,
            1,
            abi::FtPixelType::F32,
            abi::FtStr::from_str("x"),
        );
        let plane = [0.0f32; 4];
        // One declared, three pushed.
        for _ in 0..3 {
            (s.push_plane)(s.ctx, plane.as_ptr() as *const std::ffi::c_void, 4);
        }
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY);
        abi::FtStatus::Ok
    }
    let mut p = plugin_with_run!(run);
    let err = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect_err("an over-long push must be refused");
    assert!(err.to_string().contains("more than the 1 planes"), "{err}");
}

#[test]
fn a_plane_of_the_wrong_length_is_refused_before_it_is_copied() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        (s.begin_image)(
            s.ctx,
            2,
            2,
            1,
            1,
            1,
            abi::FtPixelType::F32,
            abi::FtStr::from_str("x"),
        );
        let plane = [0.0f32; 4];
        // Four samples exist; a million are claimed.
        (s.push_plane)(s.ctx, plane.as_ptr() as *const std::ffi::c_void, 1_000_000);
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY);
        abi::FtStatus::Ok
    }
    let mut p = plugin_with_run!(run);
    let err = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect_err("a mis-sized plane must be refused");
    assert!(err.to_string().contains("1000000 samples where 4"), "{err}");
}

#[test]
fn a_result_shape_that_cannot_exist_is_refused_before_allocating() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        // 4 G x 4 G pixels, times a billion planes.
        (s.begin_image)(
            s.ctx,
            u32::MAX,
            u32::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            abi::FtPixelType::F32,
            abi::FtStr::EMPTY,
        );
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY);
        abi::FtStatus::Ok
    }
    let mut p = plugin_with_run!(run);
    let err = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect_err("an impossible shape must be refused");
    assert!(err.to_string().contains("impossible"), "{err}");
}

#[test]
fn pushing_a_plane_before_declaring_the_result_is_refused() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        let plane = [0.0f32; 4];
        (s.push_plane)(s.ctx, plane.as_ptr() as *const std::ffi::c_void, 4);
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY);
        abi::FtStatus::Ok
    }
    let mut p = plugin_with_run!(run);
    let err = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect_err("an undeclared push must be refused");
    assert!(err.to_string().contains("before declaring"), "{err}");
}

#[test]
fn declaring_more_planes_than_are_pushed_is_caught_by_validation() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        (s.begin_image)(
            s.ctx,
            2,
            2,
            1,
            1,
            4,
            abi::FtPixelType::F32,
            abi::FtStr::EMPTY,
        );
        let plane = [0.0f32; 4];
        (s.push_plane)(s.ctx, plane.as_ptr() as *const std::ffi::c_void, 4);
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY);
        abi::FtStatus::Ok
    }
    let mut p = plugin_with_run!(run);
    let err = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect_err("a short result must be refused");
    assert!(err.to_string().contains("4 planes but carries 1"), "{err}");
}

#[test]
fn returning_ok_without_an_outcome_is_an_error_not_an_empty_document() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        _s: *const abi::FtSink,
    ) -> abi::FtStatus {
        abi::FtStatus::Ok
    }
    let mut p = plugin_with_run!(run);
    let err = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect_err("no outcome is an error");
    assert!(
        err.to_string().contains("without saying what to do"),
        "{err}"
    );
}

/// A plugin that fails but whose `last_error` is unreadable must still produce
/// a message a user can act on.
#[test]
fn an_unreadable_last_error_falls_back_to_the_status() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        _s: *const abi::FtSink,
    ) -> abi::FtStatus {
        abi::FtStatus::Error
    }
    static VT: std::sync::OnceLock<abi::FtPluginVtable> = std::sync::OnceLock::new();
    let vt = VT.get_or_init(|| abi::FtPluginVtable {
        struct_size: std::mem::size_of::<abi::FtPluginVtable>() as u32,
        _pad: 0,
        params: NO_DECLS,
        run,
        last_error: garbage_error,
    });
    let desc = desc_for(vt, "dev.test.garbage");
    let mut c = Collector {
        source: Some(src().to_path_buf()),
        ..Default::default()
    };
    // SAFETY: a valid descriptor that outlives the call.
    let st = unsafe {
        add_plugin_cb(
            &mut c as *mut Collector as *mut std::ffi::c_void,
            desc as *const abi::FtPluginDesc,
        )
    };
    assert_eq!(st, abi::FtStatus::Ok);
    let err = c.plugins[0]
        .run(&mut FakeHost::default(), &Params::new())
        .expect_err("Error must stay an error");
    assert!(err.to_string().contains("failed (Error)"), "{err}");
}

/// A plugin whose `params` fails must lose its dialog, not the application —
/// and must not be offered a half-built one either.
#[test]
fn a_failed_dialog_declaration_yields_no_controls() {
    unsafe extern "C" fn params(
        _h: *const abi::FtHost,
        sink: *const abi::FtParamSink,
    ) -> abi::FtStatus {
        // Push one control, then fail: a partial dialog is worse than none,
        // because the user would fill in values the plugin never declared.
        let s = &*sink;
        let decl = label_decl();
        (s.push)(s.ctx, &decl);
        abi::FtStatus::Panic
    }
    static VT: std::sync::OnceLock<abi::FtPluginVtable> = std::sync::OnceLock::new();
    let vt = VT.get_or_init(|| abi::FtPluginVtable {
        struct_size: std::mem::size_of::<abi::FtPluginVtable>() as u32,
        _pad: 0,
        params,
        run: ok_run,
        last_error: no_error,
    });
    let desc = desc_for(vt, "dev.test.paramspanic");
    let mut c = Collector {
        source: Some(src().to_path_buf()),
        ..Default::default()
    };
    // SAFETY: a valid descriptor that outlives the call.
    unsafe {
        add_plugin_cb(
            &mut c as *mut Collector as *mut std::ffi::c_void,
            desc as *const abi::FtPluginDesc,
        )
    };
    let host = FakeHost::default();
    assert!(c.plugins[0].params(&host).is_empty());
}

/// A runaway `params` loop must be stopped by the host rather than filling
/// memory with controls nobody could use.
#[test]
fn a_dialog_with_no_end_is_capped() {
    unsafe extern "C" fn params(
        _h: *const abi::FtHost,
        sink: *const abi::FtParamSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        let decl = label_decl();
        // A plugin with a bug in its own loop. The host must stop taking them.
        for _ in 0..100_000 {
            if (s.push)(s.ctx, &decl) != abi::FtStatus::Ok {
                return abi::FtStatus::Ok;
            }
        }
        abi::FtStatus::Ok
    }
    static VT: std::sync::OnceLock<abi::FtPluginVtable> = std::sync::OnceLock::new();
    let vt = VT.get_or_init(|| abi::FtPluginVtable {
        struct_size: std::mem::size_of::<abi::FtPluginVtable>() as u32,
        _pad: 0,
        params,
        run: ok_run,
        last_error: no_error,
    });
    let desc = desc_for(vt, "dev.test.runaway");
    let mut c = Collector {
        source: Some(src().to_path_buf()),
        ..Default::default()
    };
    // SAFETY: a valid descriptor that outlives the call.
    unsafe {
        add_plugin_cb(
            &mut c as *mut Collector as *mut std::ffi::c_void,
            desc as *const abi::FtPluginDesc,
        )
    };
    let host = FakeHost::default();
    assert_eq!(c.plugins[0].params(&host).len(), 256);
}

/// The host's own callbacks are called from plugin frames, so they must refuse
/// nonsense too — here, a buffer smaller than the plane the plugin asked for.
///
/// The capacity the plugin *declares* is the only thing the host can check
/// against; a plugin that declares 4 while owning 1 has a bug the host cannot
/// see. So the fixture declares the truth, and the host must refuse it rather
/// than fill a plane's worth of samples into it.
#[test]
fn the_host_refuses_to_write_past_a_buffer_the_plugin_undersized() {
    unsafe extern "C" fn run(
        host: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let h = &*host;
        // The plane is 4 samples; this buffer holds 1, honestly declared.
        let mut buf = [0.0f32; 1];
        let st = (h.read_plane_f32)(h.ctx, 0, 0, 0, buf.as_mut_ptr(), 1);
        let s = &*sink;
        let text = if st == abi::FtStatus::BadArgument {
            "refused"
        } else {
            "wrote"
        };
        (s.set_outcome)(
            s.ctx,
            abi::FtOutcomeKind::Message,
            abi::FtStr::from_str(text),
        );
        abi::FtStatus::Ok
    }

    let mut p = plugin_with_run!(run);
    let out = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect("run");
    assert_eq!(
        out,
        Outcome::Message("refused".into()),
        "the host must not write into a buffer smaller than the plane"
    );
}

/// [`FakeHost`], remembering where each plane read was asked to write: the
/// address and length of the slice the host's own reader was handed.
#[derive(Default)]
struct Destinations {
    base: FakeHost,
    at: Vec<(usize, usize)>,
}

impl HostContext for Destinations {
    fn image(&self) -> ImageInfo {
        self.base.image()
    }
    fn view(&self) -> &ViewParams {
        self.base.view()
    }
    fn stack_info(&self) -> &StackInfo {
        self.base.stack_info()
    }
    fn read_plane_u16_into(&mut self, p: Plane, out: &mut [u16]) -> Result<(), PluginError> {
        self.at.push((out.as_ptr() as usize, out.len()));
        self.base.read_plane_u16_into(p, out)
    }
    fn read_plane_f32_into(&mut self, p: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        self.at.push((out.as_ptr() as usize, out.len()));
        self.base.read_plane_f32_into(p, out)
    }
    fn progress(&mut self, f: f32) -> bool {
        self.base.progress(f)
    }
    fn log(&mut self, m: &str) {
        self.base.log(m)
    }
}

/// Where the plugin below kept its two plane buffers, for the test to
/// compare with where the host wrote.
static PLUGIN_F32: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PLUGIN_U16: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A plane read through the C table decodes into the plugin's own buffer:
/// the slice the run's host is handed *is* the memory the plugin passed, so
/// a read costs the decode and nothing more — no plane-sized buffer of the
/// host's in between and no copy across.
///
/// It failed while the callbacks decoded into `HostCell`'s scratch and then
/// `copy_nonoverlapping`d it over: the host was handed the scratch.
#[test]
fn a_plane_is_decoded_into_the_plugins_own_buffer() {
    unsafe extern "C" fn run(
        host: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        use std::sync::atomic::Ordering::SeqCst;
        let h = &*host;
        let mut f = vec![f32::from_bits(0xABAB_ABAB); 4];
        let mut u = vec![0xABABu16; 4];
        PLUGIN_F32.store(f.as_ptr() as usize, SeqCst);
        PLUGIN_U16.store(u.as_ptr() as usize, SeqCst);
        let a = (h.read_plane_f32)(h.ctx, 0, 0, 0, f.as_mut_ptr(), 4);
        let b = (h.read_plane_u16)(h.ctx, 0, 0, 0, u.as_mut_ptr(), 4);
        let text = format!("{a:?} {b:?} {f:?} {u:?}");
        let s = &*sink;
        (s.set_outcome)(
            s.ctx,
            abi::FtOutcomeKind::Message,
            abi::FtStr::from_str(&text),
        );
        abi::FtStatus::Ok
    }

    let mut p = plugin_with_run!(run);
    let mut host = Destinations::default();
    let out = p.run(&mut host, &Params::new()).expect("run");
    assert_eq!(
        out,
        Outcome::Message("Ok Ok [1.0, 2.0, 3.0, 4.0] [1, 2, 3, 4]".into())
    );
    use std::sync::atomic::Ordering::SeqCst;
    assert_eq!(
        host.at,
        [(PLUGIN_F32.load(SeqCst), 4), (PLUGIN_U16.load(SeqCst), 4)],
        "the host decoded somewhere other than the plugin's buffer"
    );
}

/// Where the plugin below kept its two oversized buffers.
static ROOMY_F32: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ROOMY_U16: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A buffer with room for more than one plane is legal in C — `cap` is a
/// capacity, "at least `width * height`" — so it is read into, not refused:
/// the plane goes into its first `width * height` samples and the rest is
/// left as the plugin had it. The host's own reader is handed exactly the
/// plane, a slice of `need` and not of `cap`, since a slice read is refused
/// unless it is one plane long.
///
/// It fails if the callbacks build their slice over `cap`: the run's host
/// then refuses it, and every C plugin that over-allocates gets `Error`.
#[test]
fn a_buffer_larger_than_the_plane_takes_the_plane_and_keeps_its_tail() {
    unsafe extern "C" fn run(
        host: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        use std::sync::atomic::Ordering::SeqCst;
        let h = &*host;
        // The plane is 4 samples; these hold 6 and 7, honestly declared.
        let mut f = vec![f32::from_bits(0xABAB_ABAB); 6];
        let mut u = vec![0xABABu16; 7];
        ROOMY_F32.store(f.as_ptr() as usize, SeqCst);
        ROOMY_U16.store(u.as_ptr() as usize, SeqCst);
        let a = (h.read_plane_f32)(h.ctx, 0, 0, 0, f.as_mut_ptr(), 6);
        let b = (h.read_plane_u16)(h.ctx, 0, 0, 0, u.as_mut_ptr(), 7);
        let (plane, tail) = f.split_at(4);
        let tail: Vec<String> = tail.iter().map(|v| format!("{:x}", v.to_bits())).collect();
        let text = format!("{a:?} {b:?} {plane:?} {tail:?} {u:x?}");
        let s = &*sink;
        (s.set_outcome)(
            s.ctx,
            abi::FtOutcomeKind::Message,
            abi::FtStr::from_str(&text),
        );
        abi::FtStatus::Ok
    }

    let mut p = plugin_with_run!(run);
    let mut host = Destinations::default();
    let out = p.run(&mut host, &Params::new()).expect("run");
    assert_eq!(
        out,
        Outcome::Message(
            "Ok Ok [1.0, 2.0, 3.0, 4.0] [\"abababab\", \"abababab\"] \
             [1, 2, 3, 4, abab, abab, abab]"
                .into()
        )
    );
    use std::sync::atomic::Ordering::SeqCst;
    assert_eq!(
        host.at,
        [(ROOMY_F32.load(SeqCst), 4), (ROOMY_U16.load(SeqCst), 4)],
        "the host's reader was not handed exactly the plane of the plugin's buffer"
    );
}

/// A buffer the plane cannot be decoded into — null, honestly declared too
/// short, or misaligned for the sample type — is `BadArgument`, refused
/// before the run's host is asked, so not a byte of it is written. A
/// misaligned one is refused rather than written byte by byte because the
/// host decodes into it as a Rust slice, which no misaligned pointer may be.
#[test]
fn a_buffer_the_plane_cannot_go_into_is_refused_with_nothing_written() {
    unsafe extern "C" fn run(
        host: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let h = &*host;
        // Room for a plane and more, aligned for both sample types; every
        // byte 0xAB, so a write anywhere in it shows.
        let mut words = [0xABAB_ABABu32; 6];
        let base = words.as_mut_ptr();
        let odd = base.cast::<u8>().add(1);
        let null = std::ptr::null_mut();
        let got = [
            (h.read_plane_f32)(h.ctx, 0, 0, 0, null, 4),
            (h.read_plane_u16)(h.ctx, 0, 0, 0, null.cast(), 4),
            (h.read_plane_f32)(h.ctx, 0, 0, 0, base.cast(), 3),
            (h.read_plane_u16)(h.ctx, 0, 0, 0, base.cast(), 3),
            (h.read_plane_f32)(h.ctx, 0, 0, 0, odd.cast(), 4),
            (h.read_plane_u16)(h.ctx, 0, 0, 0, odd.cast(), 4),
        ];
        let untouched = words.iter().all(|&w| w == 0xABAB_ABAB);
        let text = format!("{got:?} untouched: {untouched}");
        let s = &*sink;
        (s.set_outcome)(
            s.ctx,
            abi::FtOutcomeKind::Message,
            abi::FtStr::from_str(&text),
        );
        abi::FtStatus::Ok
    }

    let mut p = plugin_with_run!(run);
    let mut host = Destinations::default();
    let out = p.run(&mut host, &Params::new()).expect("run");
    let refused = format!("{:?} untouched: true", [abi::FtStatus::BadArgument; 6]);
    assert_eq!(out, Outcome::Message(refused));
    assert!(host.at.is_empty(), "the host was asked: {:?}", host.at);
}

/// [`Typed`]'s one plane in the file's units: a negative, a fraction, a
/// value, and one past every integer type but `u16`'s range.
const TYPED: [f32; 4] = [-2.0, 0.4, 3.0, 300.0];

/// A [`FakeHost`] whose stack is of a stated type, holding [`TYPED`], and
/// remembering where each native read was asked to write.
struct Typed {
    base: FakeHost,
    ty: PixelType,
    at: Vec<(usize, usize)>,
}

impl Typed {
    fn new(ty: PixelType) -> Self {
        Typed {
            base: FakeHost::default(),
            ty,
            at: Vec::new(),
        }
    }
}

/// Where a native buffer starts.
fn address(out: &NativeMut<'_>) -> usize {
    match out {
        NativeMut::U8(s) => s.as_ptr() as usize,
        NativeMut::U16(s) => s.as_ptr() as usize,
        NativeMut::F32(s) => s.as_ptr() as usize,
        NativeMut::U32(s) => s.as_ptr() as usize,
        NativeMut::F64(s) => s.as_ptr() as usize,
    }
}

impl HostContext for Typed {
    fn image(&self) -> ImageInfo {
        ImageInfo {
            pixel_type: self.ty,
            ..self.base.image()
        }
    }
    fn view(&self) -> &ViewParams {
        self.base.view()
    }
    fn stack_info(&self) -> &StackInfo {
        self.base.stack_info()
    }
    fn read_plane_u16_into(&mut self, p: Plane, out: &mut [u16]) -> Result<(), PluginError> {
        self.base.read_plane_u16_into(p, out)
    }
    fn read_plane_f32_into(&mut self, p: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        fake_plane(p, out, TYPED)
    }
    fn read_plane_native(&mut self, p: Plane, mut out: NativeMut<'_>) -> Result<(), PluginError> {
        self.at.push((address(&out), out.len()));
        out.fits(&self.image(), p)?;
        let mut values = [0f32; 4];
        self.read_plane_f32_into(p, &mut values)?;
        out.narrow_from(self.ty, &values)
    }
    fn progress(&mut self, f: f32) -> bool {
        self.base.progress(f)
    }
    fn log(&mut self, m: &str) {
        self.base.log(m)
    }
}

/// Bytes a sample of `ty` takes, as the plugin below works it out.
fn sample_bytes(ty: abi::FtPixelType) -> usize {
    match ty {
        abi::FtPixelType::U8 => 1,
        abi::FtPixelType::U16 | abi::FtPixelType::I16 => 2,
        abi::FtPixelType::F64 => 8,
        _ => 4,
    }
}

/// Every type a stack can be stated in.
const EVERY_TYPE: [PixelType; 7] = [
    PixelType::U8,
    PixelType::U16,
    PixelType::I16,
    PixelType::F32,
    PixelType::U32,
    PixelType::I32,
    PixelType::F64,
];

/// The stack's shape, as a plugin asks for it.
///
/// # Safety
/// `h` must be the run's host table.
unsafe fn image_of(h: &abi::FtHost) -> abi::FtImageInfo {
    let mut info = std::mem::zeroed::<abi::FtImageInfo>();
    info.struct_size = std::mem::size_of::<abi::FtImageInfo>() as u32;
    assert_eq!((h.image_info)(h.ctx, &mut info), abi::FtStatus::Ok);
    info
}

/// Where the plugin below kept its buffer.
static NATIVE_AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A native read across the table writes the plane, in the stack's type and
/// this machine's byte order, into the plugin's own buffer: the slice the
/// run's host is handed is that memory, exactly a plane long.
///
/// The buffer is an allocation of exactly the plane's bytes, aligned only
/// for the type, so under Miri a host that wrote one byte past `cap_bytes`,
/// or read it as a wider type, fails.
#[test]
fn a_native_plane_crosses_into_the_plugins_buffer_in_the_stacks_type() {
    unsafe extern "C" fn run(
        host: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let h = &*host;
        let info = image_of(h);
        let bytes = sample_bytes(info.pixel_type);
        let len = (info.width * info.height) as usize * bytes;
        let layout = std::alloc::Layout::from_size_align(len, bytes).unwrap();
        let buf = std::alloc::alloc(layout);
        assert!(!buf.is_null());
        // Initialised, as the contract asks, and dirty, so a byte left
        // unwritten shows.
        std::ptr::write_bytes(buf, 0xab, len);
        NATIVE_AT.store(buf as usize, std::sync::atomic::Ordering::SeqCst);
        let st = (h.read_plane_native)(h.ctx, 0, 0, 0, buf.cast(), len as u64);
        let got = std::slice::from_raw_parts(buf, len).to_vec();
        std::alloc::dealloc(buf, layout);
        let text = format!("{st:?} {got:02x?}");
        let s = &*sink;
        (s.set_outcome)(
            s.ctx,
            abi::FtOutcomeKind::Message,
            abi::FtStr::from_str(&text),
        );
        abi::FtStatus::Ok
    }

    let mut p = plugin_with_run!(run);
    for ty in EVERY_TYPE {
        let mut host = Typed::new(ty);
        let out = p.run(&mut host, &Params::new()).expect("run");
        let want: Vec<u8> = match ty {
            PixelType::U8 => vec![0, 0, 3, 255],
            PixelType::U16 => [0u16, 0, 3, 300]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect(),
            PixelType::I16 => [-2i16, 0, 3, 300]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect(),
            PixelType::F32 => TYPED.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            PixelType::U32 => [0u32, 0, 3, 300]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect(),
            PixelType::I32 => [-2i32, 0, 3, 300]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect(),
            PixelType::F64 => TYPED
                .iter()
                .flat_map(|&v| f64::from(v).to_ne_bytes())
                .collect(),
        };
        assert_eq!(out, Outcome::Message(format!("Ok {want:02x?}")), "{ty:?}");
        assert_eq!(
            host.at,
            [(NATIVE_AT.load(std::sync::atomic::Ordering::SeqCst), 4)],
            "{ty:?}: the host decoded somewhere other than the plugin's buffer"
        );
    }
}

/// A native buffer the plane cannot be decoded into — null, a byte short of
/// the plane, or misaligned for the stack's type — is `BadArgument`, refused
/// before the run's host is asked, so not a byte of it is written. Aligned
/// for `u16` is not aligned for `f32`, nor that for `f64`: the type decides.
/// A `u8` buffer is aligned wherever it starts, so for `U8` only the first
/// two apply.
#[test]
fn a_native_buffer_the_plane_cannot_go_into_is_refused_with_nothing_written() {
    unsafe extern "C" fn run(
        host: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let h = &*host;
        let info = image_of(h);
        let bytes = sample_bytes(info.pixel_type);
        let plane = (info.width * info.height) as u64 * bytes as u64;
        // Room for a plane and more, aligned for every type; every byte
        // 0xAB, so a write anywhere in it shows.
        let mut words = [0xABAB_ABAB_ABAB_ABABu64; 6];
        let base = words.as_mut_ptr().cast::<u8>();
        let mut got = vec![
            (h.read_plane_native)(h.ctx, 0, 0, 0, std::ptr::null_mut(), plane),
            (h.read_plane_native)(h.ctx, 0, 0, 0, base.cast(), plane - 1),
        ];
        if bytes >= 2 {
            got.push((h.read_plane_native)(
                h.ctx,
                0,
                0,
                0,
                base.add(1).cast(),
                plane,
            ));
        }
        if bytes >= 4 {
            got.push((h.read_plane_native)(
                h.ctx,
                0,
                0,
                0,
                base.add(2).cast(),
                plane,
            ));
        }
        if bytes == 8 {
            got.push((h.read_plane_native)(
                h.ctx,
                0,
                0,
                0,
                base.add(4).cast(),
                plane,
            ));
        }
        let untouched = words.iter().all(|&w| w == 0xABAB_ABAB_ABAB_ABAB);
        let text = format!("{got:?} untouched: {untouched}");
        let s = &*sink;
        (s.set_outcome)(
            s.ctx,
            abi::FtOutcomeKind::Message,
            abi::FtStr::from_str(&text),
        );
        abi::FtStatus::Ok
    }

    let mut p = plugin_with_run!(run);
    for (ty, refusals) in [
        (PixelType::U8, 2),
        (PixelType::U16, 3),
        (PixelType::I16, 3),
        (PixelType::F32, 4),
        (PixelType::U32, 4),
        (PixelType::I32, 4),
        (PixelType::F64, 5),
    ] {
        let mut host = Typed::new(ty);
        let out = p.run(&mut host, &Params::new()).expect("run");
        let refused = format!(
            "{:?} untouched: true",
            vec![abi::FtStatus::BadArgument; refusals]
        );
        assert_eq!(out, Outcome::Message(refused), "{ty:?}");
        assert!(
            host.at.is_empty(),
            "{ty:?}: the host was asked: {:?}",
            host.at
        );
    }
}

/// Asks the type of the stack, then reads its plane in that type into an
/// allocation of exactly the plane's bytes, aligned only for the type, and
/// says what it was told and what it got.
///
/// # Safety
/// `h` must be the call's host table.
unsafe fn tell_and_read(h: &abi::FtHost) -> String {
    let info = image_of(h);
    let bytes = sample_bytes(info.pixel_type);
    let len = (info.width * info.height) as usize * bytes;
    let layout = std::alloc::Layout::from_size_align(len, bytes).unwrap();
    let buf = std::alloc::alloc(layout);
    assert!(!buf.is_null());
    std::ptr::write_bytes(buf, 0xab, len);
    let st = (h.read_plane_native)(h.ctx, 0, 0, 0, buf.cast(), len as u64);
    let got = std::slice::from_raw_parts(buf, len).to_vec();
    std::alloc::dealloc(buf, layout);
    format!("{} {st:?} {got:02x?}", info.pixel_type.0)
}

/// A plugin's run that says, as its outcome, what [`tell_and_read`] found.
unsafe extern "C" fn told_and_read(
    host: *const abi::FtHost,
    _v: *const abi::FtValue,
    _n: u64,
    sink: *const abi::FtSink,
) -> abi::FtStatus {
    let text = tell_and_read(&*host);
    let s = &*sink;
    (s.set_outcome)(
        s.ctx,
        abi::FtOutcomeKind::Message,
        abi::FtStr::from_str(&text),
    );
    abi::FtStatus::Ok
}

/// What [`told_and_read_export`] found, an export having nothing to return
/// but a status.
static EXPORTED: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// An exporter's export that keeps what [`tell_and_read`] found in
/// [`EXPORTED`].
unsafe extern "C" fn told_and_read_export(
    _p: abi::FtStr,
    _v: *const abi::FtValue,
    _n: u64,
    host: *const abi::FtHost,
) -> abi::FtStatus {
    let text = tell_and_read(&*host);
    *EXPORTED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(text);
    abi::FtStatus::Ok
}

/// A dialog of one label, the number of the type the stack was said to be.
unsafe extern "C" fn declares_told_type(
    h: *const abi::FtHost,
    sink: *const abi::FtParamSink,
) -> abi::FtStatus {
    let told = image_of(&*h).pixel_type.0.to_string();
    let s = &*sink;
    let decl = abi::FtParamDecl {
        label: abi::FtStr::from_str(&told),
        ..label_decl()
    };
    (s.push)(s.ctx, &decl)
}

/// The type a plugin of `minor` must be told a stack of `ty` is.
fn told_at(minor: u32, ty: PixelType) -> abi::FtPixelType {
    match ty {
        PixelType::U32 | PixelType::I32 | PixelType::F64 if minor < 10 => abi::FtPixelType::F32,
        PixelType::U8 => abi::FtPixelType::U8,
        PixelType::U16 => abi::FtPixelType::U16,
        PixelType::I16 => abi::FtPixelType::I16,
        PixelType::F32 => abi::FtPixelType::F32,
        PixelType::U32 => abi::FtPixelType::U32,
        PixelType::I32 => abi::FtPixelType::I32,
        PixelType::F64 => abi::FtPixelType::F64,
    }
}

/// What [`tell_and_read`] must have found, through `what`, for a plugin of
/// `minor` on `host`: the type [`told_at`] says, and below minor 10 for a
/// wide stack the plane's `f32` values with the run's host not asked for the
/// stack's own samples; otherwise one native read of the host.
fn check_told(what: &str, minor: u32, ty: PixelType, text: &str, host: &Typed) {
    let f32_bytes: Vec<u8> = TYPED.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let (told, rest) = text.split_once(' ').unwrap();
    let told: u32 = told.parse().unwrap();
    if minor < 10 {
        assert!(told <= 3, "{what}, minor {minor}, {ty:?}: told type {told}");
    }
    assert_eq!(told, told_at(minor, ty).0, "{what}, minor {minor}, {ty:?}");
    let wide = matches!(ty, PixelType::U32 | PixelType::I32 | PixelType::F64);
    if minor < 10 && wide {
        assert_eq!(
            rest,
            format!("{:?} {f32_bytes:02x?}", abi::FtStatus::Ok),
            "{what}, minor {minor}, {ty:?}: not the plane's f32 values"
        );
        assert!(
            host.at.is_empty(),
            "{what}, minor {minor}, {ty:?}: the stack's own samples were read: {:?}",
            host.at
        );
    } else {
        assert_eq!(
            host.at.len(),
            1,
            "{what}, minor {minor}, {ty:?}: {:?}",
            host.at
        );
    }
}

/// An exporter whose export is [`told_and_read_export`] and whose dialog is
/// [`declares_told_type`], loaded as a library's, of `minor`.
fn exporter_telling_type(minor: u32) -> LoadedExporter {
    unsafe extern "C" fn query(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        let vt = abi::FtExporterVtable {
            params: declares_told_type,
            export: told_and_read_export,
            ..exporter_vtable()
        };
        let ext = abi::FtStr::from_str("zzz");
        let ft = one_file_type(&ext);
        let desc = exporter_desc(&vt, &ft, "dev.test.tells-type-export");
        let r = &mut *reg;
        (r.add_exporter)(r.ctx, &desc)
    }
    let mut e = load(query).expect("loads").exporters.remove(0);
    // What `register_with` records once a registration returns.
    e.plugin_abi_minor = minor;
    e
}

/// A plugin built before the wide types — minor 9, or a library that wrote
/// no minor at all — is never told of `U32`, `I32` or `F64`, values of an
/// open enum it would take for another type of another size. Such a stack is
/// `F32` to it, as every 32- and 64-bit stack was, and its native read is the
/// plane's `f32` values, four bytes a sample, not the stack's own samples:
/// the run's host is not asked for those at all. The buffer is an allocation
/// of exactly the four-byte plane the plugin was told to make, so under Miri
/// a host that wrote a double's eight bytes a sample into it fails. Every
/// other type is told and read as a plugin of this minor has it, and that
/// plugin is told the wide types as they are. An exporter, which reaches the
/// stack through the same table, in its export and its dialog, is held to
/// the same.
#[test]
fn a_plugin_built_before_the_wide_types_is_never_told_of_them() {
    for minor in [0, 9, abi::ABI_MINOR] {
        let mut p = plugin_with_run!(told_and_read, minor);
        let mut e = exporter_telling_type(minor);
        for ty in EVERY_TYPE {
            let mut host = Typed::new(ty);
            let out = p.run(&mut host, &Params::new()).expect("run");
            let Outcome::Message(text) = out else {
                panic!("minor {minor}, {ty:?}: {out:?}");
            };
            check_told("a run", minor, ty, &text, &host);

            let mut host = Typed::new(ty);
            let request = fasttiff_plugin_api::ExportRequest {
                path: "told.zzz".into(),
                params: Params::new(),
            };
            e.export(&request, &mut host).expect("export");
            let text = EXPORTED
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .expect("the export ran");
            check_told("an export", minor, ty, &text, &host);

            let decls = e.dialog(&Typed::new(ty)).expect("a dialog");
            assert_eq!(
                decls[0].label,
                told_at(minor, ty).0.to_string(),
                "an export's dialog, minor {minor}, {ty:?}"
            );
        }
    }
}

/// And a dialog, declared through the same table, is told the same: `F32`
/// for a wide stack below minor 10, the stack's own type from it.
#[test]
fn a_dialog_of_a_plugin_built_before_the_wide_types_is_told_f32() {
    static VT: std::sync::OnceLock<abi::FtPluginVtable> = std::sync::OnceLock::new();
    let vt = VT.get_or_init(|| abi::FtPluginVtable {
        struct_size: std::mem::size_of::<abi::FtPluginVtable>() as u32,
        _pad: 0,
        params: declares_told_type,
        run: ok_run,
        last_error: no_error,
    });
    let desc = desc_for(vt, "dev.test.tells-type");
    for (minor, ty, want) in [
        (9, PixelType::I32, abi::FtPixelType::F32),
        (9, PixelType::F64, abi::FtPixelType::F32),
        (9, PixelType::I16, abi::FtPixelType::I16),
        (10, PixelType::I32, abi::FtPixelType::I32),
        (10, PixelType::F64, abi::FtPixelType::F64),
    ] {
        let mut c = Collector {
            source: Some(src().to_path_buf()),
            ..Default::default()
        };
        // SAFETY: a valid descriptor that outlives the call.
        let st = unsafe {
            add_plugin_cb(
                &mut c as *mut Collector as *mut std::ffi::c_void,
                &*desc as *const abi::FtPluginDesc,
            )
        };
        assert_eq!(st, abi::FtStatus::Ok);
        let mut p = c.plugins.remove(0);
        p.plugin_abi_minor = minor;
        let decls = p.dialog(&Typed::new(ty)).expect("a dialog");
        assert_eq!(decls[0].label, want.0.to_string(), "minor {minor}, {ty:?}");
    }
}

/// What a plugin is told, by the minor it was built against: the wide types
/// only from minor 10, every other type at every minor.
#[test]
fn the_wide_types_are_reported_from_minor_10() {
    for ty in EVERY_TYPE {
        let wide = matches!(ty, PixelType::U32 | PixelType::I32 | PixelType::F64);
        for minor in [0, 8, 9] {
            let want = if wide { PixelType::F32 } else { ty };
            assert_eq!(reported_type(ty, minor), want, "{ty:?} at minor {minor}");
        }
        for minor in [10, 11, u32::MAX] {
            assert_eq!(reported_type(ty, minor), ty, "{ty:?} at minor {minor}");
        }
    }
}

/// A plane the stack does not have must come back as `OutOfRange`, not as
/// zeros the plugin would silently process.
#[test]
fn a_plane_outside_the_stack_is_refused() {
    unsafe extern "C" fn run(
        host: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let h = &*host;
        let mut buf = [0.0f32; 4];
        let st = (h.read_plane_f32)(h.ctx, 0, 0, 99, buf.as_mut_ptr(), 4);
        let s = &*sink;
        (s.set_outcome)(
            s.ctx,
            abi::FtOutcomeKind::Message,
            abi::FtStr::from_str(if st == abi::FtStatus::OutOfRange {
                "out of range"
            } else {
                "allowed"
            }),
        );
        abi::FtStatus::Ok
    }
    let mut p = plugin_with_run!(run);
    let out = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect("run");
    assert_eq!(out, Outcome::Message("out of range".into()));
}

/// Cancellation has to reach the plugin, or a long run cannot be stopped.
#[test]
fn a_cancelled_host_reports_false_through_the_boundary() {
    unsafe extern "C" fn run(
        host: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let h = &*host;
        let keep = (h.progress)(h.ctx, 0.5);
        let s = &*sink;
        if keep == 0 {
            (s.set_outcome)(s.ctx, abi::FtOutcomeKind::Nothing, abi::FtStr::EMPTY);
            return abi::FtStatus::Cancelled;
        }
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::Nothing, abi::FtStr::EMPTY);
        abi::FtStatus::Ok
    }
    let mut p = plugin_with_run!(run);

    let mut host = FakeHost::default();
    assert_eq!(
        p.run(&mut host, &Params::new()).expect("run"),
        Outcome::Nothing
    );

    let mut host = FakeHost {
        cancel: true,
        ..Default::default()
    };
    assert_eq!(
        p.run(&mut host, &Params::new()).expect("run"),
        Outcome::Cancelled
    );
}

/// What a plugin logs must arrive as text, and rubbish must simply not arrive.
#[test]
fn logging_crosses_and_unreadable_log_lines_are_dropped() {
    unsafe extern "C" fn run(
        host: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        static BAD: [u8; 2] = [0xFF, 0xFE];
        let h = &*host;
        (h.log)(h.ctx, abi::FtStr::from_str("hello"));
        (h.log)(
            h.ctx,
            abi::FtStr {
                ptr: BAD.as_ptr(),
                len: 2,
            },
        );
        let s = &*sink;
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::Nothing, abi::FtStr::EMPTY);
        abi::FtStatus::Ok
    }
    let mut p = plugin_with_run!(run);
    let mut host = FakeHost::default();
    p.run(&mut host, &Params::new()).expect("run");
    assert_eq!(host.logged, vec!["hello".to_string()]);
}

/// The host's callbacks run in plugin frames, so a panic in *host* code has the
/// same abort shim to worry about — and here `catch_unwind` genuinely does the
/// work, because the guard is inside the callback rather than outside it.
#[test]
fn a_panic_in_the_hosts_own_callback_is_contained() {
    /// A host whose `log` is broken. Contrived, but the class is not: every
    /// callback runs viewer code, and viewer code can have bugs.
    struct BrokenHost(FakeHost);
    impl HostContext for BrokenHost {
        fn image(&self) -> ImageInfo {
            self.0.image()
        }
        fn view(&self) -> &ViewParams {
            self.0.view()
        }
        fn stack_info(&self) -> &StackInfo {
            self.0.stack_info()
        }
        fn read_plane_u16_into(&mut self, p: Plane, o: &mut [u16]) -> Result<(), PluginError> {
            self.0.read_plane_u16_into(p, o)
        }
        fn read_plane_f32_into(&mut self, p: Plane, o: &mut [f32]) -> Result<(), PluginError> {
            self.0.read_plane_f32_into(p, o)
        }
        fn progress(&mut self, _f: f32) -> bool {
            panic!("the host's progress reporting is broken");
        }
        fn log(&mut self, _m: &str) {
            panic!("the host's logging is broken");
        }
    }

    unsafe extern "C" fn run(
        host: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let h = &*host;
        // Both of these panic inside the host. The plugin must survive them
        // and be able to finish; a broken host callback is not a reason to
        // lose the work a plugin has already done.
        (h.log)(h.ctx, abi::FtStr::from_str("anything"));
        let keep = (h.progress)(h.ctx, 0.5);
        let s = &*sink;
        (s.set_outcome)(
            s.ctx,
            abi::FtOutcomeKind::Message,
            // A panicking `progress` reads as "stop", which is the safe way
            // round: it cannot make a run continue forever.
            abi::FtStr::from_str(if keep == 0 {
                "told to stop"
            } else {
                "continued"
            }),
        );
        abi::FtStatus::Ok
    }

    let mut p = plugin_with_run!(run);
    let mut host = BrokenHost(FakeHost::default());
    let out = p
        .run(&mut host, &Params::new())
        .expect("the run must survive");
    assert_eq!(out, Outcome::Message("told to stop".into()));
}

// --- values from a version this host has never heard of ---------------------

/// The reason every enumeration crossing this boundary is a `u32` newtype and
/// not a Rust `enum`.
///
/// A plugin built against a later minor version may hand back a value this host
/// does not know — that is the *documented* evolution path, not an abuse. With
/// a real `enum` in the signature, receiving it would be undefined behaviour
/// before a single line of checking code could run. With a newtype it is
/// ordinary data, and these tests are about what the host then does with it.
#[test]
fn an_unknown_status_is_data_rather_than_undefined_behaviour() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        _s: *const abi::FtSink,
    ) -> abi::FtStatus {
        // Not a status this ABI defines. Under `#[repr(u32)] enum` this line
        // alone would be UB on the host's side of the return.
        abi::FtStatus(4242)
    }
    let mut p = plugin_with_run!(run);
    let err = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect_err("an unknown status cannot be a success");
    // Reported by number, so a user can quote it.
    assert!(err.to_string().contains("4242"), "{err}");
}

#[test]
fn an_unknown_outcome_kind_is_refused_rather_than_ignored() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind(99), abi::FtStr::EMPTY);
        abi::FtStatus::Ok
    }
    let mut p = plugin_with_run!(run);
    let err = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect_err("an unknown outcome must not be silently dropped");
    assert!(
        err.to_string().contains("needs a newer FastTIFF"),
        "the message should say what to do about it: {err}"
    );
}

#[test]
fn an_unknown_sample_format_is_refused() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        (s.begin_image)(
            s.ctx,
            2,
            2,
            1,
            1,
            1,
            abi::FtPixelType(77),
            abi::FtStr::EMPTY,
        );
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY);
        abi::FtStatus::Ok
    }
    let mut p = plugin_with_run!(run);
    let err = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect_err("an unknown sample format must be refused");
    assert!(err.to_string().contains("sample format"), "{err}");
}

/// A control the host cannot draw becomes a *visible* label rather than a gap.
/// Dropping it silently would show a dialog quietly missing a setting the
/// plugin expects the user to make.
#[test]
fn an_unknown_control_kind_becomes_a_visible_label() {
    unsafe extern "C" fn params(
        _h: *const abi::FtHost,
        sink: *const abi::FtParamSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        let mut decl = label_decl();
        decl.kind = abi::FtParamKind(64);
        decl.label = abi::FtStr::from_str("Wavelet order");
        (s.push)(s.ctx, &decl);
        abi::FtStatus::Ok
    }
    static VT: std::sync::OnceLock<abi::FtPluginVtable> = std::sync::OnceLock::new();
    let vt = VT.get_or_init(|| abi::FtPluginVtable {
        struct_size: std::mem::size_of::<abi::FtPluginVtable>() as u32,
        _pad: 0,
        params,
        run: ok_run,
        last_error: no_error,
    });
    let desc = desc_for(vt, "dev.test.futurekind");
    let mut c = Collector {
        source: Some(src().to_path_buf()),
        ..Default::default()
    };
    // SAFETY: a valid descriptor that outlives the call.
    unsafe {
        add_plugin_cb(
            &mut c as *mut Collector as *mut std::ffi::c_void,
            desc as *const abi::FtPluginDesc,
        )
    };
    let decls = c.plugins[0].params(&FakeHost::default());
    assert_eq!(decls.len(), 1, "the control must not vanish");
    assert_eq!(decls[0].kind, ParamKind::Label);
    assert!(
        decls[0].label.contains("Wavelet order") && decls[0].label.contains("newer FastTIFF"),
        "the user should see which control is missing and why: {:?}",
        decls[0].label
    );
}

/// Signed samples: declared `I16`, carried in the `U16` lane as raw bits.
/// This pairing used to be rejected by `validate`, which made `PixelType::I16`
/// a type a plugin could name and never successfully use.
#[test]
fn a_signed_result_crosses_and_validates() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        (s.begin_image)(
            s.ctx,
            2,
            2,
            1,
            1,
            1,
            abi::FtPixelType::I16,
            abi::FtStr::from_str("signed"),
        );
        // The bit patterns of -2, -1, 0, 1.
        let plane: [u16; 4] = [(-2i16) as u16, (-1i16) as u16, 0u16, 1u16];
        (s.push_plane)(s.ctx, plane.as_ptr() as *const std::ffi::c_void, 4);
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY);
        abi::FtStatus::Ok
    }
    let mut p = plugin_with_run!(run);
    let out = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect("run");
    let Outcome::NewDocument(img) = out else {
        panic!("expected a document, got {out:?}");
    };
    assert_eq!(img.pixel_type, PixelType::I16, "the declaration is kept");
    assert_eq!(
        img.planes,
        vec![PlaneData::U16(vec![65534, 65535, 0, 1])],
        "the bits must arrive untouched"
    );
    img.validate()
        .expect("I16 in the U16 lane is a valid pairing");

    // And it becomes a real signed TIFF rather than being reinterpreted.
    let stack = crate::plugins::to_stack(&img, None, false).expect("open");
    assert_eq!(stack.dimensions(), Some((2, 2)));
}

/// The 32-bit integer and double results cross as their bits, an `I32`'s in
/// the `U32` lane as an `I16`'s are in `U16`: the ends of the signed range,
/// and a `NaN` with a payload, arrive as they left, and the declaration is
/// kept. Whole in memory here; streamed in the test after.
#[test]
fn a_wide_result_crosses_as_its_bits() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        values: *const abi::FtValue,
        n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        // The first value says which: an integer result, or a double one.
        let double = n > 0 && (*values).b != 0;
        let ty = if double {
            abi::FtPixelType::F64
        } else {
            abi::FtPixelType::I32
        };
        (s.begin_image)(s.ctx, 2, 2, 1, 1, 1, ty, abi::FtStr::from_str("wide"));
        let st = if double {
            (s.push_plane)(s.ctx, WIDE_F64.as_ptr().cast(), 4)
        } else {
            (s.push_plane)(s.ctx, WIDE_I32.as_ptr().cast(), 4)
        };
        if st != abi::FtStatus::Ok {
            return st;
        }
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY)
    }
    let mut p = plugin_with_run!(run);
    for double in [false, true] {
        let mut params = Params::new();
        params.set("double", ParamValue::Bool(double));
        let mut host = FakeHost::default();
        let out = p.run(&mut host, &params).expect("run");
        let Outcome::NewDocument(img) = out else {
            panic!("expected a document, got {out:?}");
        };
        img.validate().expect("a wide result in its lane is valid");
        if double {
            assert_eq!(img.pixel_type, PixelType::F64);
            let PlaneData::F64(got) = &img.planes[0] else {
                panic!("{:?}", img.planes[0]);
            };
            let bits: Vec<u64> = got.iter().map(|v| v.to_bits()).collect();
            assert_eq!(bits, WIDE_F64.map(f64::to_bits));
        } else {
            assert_eq!(img.pixel_type, PixelType::I32);
            assert_eq!(img.planes, vec![PlaneData::U32(WIDE_I32.to_vec())]);
        }
    }
}

/// The signed ends and their neighbours, as the bits an `I32` result's
/// samples travel as.
const WIDE_I32: [u32; 4] = [
    i32::MIN as u32,
    -(i32::MAX) as u32,
    -1i32 as u32,
    i32::MAX as u32,
];

/// Doubles `f32` cannot hold, and a `NaN` with a payload.
const WIDE_F64: [f64; 4] = [
    16_777_217.0,
    -(i32::MAX as f64),
    0.1,
    f64::from_bits(0x7ff8_0000_dead_beef),
];

/// Streamed, the same planes go to the host's `push_plane` in their lanes, and
/// the host's `begin_image` hears the wide declaration.
#[test]
fn a_streamed_wide_result_reaches_the_host_in_its_lanes() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        let name = abi::FtStr::from_str("wide");
        (s.begin_image)(s.ctx, 2, 2, 1, 1, 2, abi::FtPixelType::U32, name);
        (s.push_plane)(s.ctx, WIDE_I32.as_ptr().cast(), 4);
        (s.push_plane)(s.ctx, [u32::MAX; 4].as_ptr().cast(), 4);
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY)
    }
    let mut p = plugin_with_run!(run);
    let mut host = StreamingHost::default();
    let out = p.run(&mut host, &Params::new()).expect("runs");
    assert!(matches!(out, Outcome::Streamed { .. }), "{out:?}");
    assert_eq!(host.begun[0].pixel_type, PixelType::U32);
    assert_eq!(
        host.planes,
        vec![
            PlaneData::U32(WIDE_I32.to_vec()),
            PlaneData::U32(vec![u32::MAX; 4])
        ]
    );
}

/// A plane pushed at an address not aligned for its samples is refused, as a
/// null one is: a Rust slice over it would be undefined behaviour whether or
/// not it was read. A `u8` plane is aligned wherever it starts.
#[test]
fn a_plane_pushed_misaligned_for_its_type_is_refused() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        let words = [0u64; 6];
        let odd = words.as_ptr().cast::<u8>().add(4);
        (s.begin_image)(
            s.ctx,
            2,
            2,
            1,
            1,
            1,
            abi::FtPixelType::F64,
            abi::FtStr::from_str("odd"),
        );
        let st = (s.push_plane)(s.ctx, odd.cast(), 4);
        (s.set_outcome)(
            s.ctx,
            abi::FtOutcomeKind::Message,
            abi::FtStr::from_str(&format!("{st:?}")),
        );
        abi::FtStatus::Ok
    }
    let mut p = plugin_with_run!(run);
    let err = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect_err("a misaligned plane must not be taken");
    assert!(err.to_string().contains("not aligned"), "{err}");
}

/// A host whose `f64` read holds what `f32` cannot, and which can tell plane
/// (0, 0, 1) is one the file cannot hold.
#[derive(Default)]
struct Exact {
    base: FakeHost,
}

impl HostContext for Exact {
    fn image(&self) -> ImageInfo {
        ImageInfo {
            frames: 2,
            ..self.base.image()
        }
    }
    fn view(&self) -> &ViewParams {
        self.base.view()
    }
    fn stack_info(&self) -> &StackInfo {
        self.base.stack_info()
    }
    fn read_plane_u16_into(&mut self, p: Plane, out: &mut [u16]) -> Result<(), PluginError> {
        self.base.read_plane_u16_into(p, out)
    }
    fn read_plane_f32_into(&mut self, p: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        self.base.read_plane_f32_into(p, out)
    }
    fn read_plane_f64_into(&mut self, p: Plane, out: &mut [f64]) -> Result<(), PluginError> {
        fake_plane(p, out, WIDE_F64)
    }
    fn check_plane(&self, p: Plane) -> Result<usize, PluginError> {
        match (p.c, p.z, p.t) {
            (0, 0, 0) => Ok(4),
            (0, 0, 1) => Err(PluginError::failed("the file cannot hold this plane")),
            _ => Err(PluginError::OutOfRange(format!("{p:?}"))),
        }
    }
    fn progress(&mut self, f: f32) -> bool {
        self.base.progress(f)
    }
    fn log(&mut self, m: &str) {
        self.base.log(m)
    }
}

/// The two calls minor 10 appended to the host table reach the run's host:
/// an `f64` read arrives exactly in the plugin's buffer, `NaN` payload and
/// all, and `check_plane` says what the host says — readable, a plane the
/// file cannot hold, or one the stack lacks — without a buffer.
#[test]
fn an_f64_read_and_a_plane_check_cross_the_table() {
    unsafe extern "C" fn run(
        host: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let h = &*host;
        let mut out = [0f64; 4];
        let read = (h.read_plane_f64)(h.ctx, 0, 0, 0, out.as_mut_ptr(), 4);
        let short = (h.read_plane_f64)(h.ctx, 0, 0, 0, out.as_mut_ptr(), 3);
        let bits = out.map(f64::to_bits);
        let checks = [
            (h.check_plane)(h.ctx, 0, 0, 0),
            (h.check_plane)(h.ctx, 0, 0, 1),
            (h.check_plane)(h.ctx, 0, 0, 2),
            (h.check_plane)(h.ctx, u64::MAX, 0, 0),
        ];
        let text = format!("{read:?} {short:?} {bits:x?} {checks:?}");
        let s = &*sink;
        (s.set_outcome)(
            s.ctx,
            abi::FtOutcomeKind::Message,
            abi::FtStr::from_str(&text),
        );
        abi::FtStatus::Ok
    }
    let mut p = plugin_with_run!(run);
    let out = p.run(&mut Exact::default(), &Params::new()).expect("run");
    let want = format!(
        "{:?} {:?} {:x?} {:?}",
        abi::FtStatus::Ok,
        abi::FtStatus::BadArgument,
        WIDE_F64.map(f64::to_bits),
        [
            abi::FtStatus::Ok,
            abi::FtStatus::Error,
            abi::FtStatus::OutOfRange,
            abi::FtStatus::OutOfRange
        ]
    );
    assert_eq!(out, Outcome::Message(want));
}

/// Asks, while its dialog is declared, whether each of four planes can be
/// read, and declares a label saying what it was told about each.
#[derive(Default)]
struct AsksPlanes;

impl Plugin for AsksPlanes {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.test.asks-planes", "Asks planes")
    }
    fn params(&self, host: &dyn HostContext) -> Vec<ParamDecl> {
        [(0, 0, 0), (0, 0, 1), (0, 0, 2), (9, 9, 9)]
            .into_iter()
            .enumerate()
            .map(|(i, (c, z, t))| {
                let answer = match host.check_plane(Plane::new(c, z, t)) {
                    Ok(n) => format!("Ok({n})"),
                    Err(PluginError::OutOfRange(_)) => "OutOfRange".into(),
                    Err(PluginError::Failed(_)) => "Failed".into(),
                    Err(e) => format!("{e:?}"),
                };
                ParamDecl::new(format!("p{i}"), answer, ParamKind::Label)
            })
            .collect()
    }
    fn run(&mut self, _h: &mut dyn HostContext, _p: &Params) -> Result<Outcome, PluginError> {
        Ok(Outcome::Nothing)
    }
}

/// A dialog is told what the host says about a plane: readable, one the file
/// cannot hold, one outside the stack. The shim a dialog is declared through
/// left `check_plane` to the default, so once minor 10 put the call on the
/// table a dialog heard `Ok` for all four.
#[test]
fn a_dialog_asking_whether_a_plane_can_be_read_hears_the_host() {
    let p = plugin_of::<AsksPlanes>().expect("registers");
    let decls = p.dialog(&Exact::default()).expect("a dialog");
    assert_eq!(
        decls.iter().map(|d| d.label.as_str()).collect::<Vec<_>>(),
        ["Ok(4)", "Failed", "OutOfRange", "OutOfRange"]
    );
}

/// No plane can be read during an import, as no stack is open: the table an
/// importer is handed says so. The default found plane (0, 0, 0) in the
/// shim's zero-sized image and said it could be read.
#[test]
fn no_plane_can_be_read_during_an_import() {
    struct Quiet;
    impl ImportHost for Quiet {
        fn progress(&mut self, _f: f32) -> bool {
            true
        }
        fn log(&mut self, _m: &str) {}
    }
    let mut quiet = Quiet;
    let mut shim = ImportOnly(&mut quiet);
    let cell = Gated::new(HostCell::new(
        &mut shim,
        String::new(),
        String::new(),
        abi::ABI_MINOR,
    ));
    let table = host_table(&cell);
    for (c, z, t) in [(0, 0, 0), (0, 0, 1)] {
        // SAFETY: the table's own context, alive for the call.
        let st = unsafe { (table.check_plane)(table.ctx, c, z, t) };
        assert_eq!(st, abi::FtStatus::OutOfRange, "({c}, {z}, {t})");
    }
}

/// What a library's registration says it was built against is kept on what
/// it registered: a library of minor 8 is a minor-8 plugin, one that writes
/// nothing there says 0, and a built-in registered in this process says the
/// minor it was compiled with.
#[test]
fn what_a_plugin_was_built_against_is_recorded() {
    unsafe extern "C" fn minor_8(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        static VT: abi::FtPluginVtable = abi::FtPluginVtable {
            struct_size: std::mem::size_of::<abi::FtPluginVtable>() as u32,
            _pad: 0,
            params: NO_DECLS,
            run: ok_run,
            last_error: no_error,
        };
        let desc = desc_for(&VT, "dev.test.minor8");
        let r = &mut *reg;
        r.plugin_abi_minor = 8;
        (r.add_plugin)(r.ctx, desc)
    }
    unsafe extern "C" fn says_nothing(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        static VT: abi::FtPluginVtable = abi::FtPluginVtable {
            struct_size: std::mem::size_of::<abi::FtPluginVtable>() as u32,
            _pad: 0,
            params: NO_DECLS,
            run: ok_run,
            last_error: no_error,
        };
        let desc = desc_for(&VT, "dev.test.minor0");
        let r = &mut *reg;
        (r.add_plugin)(r.ctx, desc)
    }
    let loaded = load(minor_8).expect("loads");
    assert_eq!(loaded.plugins[0].plugin_abi_minor(), 8);
    let loaded = load(says_nothing).expect("loads");
    assert_eq!(loaded.plugins[0].plugin_abi_minor(), 0);

    assert_eq!(
        plugin_of::<Counter>()
            .expect("registers")
            .plugin_abi_minor(),
        abi::ABI_MINOR
    );
    assert_eq!(
        importer_of::<NoImport>()
            .expect("registers")
            .plugin_abi_minor(),
        abi::ABI_MINOR
    );
    assert_eq!(
        exporter_of::<NoExport>()
            .expect("registers")
            .plugin_abi_minor(),
        abi::ABI_MINOR
    );
}

/// An importer that reads nothing, for what its registration records.
#[derive(Default)]
struct NoImport;

impl Importer for NoImport {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.test.noimport", "No import")
    }
    fn file_types(&self) -> Vec<FileType> {
        vec![FileType::new("Nothing", &["nothing"])]
    }
    fn import(
        &mut self,
        _r: &ImportRequest,
        _h: &mut dyn ImportHost,
    ) -> Result<ImportResult, PluginError> {
        Err(PluginError::unsupported("nothing to import"))
    }
}

/// An exporter that writes nothing, likewise.
#[derive(Default)]
struct NoExport;

impl Exporter for NoExport {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.test.noexport", "No export")
    }
    fn file_types(&self) -> Vec<FileType> {
        vec![FileType::new("Nothing", &["nothing"])]
    }
    fn export(
        &mut self,
        _r: &fasttiff_plugin_api::ExportRequest,
        _h: &mut dyn HostContext,
    ) -> Result<(), PluginError> {
        Err(PluginError::unsupported("nothing to export"))
    }
}

// --- structs from a version this host has never heard of --------------------

/// The other half of the versioning scheme: a plugin whose out-parameter is
/// *smaller* than this host's must be filled only as far as it goes.
#[test]
fn the_host_fills_only_as_much_of_an_out_param_as_the_plugin_allocated() {
    // A plugin from an older minor: it allocated room for the first three
    // fields of `FtImageInfo` and said so.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct OldImageInfo {
        struct_size: u32,
        width: u32,
        height: u32,
        /// A canary the host must not touch.
        guard: u32,
    }

    unsafe extern "C" fn run(
        host: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let h = &*host;
        let mut old = OldImageInfo {
            // Only the first twelve bytes are ours.
            struct_size: 12,
            width: 0,
            height: 0,
            guard: 0xDEAD_BEEF,
        };
        let st = (h.image_info)(h.ctx, (&mut old as *mut OldImageInfo).cast());
        let s = &*sink;
        let ok = st == abi::FtStatus::Ok
            && old.width == 2
            && old.height == 2
            && old.guard == 0xDEAD_BEEF;
        (s.set_outcome)(
            s.ctx,
            abi::FtOutcomeKind::Message,
            abi::FtStr::from_str(if ok { "intact" } else { "clobbered" }),
        );
        abi::FtStatus::Ok
    }

    let mut p = plugin_with_run!(run);
    let out = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect("run");
    assert_eq!(
        out,
        Outcome::Message("intact".into()),
        "the host wrote past the end of the plugin's struct"
    );
}

/// An importer that claims a preposterous number of file types is a corrupt
/// descriptor, and reading them would walk off the end of its array.
#[test]
fn an_importer_with_an_absurd_file_type_count_is_refused() {
    unsafe extern "C" fn probe(_p: abi::FtStr, _h: *const u8, _n: u64) -> u32 {
        abi::FtConfidence::No.0
    }
    unsafe extern "C" fn params(_p: abi::FtStr, _s: *const abi::FtParamSink) -> abi::FtStatus {
        abi::FtStatus::Ok
    }
    unsafe extern "C" fn import(
        _p: abi::FtStr,
        _v: *const abi::FtValue,
        _n: u64,
        _h: *const abi::FtHost,
        _s: *const abi::FtSink,
    ) -> abi::FtStatus {
        abi::FtStatus::Ok
    }
    unsafe extern "C" fn query(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        let vt = abi::FtImporterVtable {
            struct_size: std::mem::size_of::<abi::FtImporterVtable>() as u32,
            _pad: 0,
            probe,
            params,
            import,
            last_error: no_error,
        };
        let ext = abi::FtStr::from_str("zzz");
        let ft = abi::FtFileType {
            struct_size: std::mem::size_of::<abi::FtFileType>() as u32,
            _pad: 0,
            description: abi::FtStr::from_str("Nonsense"),
            extensions: &ext,
            extension_count: 1,
        };
        let desc = abi::FtImporterDesc {
            struct_size: std::mem::size_of::<abi::FtImporterDesc>() as u32,
            _pad: 0,
            id: abi::FtStr::from_str("dev.test.manytypes"),
            name: abi::FtStr::EMPTY,
            version: abi::FtStr::EMPTY,
            author: abi::FtStr::EMPTY,
            description: abi::FtStr::EMPTY,
            file_types: &ft,
            // One exists; four billion are claimed.
            file_type_count: u64::MAX,
            vtable: &vt,
        };
        let r = &mut *reg;
        (r.add_importer)(r.ctx, &desc);
        abi::FtStatus::Ok
    }
    let err = load(query).expect_err("an absurd count must be refused");
    assert!(err.contains("absurd number of file types"), "{err}");
}

/// The same, one level down: a file type whose extension array is a lie.
#[test]
fn an_importer_with_a_malformed_file_type_is_refused() {
    unsafe extern "C" fn probe(_p: abi::FtStr, _h: *const u8, _n: u64) -> u32 {
        0
    }
    unsafe extern "C" fn params(_p: abi::FtStr, _s: *const abi::FtParamSink) -> abi::FtStatus {
        abi::FtStatus::Ok
    }
    unsafe extern "C" fn import(
        _p: abi::FtStr,
        _v: *const abi::FtValue,
        _n: u64,
        _h: *const abi::FtHost,
        _s: *const abi::FtSink,
    ) -> abi::FtStatus {
        abi::FtStatus::Ok
    }
    unsafe extern "C" fn query(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        let vt = abi::FtImporterVtable {
            struct_size: std::mem::size_of::<abi::FtImporterVtable>() as u32,
            _pad: 0,
            probe,
            params,
            import,
            last_error: no_error,
        };
        let ext = abi::FtStr::from_str("zzz");
        let ft = abi::FtFileType {
            struct_size: std::mem::size_of::<abi::FtFileType>() as u32,
            _pad: 0,
            description: abi::FtStr::from_str("Nonsense"),
            extensions: &ext,
            extension_count: 10_000,
        };
        let desc = abi::FtImporterDesc {
            struct_size: std::mem::size_of::<abi::FtImporterDesc>() as u32,
            _pad: 0,
            id: abi::FtStr::from_str("dev.test.manyexts"),
            name: abi::FtStr::EMPTY,
            version: abi::FtStr::EMPTY,
            author: abi::FtStr::EMPTY,
            description: abi::FtStr::EMPTY,
            file_types: &ft,
            file_type_count: 1,
            vtable: &vt,
        };
        let r = &mut *reg;
        (r.add_importer)(r.ctx, &desc);
        abi::FtStatus::Ok
    }
    let err = load(query).expect_err("a malformed file type must be refused");
    assert!(err.contains("malformed file type"), "{err}");
}

// ------------------------------------------------------ the exporter callback

unsafe extern "C" fn ok_export(
    _p: abi::FtStr,
    _v: *const abi::FtValue,
    _n: u64,
    _h: *const abi::FtHost,
) -> abi::FtStatus {
    abi::FtStatus::Ok
}

fn exporter_vtable() -> abi::FtExporterVtable {
    abi::FtExporterVtable {
        struct_size: std::mem::size_of::<abi::FtExporterVtable>() as u32,
        _pad: 0,
        params: NO_DECLS,
        export: ok_export,
        last_error: no_error,
    }
}

/// A valid exporter descriptor around `vt` and one file type.
///
/// Both are borrowed rather than owned, because every hostile fixture below
/// wants to corrupt exactly one field and leave the rest true.
fn exporter_desc(
    vt: &abi::FtExporterVtable,
    ft: &abi::FtFileType,
    id: &'static str,
) -> abi::FtExporterDesc {
    abi::FtExporterDesc {
        struct_size: std::mem::size_of::<abi::FtExporterDesc>() as u32,
        _pad: 0,
        id: abi::FtStr::from_str(id),
        name: abi::FtStr::EMPTY,
        version: abi::FtStr::EMPTY,
        author: abi::FtStr::EMPTY,
        description: abi::FtStr::EMPTY,
        file_types: ft,
        file_type_count: 1,
        vtable: vt,
    }
}

fn one_file_type(ext: &abi::FtStr) -> abi::FtFileType {
    abi::FtFileType {
        struct_size: std::mem::size_of::<abi::FtFileType>() as u32,
        _pad: 0,
        description: abi::FtStr::from_str("Nonsense"),
        extensions: ext,
        extension_count: 1,
    }
}

/// A library with nothing but an exporter is a library, not an empty one — the
/// "registered nothing" check has to count all three kinds.
#[test]
fn a_library_with_only_an_exporter_loads() {
    unsafe extern "C" fn query(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        let vt = exporter_vtable();
        let ext = abi::FtStr::from_str("zzz");
        let ft = one_file_type(&ext);
        let desc = exporter_desc(&vt, &ft, "dev.test.exportonly");
        let r = &mut *reg;
        (r.add_exporter)(r.ctx, &desc);
        abi::FtStatus::Ok
    }
    let loaded = load(query).expect("an exporter-only library should load");
    assert!(loaded.plugins.is_empty());
    assert!(loaded.importers.is_empty());
    assert_eq!(loaded.exporters.len(), 1);
    assert_eq!(loaded.exporters[0].info().id, "dev.test.exportonly");
    assert_eq!(loaded.exporters[0].file_types()[0].extensions, vec!["zzz"]);
}

/// The same lie `add_plugin_cb` refuses, told to the exporter callback: reading
/// the fields past the end of a shorter struct is reading whatever followed it.
#[test]
fn an_exporter_descriptor_shorter_than_this_abi_is_refused() {
    unsafe extern "C" fn query(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        let vt = exporter_vtable();
        let ext = abi::FtStr::from_str("zzz");
        let ft = one_file_type(&ext);
        let mut desc = exporter_desc(&vt, &ft, "dev.test.shortexport");
        desc.struct_size -= 1;
        let r = &mut *reg;
        (r.add_exporter)(r.ctx, &desc);
        abi::FtStatus::Ok
    }
    let err = load(query).expect_err("a short descriptor must be refused");
    assert!(err.contains("exporter descriptor is older"), "{err}");
}

#[test]
fn an_exporter_with_a_short_or_null_vtable_is_refused() {
    unsafe extern "C" fn short_vt(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        let mut vt = exporter_vtable();
        vt.struct_size = 8; // just the header
        let ext = abi::FtStr::from_str("zzz");
        let ft = one_file_type(&ext);
        let desc = exporter_desc(&vt, &ft, "dev.test.shortexportvt");
        let r = &mut *reg;
        (r.add_exporter)(r.ctx, &desc);
        abi::FtStatus::Ok
    }
    let err = load(short_vt).expect_err("a short vtable must be refused");
    assert!(err.contains("exporter's vtable is older"), "{err}");

    unsafe extern "C" fn null_vt(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        let vt = exporter_vtable();
        let ext = abi::FtStr::from_str("zzz");
        let ft = one_file_type(&ext);
        let mut desc = exporter_desc(&vt, &ft, "dev.test.nullexportvt");
        desc.vtable = std::ptr::null();
        let r = &mut *reg;
        (r.add_exporter)(r.ctx, &desc);
        abi::FtStatus::Ok
    }
    let err = load(null_vt).expect_err("a null vtable must be refused");
    assert!(err.contains("exporter registered a null vtable"), "{err}");
}

/// The file-type checks are shared with the importer path, so what this pins is
/// that the exporter's call reaches them *and* names itself when it complains —
/// a message blaming an importer for an exporter's descriptor sends whoever
/// reads it looking in the wrong place.
#[test]
fn an_exporter_with_an_absurd_file_type_count_is_refused() {
    unsafe extern "C" fn query(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        let vt = exporter_vtable();
        let ext = abi::FtStr::from_str("zzz");
        let ft = one_file_type(&ext);
        let mut desc = exporter_desc(&vt, &ft, "dev.test.manyexporttypes");
        // One exists; four billion are claimed.
        desc.file_type_count = u64::MAX;
        let r = &mut *reg;
        (r.add_exporter)(r.ctx, &desc);
        abi::FtStatus::Ok
    }
    let err = load(query).expect_err("an absurd count must be refused");
    assert_eq!(err, "an exporter declares an absurd number of file types");
}

#[test]
fn an_exporter_with_a_malformed_file_type_is_refused() {
    unsafe extern "C" fn query(reg: *mut abi::FtRegistrar) -> abi::FtStatus {
        let vt = exporter_vtable();
        let ext = abi::FtStr::from_str("zzz");
        let mut ft = one_file_type(&ext);
        ft.extension_count = 10_000;
        let desc = exporter_desc(&vt, &ft, "dev.test.manyexportexts");
        let r = &mut *reg;
        (r.add_exporter)(r.ctx, &desc);
        abi::FtStatus::Ok
    }
    let err = load(query).expect_err("a malformed file type must be refused");
    assert_eq!(err, "an exporter declares a malformed file type");
}

// ------------------------------------------------------- what a plot may say
//
// A plugin that behaves cannot reach any of these: `write_outcome` only ever
// pushes a well-formed chart. They are driven straight at the sink because
// that is the only way to be a plugin that does not behave — and a guard
// nobody has fired is a guard nobody knows works.

/// Run `f` against a real result sink and hand back what it collected.
fn against_the_sink(f: impl FnOnce(&abi::FtSink)) -> ResultSink {
    let sink = Gated::new(ResultSink::default());
    let table = sink_table(&sink);
    f(&table);
    sink.into_inner()
}

/// Declare a chart with the axis and tool given, and nothing else.
unsafe fn begin(t: &abi::FtSink, x_start: f64, x_step: f64) -> abi::FtStatus {
    (t.begin_plot)(
        t.ctx,
        abi::FtStr::from_str("T"),
        abi::FtStr::from_str("x"),
        abi::FtStr::from_str("y"),
        x_start,
        x_step,
        abi::FtSelectionKind::Regions,
    )
}

/// The happy path, so the refusals below are not just "everything is refused".
#[test]
fn a_well_formed_plot_arrives_as_one() {
    let sink = against_the_sink(|t| unsafe {
        assert_eq!(begin(t, 2.5, 0.25), abi::FtStatus::Ok);
        let v = [1.0f32, 2.0, 3.0];
        assert_eq!(
            (t.push_series)(
                t.ctx,
                abi::FtStr::from_str("Region 1"),
                v.as_ptr(),
                3,
                0x000A_141E,
            ),
            abi::FtStatus::Ok
        );
        assert_eq!(
            (t.push_series)(
                t.ctx,
                abi::FtStr::from_str("Region 2"),
                core::ptr::null(),
                0,
                abi::FT_COLOR_NONE,
            ),
            abi::FtStatus::Ok
        );
        (t.set_outcome)(t.ctx, abi::FtOutcomeKind::Plot, abi::FtStr::EMPTY);
    });

    let Ok(Outcome::Plot(p)) = sink.finish("test") else {
        panic!("a well-formed chart should arrive");
    };
    assert_eq!(p.title, "T");
    assert_eq!((p.x_start, p.x_step), (2.5, 0.25));
    assert_eq!(p.wants, SelectionKind::Regions);
    assert_eq!(p.series.len(), 2);
    assert_eq!(p.series[0].values, vec![1.0, 2.0, 3.0]);
    assert_eq!(p.series[0].color, Some([10, 20, 30]));
    // An empty series is a region nothing was measured in, which is a fact
    // about the data rather than an error.
    assert!(p.series[1].values.is_empty());
    // The sentinel is not a colour, and must not arrive as one.
    assert_eq!(p.series[1].color, None);
}

/// A tool this host has never heard of arms nothing, and the chart still draws.
///
/// The forward-compatibility path: a plugin built against a later minor may ask
/// for a gesture this host cannot offer. Refusing the whole chart over it would
/// throw away a measurement that is perfectly good.
#[test]
fn a_tool_this_host_does_not_know_arms_nothing() {
    let sink = against_the_sink(|t| unsafe {
        (t.begin_plot)(
            t.ctx,
            abi::FtStr::from_str("T"),
            abi::FtStr::EMPTY,
            abi::FtStr::EMPTY,
            0.0,
            1.0,
            abi::FtSelectionKind(999),
        );
        (t.set_outcome)(t.ctx, abi::FtOutcomeKind::Plot, abi::FtStr::EMPTY);
    });
    let Ok(Outcome::Plot(p)) = sink.finish("test") else {
        panic!("the chart should still arrive");
    };
    assert_eq!(p.wants, SelectionKind::None);
}

/// An axis that is not a number is refused while it can still be explained.
#[test]
fn an_axis_that_is_not_a_number_is_refused() {
    for (start, step) in [
        (f64::NAN, 1.0),
        (0.0, f64::NAN),
        (f64::INFINITY, 1.0),
        (0.0, f64::NEG_INFINITY),
    ] {
        let sink = against_the_sink(|t| unsafe {
            assert_eq!(begin(t, start, step), abi::FtStatus::BadArgument);
            (t.set_outcome)(t.ctx, abi::FtOutcomeKind::Plot, abi::FtStr::EMPTY);
        });
        let err = sink.finish("test").expect_err("must be refused");
        assert!(
            err.to_string().contains("not a number"),
            "unhelpful for ({start}, {step}): {err}"
        );
    }
}

#[test]
fn a_series_pushed_before_the_plot_is_refused() {
    let sink = against_the_sink(|t| unsafe {
        let v = [1.0f32];
        assert_eq!(
            (t.push_series)(t.ctx, abi::FtStr::EMPTY, v.as_ptr(), 1, abi::FT_COLOR_NONE),
            abi::FtStatus::BadArgument
        );
        (t.set_outcome)(t.ctx, abi::FtOutcomeKind::Plot, abi::FtStr::EMPTY);
    });
    let err = sink.finish("test").expect_err("must be refused");
    assert!(
        err.to_string().contains("before declaring the plot"),
        "{err}"
    );
}

/// A length with no memory behind it, which is the null-pointer case that
/// would otherwise be a read from address zero.
#[test]
fn a_series_with_no_values_behind_it_is_refused() {
    let sink = against_the_sink(|t| unsafe {
        begin(t, 0.0, 1.0);
        assert_eq!(
            (t.push_series)(t.ctx, abi::FtStr::EMPTY, core::ptr::null(), 4, 0),
            abi::FtStatus::BadArgument
        );
        (t.set_outcome)(t.ctx, abi::FtOutcomeKind::Plot, abi::FtStr::EMPTY);
    });
    let err = sink.finish("test").expect_err("must be refused");
    assert!(err.to_string().contains("no values behind it"), "{err}");
}

/// A declared length that cannot be real is refused before a slice that size
/// is ever constructed from it.
#[test]
fn a_plot_too_large_to_be_real_is_refused() {
    let sink = against_the_sink(|t| unsafe {
        begin(t, 0.0, 1.0);
        let v = [1.0f32];
        assert_eq!(
            (t.push_series)(t.ctx, abi::FtStr::EMPTY, v.as_ptr(), u64::MAX, 0),
            abi::FtStatus::BadArgument
        );
        (t.set_outcome)(t.ctx, abi::FtOutcomeKind::Plot, abi::FtStr::EMPTY);
    });
    let err = sink.finish("test").expect_err("must be refused");
    assert!(err.to_string().contains("too large to be real"), "{err}");
}

/// And a runaway loop pushing one empty series at a time, which no single
/// length check would catch.
#[test]
fn a_plugin_pushing_series_without_end_is_stopped() {
    let sink = against_the_sink(|t| unsafe {
        begin(t, 0.0, 1.0);
        let mut refused = None;
        for i in 0..MAX_SERIES + 10 {
            let st = (t.push_series)(t.ctx, abi::FtStr::EMPTY, core::ptr::null(), 0, 0);
            if st != abi::FtStatus::Ok {
                refused = Some(i);
                break;
            }
        }
        assert_eq!(refused, Some(MAX_SERIES), "it should stop at the cap");
        (t.set_outcome)(t.ctx, abi::FtOutcomeKind::Plot, abi::FtStr::EMPTY);
    });
    let err = sink.finish("test").expect_err("must be refused");
    assert!(err.to_string().contains("more than"), "{err}");
}

/// Asking for a chart nobody declared is refused rather than drawn empty.
#[test]
fn a_plot_finished_without_being_declared_is_refused() {
    let sink = against_the_sink(|t| unsafe {
        (t.set_outcome)(t.ctx, abi::FtOutcomeKind::Plot, abi::FtStr::EMPTY);
    });
    let err = sink.finish("test").expect_err("must be refused");
    assert!(err.to_string().contains("without declaring one"), "{err}");
}

/// The host answers honestly about a region index nobody drew.
#[test]
fn a_region_that_was_never_drawn_is_out_of_range() {
    let mut inner = FakeHost::default();
    let cell = Gated::new(HostCell::new(
        &mut inner,
        "n".into(),
        String::new(),
        abi::ABI_MINOR,
    ));
    let table = host_table(&cell);
    unsafe {
        assert_eq!((table.selection_count)(table.ctx), 0);
        let mut roi = abi::FtRoi {
            struct_size: std::mem::size_of::<abi::FtRoi>() as u32,
            shape: 0,
            x: 0,
            y: 0,
            w: 0,
            h: 0,
            line_width: 0,
            vertex_count: 0,
        };
        assert_eq!(
            (table.selection_roi)(table.ctx, 0, &mut roi),
            abi::FtStatus::OutOfRange
        );
        // And an out-parameter that cannot carry its own prologue.
        assert_eq!(
            (table.selection_roi)(table.ctx, 0, std::ptr::null_mut()),
            abi::FtStatus::BadArgument
        );
    }
}

// --------------------------------------------- one lane: what a built-in gets

/// A channel colour table: `color` scaled from black.
fn ramp(color: [u8; 3]) -> fasttiff_plugin_api::Lut {
    let mut lut = [[0u8; 3]; 256];
    for (i, e) in lut.iter_mut().enumerate() {
        for (out, c) in e.iter_mut().zip(color) {
            *out = (c as usize * i / 255) as u8;
        }
    }
    lut
}

/// Says how many colour tables it was shown, and the middle of the first.
#[derive(Default)]
struct LutEcho;

impl Plugin for LutEcho {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.test.lut-echo", "Lut echo")
    }
    fn run(&mut self, host: &mut dyn HostContext, _p: &Params) -> Result<Outcome, PluginError> {
        let luts = &host.view().luts;
        Ok(Outcome::Message(format!(
            "{}:{:?}",
            luts.len(),
            luts.first().map(|l| l[128])
        )))
    }
}

/// The colour tables the channels are drawn with reach a plugin registered
/// through the boundary. Before minor 4 they did not cross at all, so an
/// exporter that drew the displayed frame came out grey from a library and in
/// colour as a built-in.
#[test]
fn a_plugin_sees_the_tables_its_channels_are_drawn_with() {
    let mut host = FakeHost::default();
    host.view.luts = vec![ramp([255, 0, 255]), ramp([0, 255, 0])];
    let mut p = plugin_of::<LutEcho>().expect("registers");
    let out = p.run(&mut host, &Params::new()).expect("runs");
    assert_eq!(out, Outcome::Message("2:Some([128, 0, 128])".into()));
}

/// A colour table into a buffer too small for one is refused, not written in
/// part — and past the last channel there is no table.
#[test]
fn a_colour_table_needs_room_for_a_whole_one() {
    let mut inner = FakeHost::default();
    inner.view.luts = vec![ramp([255, 255, 255])];
    let cell = Gated::new(HostCell::new(
        &mut inner,
        "n".into(),
        String::new(),
        abi::ABI_MINOR,
    ));
    let table = host_table(&cell);
    let mut buf = [0u8; 768];
    unsafe {
        assert_eq!(
            (table.channel_lut)(table.ctx, 0, buf.as_mut_ptr(), 767),
            abi::FtStatus::BadArgument
        );
        assert_eq!(buf, [0u8; 768], "a refused table must not be half-written");
        assert_eq!(
            (table.channel_lut)(table.ctx, 0, buf.as_mut_ptr(), 768),
            abi::FtStatus::Ok
        );
        assert_eq!(&buf[255 * 3..], &[255, 255, 255]);
        assert_eq!(
            (table.channel_lut)(table.ctx, 1, buf.as_mut_ptr(), 768),
            abi::FtStatus::OutOfRange
        );
    }
}

/// Returns three channels named with a gap in the middle, under metadata
/// carrying a calibration too.
#[derive(Default)]
struct Named;

impl Plugin for Named {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.test.named", "Named")
    }
    fn run(&mut self, _h: &mut dyn HostContext, _p: &Params) -> Result<Outcome, PluginError> {
        Ok(Outcome::NewDocument(Box::new(ImageResult {
            width: 1,
            height: 1,
            channels: 3,
            slices: 1,
            frames: 1,
            pixel_type: PixelType::U8,
            planes: vec![
                PlaneData::U8(vec![1]),
                PlaneData::U8(vec![2]),
                PlaneData::U8(vec![3]),
            ],
            channel_colors: Vec::new(),
            metadata: Some(StackInfo {
                channel_names: vec!["DAPI".into(), String::new(), "GFP".into()],
                unit: Some("µm".into()),
                ..Default::default()
            }),
            name: "named".into(),
        })))
    }
}

/// A result's channel names come back as the plugin had them. They were
/// dropped on the way across before minor 4, so a filter that kept its
/// source's channels kept their names only when it was compiled in.
#[test]
fn a_results_channel_names_survive_the_boundary() {
    let mut p = plugin_of::<Named>().expect("registers");
    let out = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect("runs");
    let Outcome::NewDocument(img) = out else {
        panic!("expected an image, got {out:?}");
    };
    let meta = img.metadata.expect("the metadata crossed");
    assert_eq!(meta.channel_names, vec!["DAPI", "", "GFP"]);
    assert_eq!(meta.unit.as_deref(), Some("µm"));
}

/// Panics while it is being asked for its dialog.
#[derive(Default)]
struct BrokenDialog;

impl Plugin for BrokenDialog {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.test.broken-dialog", "Broken dialog")
    }
    fn params(&self, _h: &dyn HostContext) -> Vec<ParamDecl> {
        panic!("the dialog fell over")
    }
    fn run(&mut self, _h: &mut dyn HostContext, _p: &Params) -> Result<Outcome, PluginError> {
        Ok(Outcome::Nothing)
    }
}

/// A dialog that fails says why, rather than being read as a dialog with no
/// controls — which the app would take as "run it now". A built-in that did
/// this used to take the whole application down instead, the call being made
/// on the interface thread with nothing to catch it.
#[test]
fn a_dialog_that_fails_says_why_instead_of_running_with_nothing() {
    let p = plugin_of::<BrokenDialog>().expect("registers");
    let err = p
        .dialog(&FakeHost::default())
        .expect_err("a failed dialog is an error");
    let text = err.to_string();
    assert!(text.contains("Broken dialog panicked"), "{text}");
    assert!(text.contains("the dialog fell over"), "{text}");
    // A built-in has no file to name.
    assert!(!text.contains("(from"), "{text}");
    // `Plugin::params` has nowhere to put the error, and answers with none.
    assert!(p.params(&FakeHost::default()).is_empty());
}

/// Declares more controls than the host takes.
#[derive(Default)]
struct HugeDialog;

impl Plugin for HugeDialog {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.test.huge-dialog", "Huge dialog")
    }
    fn params(&self, _h: &dyn HostContext) -> Vec<ParamDecl> {
        (0..300)
            .map(|i| ParamDecl::new(format!("k{i}"), "x", ParamKind::Label))
            .collect()
    }
    fn run(&mut self, _h: &mut dyn HostContext, _p: &Params) -> Result<Outcome, PluginError> {
        Ok(Outcome::Nothing)
    }
}

/// When it is the host that refused a control, the host's reason is the one
/// given: the plugin was only told `BadArgument`.
#[test]
fn a_dialog_the_host_refuses_says_what_was_refused() {
    let p = plugin_of::<HugeDialog>().expect("registers");
    let err = p
        .dialog(&FakeHost::default())
        .expect_err("300 controls is refused");
    assert!(err.to_string().contains("more than 256 controls"), "{err}");
}

/// Panics when run.
#[derive(Default)]
struct Panicker;

impl Plugin for Panicker {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.test.panicker", "Panicker")
    }
    fn run(&mut self, _h: &mut dyn HostContext, _p: &Params) -> Result<Outcome, PluginError> {
        panic!("boom")
    }
}

/// A panic in a run is caught at the boundary and named after the plugin —
/// for a built-in exactly as for a library, minus the file it came from.
#[test]
fn a_panicking_built_in_is_named_and_contained() {
    let mut p = plugin_of::<Panicker>().expect("registers");
    let err = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect_err("a panic is an error");
    assert_eq!(err, PluginError::failed("Panicker panicked: boom"));
}

/// Every entry point reads a status the same way. They each had a `match` of
/// their own, and an importer's had drifted: a missing plane was "failed
/// (OutOfRange)", a cancellation "failed (Cancelled)".
#[test]
fn every_entry_point_reads_a_status_the_same_way() {
    let f = |st| unsafe { failure(st, no_error, "P", None, "cannot here") };
    assert_eq!(
        f(abi::FtStatus::OutOfRange),
        PluginError::OutOfRange("asked for a plane that does not exist".into())
    );
    assert_eq!(
        f(abi::FtStatus::Cancelled),
        PluginError::unsupported("cancelled")
    );
    assert_eq!(
        f(abi::FtStatus::Unsupported),
        PluginError::unsupported("cannot here")
    );
    assert_eq!(f(abi::FtStatus::Panic), PluginError::failed("P panicked"));
    assert_eq!(
        f(abi::FtStatus::BadArgument),
        PluginError::failed("failed (BadArgument)")
    );
    // A library's panic names the file.
    let from_file = unsafe {
        failure(
            abi::FtStatus::Panic,
            no_error,
            "P",
            Some(Path::new("p.dll")),
            "",
        )
    };
    assert_eq!(from_file, PluginError::failed("P panicked (from p.dll)"));
}

/// Counts its own runs, in a field.
#[derive(Default)]
struct Counter {
    runs: usize,
}

impl Plugin for Counter {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.test.counter", "Counter")
    }
    fn run(&mut self, _h: &mut dyn HostContext, _p: &Params) -> Result<Outcome, PluginError> {
        self.runs += 1;
        Ok(Outcome::Message(self.runs.to_string()))
    }
}

/// A plugin is built afresh for every call, compiled in or not. A built-in
/// used to be one value kept in the registry for the whole session, so state
/// in its fields carried from one run to the next — which a library's could
/// not, its vtable being stateless. Now neither can, and a plugin that wants
/// to remember something keeps it where a library would: in a static.
#[test]
fn a_plugin_is_built_fresh_for_every_call() {
    let mut p = plugin_of::<Counter>().expect("registers");
    let mut host = FakeHost::default();
    for _ in 0..3 {
        assert_eq!(
            p.run(&mut host, &Params::new()).expect("runs"),
            Outcome::Message("1".into())
        );
    }
}

/// A plugin handed in as a built-in is in the registry through the same
/// boundary as a library's — it simply has no file behind it. (That the
/// application's own set arrives this way is tested where that set is, in
/// `fasttiff-builtin-plugins`.)
#[test]
fn the_built_ins_come_through_the_boundary_with_no_file_behind_them() {
    use fasttiff_plugin::Registrar;
    let reg = super::super::Registry::new(|r| {
        r.plugin::<Counter>();
        r.plugin::<Follows>();
    });
    assert!(reg.problems.is_empty(), "{:?}", reg.problems);
    assert_eq!(reg.len(), 2);
    for e in reg.entries() {
        assert_eq!(e.origin, super::super::Origin::BuiltIn);
        assert!(e.plugin.source().is_none(), "{} has a source", e.info.id);
        assert_eq!(e.plugin.info(), e.info);
    }
}

/// Declares a second control only once the first is switched on.
#[derive(Default)]
struct Follows;

impl Plugin for Follows {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.test.follows", "Follows")
    }
    fn params(&self, host: &dyn HostContext) -> Vec<ParamDecl> {
        let mut d = vec![ParamDecl::new(
            "more",
            "More",
            ParamKind::Bool { default: false },
        )];
        if host.pending_params().bool("more", false) {
            d.push(ParamDecl::new("extra", "Extra", ParamKind::Label));
        }
        d
    }
    fn run(&mut self, _h: &mut dyn HostContext, _p: &Params) -> Result<Outcome, PluginError> {
        Ok(Outcome::Nothing)
    }
}

/// A dialog behind the boundary is shown what it holds, so it can follow its
/// own choices. The shim the host declares a dialog through answered "nothing
/// pending" whatever the host held, so from ABI 1.3, which was added for
/// exactly this, until now no plugin behind the boundary ever saw a value.
#[test]
fn a_dialog_behind_the_boundary_follows_its_own_choices() {
    let p = plugin_of::<Follows>().expect("registers");
    let mut host = FakeHost::default();
    assert_eq!(p.dialog(&host).unwrap().len(), 1);
    host.pending.set("more", ParamValue::Bool(true));
    let decls = p.dialog(&host).unwrap();
    assert_eq!(
        decls.iter().map(|d| d.key.as_str()).collect::<Vec<_>>(),
        vec!["more", "extra"],
        "the switch was on, and the dialog never heard"
    );
}

// ------------------------------------------------- a host that streams results
//
// `FakeHost` takes results only whole, so none of the above reaches the branch
// of `sink_push_plane` that hands a plane straight on to the run's host — the
// one that reaches the host cell from the sink. These do, and with no file
// behind the host, so they run under Miri too.

/// A host that takes results plane by plane and keeps what it was told: the
/// declarations, a copy of every plane, every restated description.
#[derive(Default)]
struct StreamingHost {
    base: FakeHost,
    begun: Vec<fasttiff_plugin_api::ImageSpec>,
    planes: Vec<PlaneData>,
    described: Vec<fasttiff_plugin_api::ImageSpec>,
    /// Refuse the plane of this index, as a host whose disk filled would.
    fail_at: Option<usize>,
    /// Hold every plane read until [`RELEASE`] — what lets a test have a
    /// second thread call in while the first is inside the host.
    hold_reads: bool,
}

/// Set by a held read once it is inside the host.
static HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Lets a held read go on.
static RELEASE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Wait for `flag`, without hanging a test whose logic is wrong.
fn wait_for(flag: &std::sync::atomic::AtomicBool) -> bool {
    for _ in 0..1_000_000 {
        if flag.load(std::sync::atomic::Ordering::Acquire) {
            return true;
        }
        std::thread::yield_now();
    }
    false
}

impl HostContext for StreamingHost {
    fn image(&self) -> ImageInfo {
        self.base.image()
    }
    fn view(&self) -> &ViewParams {
        self.base.view()
    }
    fn stack_info(&self) -> &StackInfo {
        self.base.stack_info()
    }
    fn read_plane_u16_into(&mut self, p: Plane, out: &mut [u16]) -> Result<(), PluginError> {
        self.base.read_plane_u16_into(p, out)
    }
    fn read_plane_f32_into(&mut self, p: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        if self.hold_reads {
            HELD.store(true, std::sync::atomic::Ordering::Release);
            wait_for(&RELEASE);
        }
        self.base.read_plane_f32_into(p, out)
    }
    fn progress(&mut self, f: f32) -> bool {
        self.base.progress(f)
    }
    fn log(&mut self, m: &str) {
        self.base.log(m)
    }
    fn streams_results(&self) -> bool {
        true
    }
    fn begin_image(&mut self, spec: &fasttiff_plugin_api::ImageSpec) -> Result<(), PluginError> {
        self.begun.push(spec.clone());
        Ok(())
    }
    fn push_plane(&mut self, plane: PlaneRef<'_>) -> Result<(), PluginError> {
        if self.fail_at == Some(self.planes.len()) {
            return Err(PluginError::failed("the disk is full"));
        }
        self.planes.push(plane.to_plane_data());
        Ok(())
    }
    fn describe_image(&mut self, spec: &fasttiff_plugin_api::ImageSpec) -> Result<(), PluginError> {
        self.described.push(spec.clone());
        Ok(())
    }
}

/// Declare a 2x2 float result of `frames` planes called `name`.
unsafe fn declare(s: &abi::FtSink, frames: u64, name: &'static str) -> abi::FtStatus {
    (s.begin_image)(
        s.ctx,
        2,
        2,
        1,
        1,
        frames,
        abi::FtPixelType::F32,
        abi::FtStr::from_str(name),
    )
}

/// Push a 2x2 float plane of `v`.
unsafe fn push(s: &abi::FtSink, v: f32) -> abi::FtStatus {
    let plane = [v; 4];
    (s.push_plane)(s.ctx, plane.as_ptr() as *const std::ffi::c_void, 4)
}

/// The whole of a streamed result reaches the host as it is pushed, declared
/// once — with the colour that came after `begin_image` but before the first
/// plane — and the run ends saying it streamed.
#[test]
fn a_streamed_result_goes_straight_to_the_host() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        declare(s, 3, "streamed");
        (s.set_channel)(s.ctx, 0, abi::FtStr::EMPTY, 0x00FF00FF);
        for v in [1.0, 2.0, 3.0] {
            if push(s, v) != abi::FtStatus::Ok {
                return abi::FtStatus::Error;
            }
        }
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY)
    }
    let mut p = plugin_with_run!(run);
    let mut host = StreamingHost::default();
    let out = p.run(&mut host, &Params::new()).expect("runs");
    assert_eq!(
        out,
        Outcome::Streamed {
            target: StreamTarget::NewDocument
        }
    );
    assert_eq!(host.begun.len(), 1, "declared once");
    let spec = &host.begun[0];
    assert_eq!((spec.frames, spec.name.as_str()), (3, "streamed"));
    assert_eq!(spec.channel_colors, vec![[255, 0, 255]]);
    assert_eq!(
        host.planes,
        vec![
            PlaneData::F32(vec![1.0; 4]),
            PlaneData::F32(vec![2.0; 4]),
            PlaneData::F32(vec![3.0; 4])
        ]
    );
    assert!(
        host.described.is_empty(),
        "nothing changed after the first plane"
    );
}

/// Too few planes is the error a returned image that miscounted gets.
#[test]
fn a_short_stream_is_refused_in_the_words_a_short_image_gets() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        declare(s, 3, "short");
        push(s, 1.0);
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY)
    }
    let mut p = plugin_with_run!(run);
    let mut host = StreamingHost::default();
    let err = p
        .run(&mut host, &Params::new())
        .expect_err("a short stream is refused");
    assert!(err.to_string().contains("3 planes but carries 1"), "{err}");
    assert_eq!(host.planes.len(), 1);
}

/// One plane too many is stopped at the push, before the host sees it.
#[test]
fn a_stream_with_too_many_planes_is_stopped_at_the_push() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        declare(s, 1, "long");
        push(s, 1.0);
        if push(s, 2.0) == abi::FtStatus::Ok {
            return abi::FtStatus::Panic;
        }
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY)
    }
    let mut p = plugin_with_run!(run);
    let mut host = StreamingHost::default();
    let err = p
        .run(&mut host, &Params::new())
        .expect_err("an over-long stream is refused");
    assert!(err.to_string().contains("more than the 1 planes"), "{err}");
    assert_eq!(host.planes.len(), 1, "the extra plane reached the host");
}

/// Declaring again before the first plane restates the result — the host is
/// told only the last — and declaring again after one is a second result,
/// refused in the words the in-process host uses.
#[test]
fn a_result_can_be_restated_until_its_first_plane() {
    unsafe extern "C" fn restated(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        declare(s, 1, "first");
        declare(s, 2, "second");
        push(s, 1.0);
        push(s, 2.0);
        (s.set_outcome)(
            s.ctx,
            abi::FtOutcomeKind::ReplaceDocument,
            abi::FtStr::EMPTY,
        )
    }
    let mut p = plugin_with_run!(restated);
    let mut host = StreamingHost::default();
    let out = p.run(&mut host, &Params::new()).expect("runs");
    assert_eq!(
        out,
        Outcome::Streamed {
            target: StreamTarget::ReplaceDocument
        }
    );
    assert_eq!(host.begun.len(), 1);
    assert_eq!(
        (host.begun[0].frames, host.begun[0].name.as_str()),
        (2, "second")
    );
}

/// The second half: once a plane is out, declaring again is a second result.
#[test]
fn a_second_result_after_a_plane_is_refused_as_in_process() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        declare(s, 2, "first");
        push(s, 1.0);
        if declare(s, 2, "second") == abi::FtStatus::Ok {
            return abi::FtStatus::Panic;
        }
        abi::FtStatus::BadArgument
    }
    let mut p = plugin_with_run!(run);
    let err = p
        .run(&mut StreamingHost::default(), &Params::new())
        .expect_err("a second result is refused");
    assert_eq!(
        err,
        PluginError::failed(super::super::result::SECOND_RESULT),
        "the words differ from the in-process host's"
    );
}

/// A colour, metadata and a channel name set after the planes reach the host
/// as they are set — which the C contract has always allowed and the host
/// once refused.
#[test]
fn a_description_set_after_the_planes_reaches_the_host() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        declare(s, 2, "late");
        push(s, 1.0);
        push(s, 2.0);
        let info = abi::FtStackInfo {
            struct_size: std::mem::size_of::<abi::FtStackInfo>() as u32,
            mode: 0,
            present: abi::FT_HAS_SPACING_X | abi::FT_HAS_SPACING_Y,
            _pad: 0,
            spacing_x: 0.5,
            spacing_y: 0.5,
            spacing_z: 0.0,
            frame_interval_s: 0.0,
            calibration_offset: 0.0,
            calibration_scale: 0.0,
        };
        let steps = [
            (s.set_channel)(s.ctx, 0, abi::FtStr::EMPTY, 0x00FF00FF),
            (s.set_info)(
                s.ctx,
                &info,
                abi::FtStr::from_str("micron"),
                abi::FtStr::EMPTY,
            ),
            (s.set_channel_name)(s.ctx, 0, abi::FtStr::from_str("GCaMP")),
        ];
        if steps.iter().any(|&st| st != abi::FtStatus::Ok) {
            return abi::FtStatus::Error;
        }
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY)
    }
    let mut p = plugin_with_run!(run);
    let mut host = StreamingHost::default();
    p.run(&mut host, &Params::new()).expect("runs");
    assert_eq!(host.planes.len(), 2);
    assert_eq!(host.begun[0].channel_colors, Vec::<[u8; 3]>::new());
    assert_eq!(host.described.len(), 3, "told of each change");
    let last = host.described.last().unwrap();
    assert_eq!(last.channel_colors, vec![[255, 0, 255]]);
    let meta = last.metadata.as_ref().expect("the metadata arrived");
    assert_eq!(meta.unit.as_deref(), Some("micron"));
    assert_eq!(meta.spacing.x, Some(0.5));
    assert_eq!(meta.channel_names, vec!["GCaMP"]);
}

/// A host that cannot take a plane fails the run with its own reason, not
/// with the bare status the plugin was handed.
#[test]
fn a_host_that_cannot_take_a_plane_says_why() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        declare(s, 3, "full");
        for v in [1.0, 2.0, 3.0] {
            let st = push(s, v);
            if st != abi::FtStatus::Ok {
                return st;
            }
        }
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY)
    }
    let mut p = plugin_with_run!(run);
    let mut host = StreamingHost {
        fail_at: Some(1),
        ..Default::default()
    };
    let err = p
        .run(&mut host, &Params::new())
        .expect_err("the refused plane fails the run");
    let text = err.to_string();
    assert!(text.contains("plane 1 of the result"), "{text}");
    assert!(text.contains("the disk is full"), "{text}");
    assert_eq!(host.planes.len(), 1);
}

/// Streams through `ImageStream`, compiled in, and colours its result once the
/// planes are out.
#[derive(Default)]
struct Streams;

impl Plugin for Streams {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.test.streams", "Streams")
    }
    fn run(&mut self, h: &mut dyn HostContext, _p: &Params) -> Result<Outcome, PluginError> {
        let spec = fasttiff_plugin_api::ImageSpec {
            width: 2,
            height: 2,
            channels: 1,
            slices: 1,
            frames: 2,
            pixel_type: PixelType::F32,
            channel_colors: Vec::new(),
            metadata: Some(StackInfo::default()),
            name: "made".into(),
        };
        let mut out = fasttiff_plugin_api::ImageStream::begin(h, spec)?;
        let mut buf = Vec::new();
        for t in 0..2 {
            h.read_plane_f32(Plane::new(0, 0, 0), &mut buf)?;
            buf.iter_mut().for_each(|v| *v += t as f32);
            out.push(h, PlaneRef::F32(&buf))?;
        }
        out.describe(h, |s| s.channel_colors = vec![[1, 2, 3]])?;
        out.finish(StreamTarget::NewDocument)
    }
}

/// The in-process lane streams through the same boundary: the plugin's
/// `ImageStream` pushes through `fasttiff-plugin`'s host into this sink and on
/// to the run's host, and its late colour follows.
#[test]
fn a_built_in_streams_through_the_boundary() {
    let mut p = plugin_of::<Streams>().expect("registers");
    let mut host = StreamingHost::default();
    let out = p.run(&mut host, &Params::new()).expect("runs");
    assert_eq!(
        out,
        Outcome::Streamed {
            target: StreamTarget::NewDocument
        }
    );
    assert_eq!(
        host.planes,
        vec![
            PlaneData::F32(vec![1.0, 2.0, 3.0, 4.0]),
            PlaneData::F32(vec![2.0, 3.0, 4.0, 5.0])
        ]
    );
    assert_eq!(host.begun.len(), 1);
    assert_eq!(
        host.described.last().map(|s| s.channel_colors.clone()),
        Some(vec![[1, 2, 3]])
    );
}

/// The host's half of "one call at a time": a plane pushed from a second
/// thread while the first is inside a read is refused, not run beside it —
/// that would be two `&mut` to one host — and the run fails saying why.
#[test]
fn a_plugin_calling_from_two_threads_at_once_is_refused() {
    struct Sink(abi::FtSink);
    // SAFETY: the sink is the run's own, which outlives the thread: it is
    // joined before `run` returns. Sending it is the misbehaviour under test.
    unsafe impl Send for Sink {}

    unsafe extern "C" fn run(
        h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        declare(s, 2, "racy");
        push(s, 0.0);
        let other = Sink(*s);
        let pusher = std::thread::spawn(move || {
            let other = other;
            // Once the run's own thread is inside a read...
            wait_for(&HELD);
            let st = push(&other.0, 1.0);
            RELEASE.store(true, std::sync::atomic::Ordering::Release);
            st
        });
        let mut buf = [0.0f32; 4];
        let read = ((*h).read_plane_f32)((*h).ctx, 0, 0, 0, buf.as_mut_ptr(), 4);
        let pushed = pusher.join().unwrap_or(abi::FtStatus::Panic);
        if read != abi::FtStatus::Ok || pushed == abi::FtStatus::Ok {
            // The push ran beside the read: the thing that must not happen.
            return abi::FtStatus::Panic;
        }
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY)
    }
    let mut p = plugin_with_run!(run);
    let mut host = StreamingHost {
        hold_reads: true,
        ..Default::default()
    };
    let err = p
        .run(&mut host, &Params::new())
        .expect_err("a call from a second thread is refused");
    assert!(err.to_string().contains("two threads at once"), "{err}");
    assert_eq!(host.planes.len(), 1, "the second thread's plane got in");
}

/// End to end, into a file: a plugin behind the boundary colours its result
/// after pushing every plane of it, and the colour is in the file the app's
/// host wrote — it was refused once, the file's header being taken to be
/// written by the first plane.
#[test]
#[cfg_attr(miri, ignore = "writes a file")]
fn a_colour_set_after_the_planes_is_in_the_file() {
    unsafe extern "C" fn run(
        _h: *const abi::FtHost,
        _v: *const abi::FtValue,
        _n: u64,
        sink: *const abi::FtSink,
    ) -> abi::FtStatus {
        let s = &*sink;
        declare(s, 2, "coloured late");
        push(s, 1.0);
        push(s, 2.0);
        if (s.set_channel)(s.ctx, 0, abi::FtStr::EMPTY, 0x00FF00FF) != abi::FtStatus::Ok {
            return abi::FtStatus::Error;
        }
        (s.set_outcome)(s.ctx, abi::FtOutcomeKind::NewDocument, abi::FtStr::EMPTY)
    }
    let source = super::super::to_stack(
        &ImageResult {
            width: 2,
            height: 2,
            channels: 1,
            slices: 1,
            frames: 1,
            pixel_type: PixelType::F32,
            planes: vec![PlaneData::F32(vec![0.0; 4])],
            channel_colors: Vec::new(),
            metadata: None,
            name: "source".into(),
        },
        None,
        false,
    )
    .unwrap();
    let dir = std::env::temp_dir().join(format!("ft-library-late-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut host = super::super::StackHost::new(&source, FakeHost::default().view)
        .streaming_to(super::super::ResultDest::Dir(dir.clone()));
    let mut p = plugin_with_run!(run);
    let out = p.run(&mut host, &Params::new()).expect("runs");
    assert!(matches!(out, Outcome::Streamed { .. }), "{out:?}");
    let file = host.take_result().expect("streamed").expect("finished");
    assert_eq!(
        file.spec().channel_colors,
        vec![[255, 0, 255]],
        "the spec kept up"
    );
    let back =
        fast_tiff_lib::TiffStack::from_bytes(std::fs::read(file.path().unwrap()).unwrap()).unwrap();
    assert_eq!(back.frames.len(), 2);
    assert!(
        back.meta.has_explicit_luts,
        "the late colour is not in the file"
    );
    assert_eq!(back.meta.channel_display[0].lut[255], [255, 0, 255]);
    drop(file);
    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------- regions with vertices, and reads of boxes

/// A [`FakeHost`] whose user drew `regions` on its 2x2 plane.
struct Drawn {
    base: FakeHost,
    regions: Vec<fasttiff_plugin_api::Roi>,
}

impl HostContext for Drawn {
    fn image(&self) -> ImageInfo {
        self.base.image()
    }
    fn view(&self) -> &ViewParams {
        self.base.view()
    }
    fn stack_info(&self) -> &StackInfo {
        self.base.stack_info()
    }
    fn read_plane_u16_into(&mut self, p: Plane, out: &mut [u16]) -> Result<(), PluginError> {
        self.base.read_plane_u16_into(p, out)
    }
    fn read_plane_f32_into(&mut self, p: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        self.base.read_plane_f32_into(p, out)
    }
    fn selection(&self) -> fasttiff_plugin_api::Selection<'_> {
        &self.regions
    }
    fn progress(&mut self, f: f32) -> bool {
        self.base.progress(f)
    }
    fn log(&mut self, m: &str) {
        self.base.log(m)
    }
}

/// One region of each shape: a rectangle, a polygon reaching off the
/// image, a polyline three pixels wide, points with one marked twice, a
/// polygon wholly off the image, an ellipse on the image and one reaching
/// above and left of it.
fn drawn() -> Vec<fasttiff_plugin_api::Roi> {
    use fasttiff_plugin_api::Roi;
    vec![
        Roi::rect(0, 0, 1, 2).unwrap(),
        Roi::polygon(vec![(-1, 0), (2, 0), (2, 3)]).unwrap(),
        Roi::polyline(vec![(0, 1), (2, 1)], 3).unwrap(),
        Roi::points(vec![(1, 1), (0, 1), (1, 1)]).unwrap(),
        Roi::polygon(vec![(5, 5), (8, 5), (8, 8)]).unwrap(),
        Roi::ellipse(1, 0, 1, 2).unwrap(),
        Roi::ellipse(-1, -1, 3, 4).unwrap(),
    ]
}

/// An allocation of exactly `bytes` bytes, aligned to `align` and filled
/// with `fill`: an out-parameter as a plugin makes one, so that under Miri a
/// host writing a byte past it fails.
struct Block {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl Block {
    fn new(bytes: usize, align: usize, fill: u8) -> Self {
        let layout = std::alloc::Layout::from_size_align(bytes.max(1), align).unwrap();
        // SAFETY: a non-zero size and a power-of-two alignment.
        let ptr = unsafe { std::alloc::alloc(layout) };
        assert!(!ptr.is_null());
        // SAFETY: `ptr` holds `layout.size()` bytes.
        unsafe { std::ptr::write_bytes(ptr, fill, layout.size()) };
        Block { ptr, layout }
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: initialised by `new`, and only ever written by the host
        // within it.
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }

    fn at<T>(&self) -> *mut T {
        self.ptr.cast()
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: allocated by `new` with this layout.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) }
    }
}

/// The `u32` at `word` of `block`, as the region record lays them out.
fn word(block: &Block, word: usize) -> u32 {
    u32::from_ne_bytes(block.bytes()[4 * word..4 * word + 4].try_into().unwrap())
}

/// Region `index`'s record as a plugin allocating `size` bytes of it gets
/// it: the status, and the record's words.
///
/// # Safety
/// `table` must be a live host table.
unsafe fn record_of(table: &abi::FtHost, index: u64, size: usize) -> (abi::FtStatus, Vec<u32>) {
    let block = Block::new(size, 4, 0xab);
    block.at::<u32>().write(size as u32);
    let st = (table.selection_roi)(table.ctx, index, block.at());
    (st, (0..size / 4).map(|w| word(&block, w)).collect())
}

/// A plugin built before minor 11 allocates a 24-byte region record and is
/// filled only that far: a rectangle as itself, an ellipse on the image as
/// itself, and a polygon, a polyline, points or an ellipse reaching above or
/// left of the image as the tight box of the pixels it covers, a rectangle —
/// with no vertices to ask for. Under Miri a record written past its 24
/// bytes fails.
#[test]
fn a_plugin_before_minor_11_sees_a_vertex_region_as_its_box() {
    for minor in [0, 9, 10] {
        let mut inner = Drawn {
            base: FakeHost::default(),
            regions: drawn(),
        };
        let regions = inner.regions.clone();
        let cell = Gated::new(HostCell::new(&mut inner, "n".into(), String::new(), minor));
        let table = host_table(&cell);
        for (i, roi) in regions.iter().enumerate() {
            // SAFETY: the table's own context, alive for the calls.
            let (st, words) = unsafe { record_of(&table, i as u64, 24) };
            assert_eq!(st, abi::FtStatus::Ok);
            let (shape, (x, y, w, h)) = match roi.shape() {
                fasttiff_plugin_api::Shape::Rect => (abi::FT_SHAPE_RECT, (0, 0, 1, 2)),
                fasttiff_plugin_api::Shape::Ellipse if roi.bounds().x0 >= 0 => {
                    (abi::FT_SHAPE_ELLIPSE, (1, 0, 1, 2))
                }
                _ => (
                    abi::FT_SHAPE_RECT,
                    roi.spans(2, 2).bounds().unwrap_or((2, 2, 1, 1)),
                ),
            };
            assert_eq!(words, [24, shape, x, y, w, h], "minor {minor}, {i}");
            // SAFETY: as above; nothing is written for a region with none.
            let st =
                unsafe { (table.selection_vertices)(table.ctx, i as u64, std::ptr::null_mut(), 0) };
            assert_eq!(
                st,
                abi::FtStatus::Ok,
                "minor {minor}, {i}: vertices to ask for"
            );
        }
    }
}

/// From minor 11 a polygon, a polyline and points cross as themselves: the
/// shape, its line width, its vertex count, and as its box the tight box of
/// the pixels it covers (or a 1x1 box past the image's corner for one that
/// covers none); and `selection_vertices` writes exactly its vertices into
/// a buffer of exactly that many. A record and a buffer each allocated to
/// the byte, so under Miri a write past either fails.
#[test]
fn a_vertex_region_crosses_as_itself_from_minor_11() {
    use fasttiff_plugin_api::Shape;
    let mut inner = Drawn {
        base: FakeHost::default(),
        regions: drawn(),
    };
    let regions = inner.regions.clone();
    let cell = Gated::new(HostCell::new(
        &mut inner,
        "n".into(),
        String::new(),
        abi::ABI_MINOR,
    ));
    let table = host_table(&cell);
    let size = std::mem::size_of::<abi::FtRoi>();
    for (i, roi) in regions.iter().enumerate() {
        // SAFETY: the table's own context, alive for the calls.
        let (st, words) = unsafe { record_of(&table, i as u64, size) };
        assert_eq!(st, abi::FtStatus::Ok);
        let n = roi.vertices().len() as u32;
        let tight = roi.spans(2, 2).bounds().unwrap_or((2, 2, 1, 1));
        let b = roi.bounds();
        let (shape, (x, y, w, h), width, count) = match roi.shape() {
            Shape::Rect => (abi::FT_SHAPE_RECT, (0, 0, 1, 2), 0, 0),
            Shape::Polygon => (abi::FT_SHAPE_POLYGON, tight, 0, n),
            Shape::Polyline { width } => (abi::FT_SHAPE_POLYLINE, tight, width, n),
            Shape::Points => (abi::FT_SHAPE_POINTS, tight, 0, n),
            Shape::Ellipse if b.x0 >= 0 => (abi::FT_SHAPE_ELLIPSE, (1, 0, 1, 2), 0, 0),
            // Its corner is above and left of the image, where the record's
            // cannot go: its corners come as two vertices.
            Shape::Ellipse => (abi::FT_SHAPE_ELLIPSE, tight, 0, 2),
        };
        assert_eq!(words, [size as u32, shape, x, y, w, h, width, count], "{i}");

        let flat: Vec<i32> = if count == 2 && roi.shape() == Shape::Ellipse {
            vec![b.x0, b.y0, b.x1, b.y1]
        } else {
            roi.vertices().iter().flat_map(|&(x, y)| [x, y]).collect()
        };
        let block = Block::new(4 * flat.len(), 4, 0xab);
        // SAFETY: as above; the block holds exactly the vertices.
        let st = unsafe {
            (table.selection_vertices)(table.ctx, i as u64, block.at(), flat.len() as u64)
        };
        assert_eq!(st, abi::FtStatus::Ok, "{i}");
        let got: Vec<i32> = (0..flat.len()).map(|w| word(&block, w) as i32).collect();
        assert_eq!(got, flat, "{i}");
    }
    // The polyline's width and a repeated point crossed.
    assert_eq!(regions[2].shape(), Shape::Polyline { width: 3 });
    assert_eq!(regions[3].vertices().len(), 3);
}

/// A vertex buffer that cannot hold a region's vertices — null, a vertex
/// short, misaligned — is refused with nothing written; a region past the
/// last is out of range; a rectangle has none, and a null buffer is fine.
#[test]
fn a_vertex_buffer_that_cannot_hold_them_is_refused() {
    let mut inner = Drawn {
        base: FakeHost::default(),
        regions: drawn(),
    };
    let cell = Gated::new(HostCell::new(
        &mut inner,
        "n".into(),
        String::new(),
        abi::ABI_MINOR,
    ));
    let table = host_table(&cell);
    // SAFETY (each call): the table's own context; every buffer is the
    // plugin's for the `cap` it states.
    unsafe {
        let st = (table.selection_vertices)(table.ctx, 1, std::ptr::null_mut(), 6);
        assert_eq!(st, abi::FtStatus::BadArgument, "null");
        let short = Block::new(4 * 5, 4, 0xab);
        let st = (table.selection_vertices)(table.ctx, 1, short.at(), 5);
        assert_eq!(st, abi::FtStatus::BadArgument, "a vertex short");
        assert!(short.bytes().iter().all(|&b| b == 0xab), "written");
        let wide = Block::new(4 * 7, 4, 0xab);
        let st = (table.selection_vertices)(table.ctx, 1, wide.ptr.add(1).cast(), 6);
        assert_eq!(st, abi::FtStatus::BadArgument, "misaligned");
        assert!(wide.bytes().iter().all(|&b| b == 0xab), "written");
        let st = (table.selection_vertices)(table.ctx, 7, wide.at(), 6);
        assert_eq!(st, abi::FtStatus::OutOfRange);
        let st = (table.selection_vertices)(table.ctx, u64::MAX, wide.at(), 6);
        assert_eq!(st, abi::FtStatus::OutOfRange);
        let st = (table.selection_vertices)(table.ctx, 0, std::ptr::null_mut(), 0);
        assert_eq!(st, abi::FtStatus::Ok, "a rectangle has no vertices");
    }
}

/// A box of a plane crosses into the plugin's buffer, as `f32`, as `f64`
/// and in the stack's type, each buffer allocated to exactly the box's
/// bytes; and one that cannot hold it — null, short, misaligned — is
/// refused before the host reads anything, as a box past the plane, one
/// with no pixel and a plane outside the stack are out of range.
#[test]
fn a_box_of_a_plane_crosses_into_the_plugins_buffer() {
    let mut inner = FakeHost::default();
    let cell = Gated::new(HostCell::new(
        &mut inner,
        "n".into(),
        String::new(),
        abi::ABI_MINOR,
    ));
    let t = host_table(&cell);
    // The right column of [1, 2, 3, 4].
    let (x, y, w, h) = (1, 0, 1, 2);
    // SAFETY (each call): the table's own context, and buffers the plugin's
    // for the capacity each states.
    unsafe {
        let b32 = Block::new(8, 4, 0xab);
        let st = (t.read_region_f32)(t.ctx, 0, 0, 0, x, y, w, h, b32.at(), 2);
        assert_eq!(st, abi::FtStatus::Ok);
        assert_eq!(
            [word(&b32, 0), word(&b32, 1)],
            [2f32.to_bits(), 4f32.to_bits()]
        );
        let b64 = Block::new(16, 8, 0xab);
        let st = (t.read_region_f64)(t.ctx, 0, 0, 0, x, y, w, h, b64.at(), 2);
        assert_eq!(st, abi::FtStatus::Ok);
        assert_eq!(*b64.at::<[f64; 2]>(), [2.0, 4.0]);
        let native = Block::new(8, 4, 0xab);
        let st = (t.read_region_native)(t.ctx, 0, 0, 0, x, y, w, h, native.at(), 8);
        assert_eq!(st, abi::FtStatus::Ok);
        assert_eq!(
            [word(&native, 0), word(&native, 1)],
            [2f32.to_bits(), 4f32.to_bits()]
        );

        let untouched = |b: &Block| b.bytes().iter().all(|&v| v == 0xab);
        let st = (t.read_region_f32)(t.ctx, 0, 0, 0, x, y, w, h, std::ptr::null_mut(), 2);
        assert_eq!(st, abi::FtStatus::BadArgument, "null");
        let short = Block::new(4, 4, 0xab);
        let st = (t.read_region_f32)(t.ctx, 0, 0, 0, x, y, w, h, short.at(), 1);
        assert_eq!(st, abi::FtStatus::BadArgument, "short");
        assert!(untouched(&short));
        let st = (t.read_region_native)(t.ctx, 0, 0, 0, x, y, w, h, short.at(), 4);
        assert_eq!(st, abi::FtStatus::BadArgument, "native short");
        assert!(untouched(&short));
        let odd = Block::new(12, 4, 0xab);
        let st = (t.read_region_f32)(t.ctx, 0, 0, 0, x, y, w, h, odd.ptr.add(1).cast(), 2);
        assert_eq!(st, abi::FtStatus::BadArgument, "misaligned");
        assert!(untouched(&odd));
        for (c, bx, by, bw, bh) in [
            (0, 2, 0, 1, 1),
            (0, 1, 1, 1, 2),
            (0, 0, 0, 0, 1),
            (1, 0, 0, 1, 1),
        ] {
            let b = Block::new(8, 4, 0xab);
            let st = (t.read_region_f32)(t.ctx, c, 0, 0, bx, by, bw, bh, b.at(), 2);
            assert_eq!(
                st,
                abi::FtStatus::OutOfRange,
                "({c}, {bx}, {by}, {bw}, {bh})"
            );
            assert!(untouched(&b));
        }
    }
}

/// A plugin built before the wide types is told `F32` for a wide stack, and
/// a native box of it is the box's `f32` values, four bytes a sample, as a
/// native plane is; from minor 10 it is the stack's own samples.
#[test]
fn a_native_box_of_a_wide_stack_is_held_back_as_a_plane_is() {
    for (minor, bytes) in [(9, 4), (abi::ABI_MINOR, 8)] {
        let mut inner = Typed::new(PixelType::F64);
        let cell = Gated::new(HostCell::new(&mut inner, "n".into(), String::new(), minor));
        let t = host_table(&cell);
        let b = Block::new(2 * bytes, bytes, 0xab);
        // SAFETY: the table's own context, and a buffer of exactly the box.
        let st =
            unsafe { (t.read_region_native)(t.ctx, 0, 0, 0, 1, 0, 1, 2, b.at(), 2 * bytes as u64) };
        assert_eq!(st, abi::FtStatus::Ok, "minor {minor}");
        // [`TYPED`]'s right column.
        let want: Vec<u8> = if bytes == 4 {
            [0.4f32, 300.0]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect()
        } else {
            [0.4f32, 300.0]
                .iter()
                .flat_map(|&v| f64::from(v).to_ne_bytes())
                .collect()
        };
        assert_eq!(b.bytes(), want, "minor {minor}");
    }
}

/// The bytes of a plane in its lane, in this machine's order.
fn lane_bytes(plane: &PlaneRef<'_>) -> Vec<u8> {
    match *plane {
        PlaneRef::U8(s) => s.to_vec(),
        PlaneRef::U16(s) => bytemuck::cast_slice(s).to_vec(),
        PlaneRef::F32(s) => bytemuck::cast_slice(s).to_vec(),
        PlaneRef::U32(s) => bytemuck::cast_slice(s).to_vec(),
        PlaneRef::F64(s) => bytemuck::cast_slice(s).to_vec(),
    }
}

/// A native box of a stack of every type crosses into a buffer of exactly
/// its bytes, aligned only for the type: the box's samples of the native
/// plane. A buffer a byte short is refused with nothing written.
///
/// Each type has its own arm in the table's native region read, and each
/// arm turns the plugin's byte count into samples of its lane: under Miri,
/// an arm that took the bytes for samples would let the host write past the
/// short buffer, and fail.
#[test]
fn a_native_box_of_every_type_crosses_into_exactly_its_bytes() {
    for ty in EVERY_TYPE {
        let k = ty.bytes();
        // Samples 1 and 3, the right column, of the plane read whole.
        let want = {
            let mut buf = NativeBuf::new();
            let mut whole = Typed::new(ty);
            let plane = whole
                .read_plane_native_buf(Plane::new(0, 0, 0), &mut buf)
                .expect("the whole plane");
            let bytes = lane_bytes(&plane);
            [&bytes[k..2 * k], &bytes[3 * k..4 * k]].concat()
        };
        let mut inner = Typed::new(ty);
        let (x, y, w, h) = (1, 0, 1, 2);
        let b = Block::new(2 * k, k, 0xab);
        let short = Block::new(2 * k - 1, k, 0xab);
        {
            let cell = Gated::new(HostCell::new(
                &mut inner,
                "n".into(),
                String::new(),
                abi::ABI_MINOR,
            ));
            let t = host_table(&cell);
            // SAFETY (both calls): the table's own context, and buffers the
            // plugin's for the bytes each states.
            unsafe {
                let st = (t.read_region_native)(t.ctx, 0, 0, 0, x, y, w, h, b.at(), 2 * k as u64);
                assert_eq!(st, abi::FtStatus::Ok, "{ty:?}");
                let st = (t.read_region_native)(
                    t.ctx,
                    0,
                    0,
                    0,
                    x,
                    y,
                    w,
                    h,
                    short.at(),
                    2 * k as u64 - 1,
                );
                assert_eq!(st, abi::FtStatus::BadArgument, "{ty:?}: a byte short");
            }
        }
        assert_eq!(b.bytes(), want, "{ty:?}");
        assert!(
            short.bytes().iter().all(|&v| v == 0xab),
            "{ty:?}: the short buffer was written"
        );
        // The good read was the one native read the host was asked for.
        assert_eq!(inner.at.len(), 1, "{ty:?}");
    }
}

/// The shims a dialog and an import run through refuse a box with their own
/// refusal, as they refuse a plane, without asking the host behind them
/// about the plane first: the provided region reads would check it and make
/// a plane's buffer before the plane read beneath them refused, and an
/// import's zero-sized image would have them say the box is out of range.
#[test]
fn a_dialog_or_an_import_reads_no_box() {
    struct Quiet;
    impl ImportHost for Quiet {
        fn progress(&mut self, _f: f32) -> bool {
            true
        }
        fn log(&mut self, _m: &str) {}
    }
    /// [`FakeHost`], counting what a provided region read would ask of it.
    struct Counting {
        base: FakeHost,
        asked: std::cell::Cell<usize>,
    }
    impl HostContext for Counting {
        fn image(&self) -> ImageInfo {
            self.base.image()
        }
        fn view(&self) -> &ViewParams {
            self.base.view()
        }
        fn stack_info(&self) -> &StackInfo {
            self.base.stack_info()
        }
        fn check_plane(&self, p: Plane) -> Result<usize, PluginError> {
            self.asked.set(self.asked.get() + 1);
            self.base.check_plane(p)
        }
        fn read_plane_u16_into(&mut self, p: Plane, o: &mut [u16]) -> Result<(), PluginError> {
            self.base.read_plane_u16_into(p, o)
        }
        fn read_plane_f32_into(&mut self, p: Plane, o: &mut [f32]) -> Result<(), PluginError> {
            self.base.read_plane_f32_into(p, o)
        }
        fn progress(&mut self, f: f32) -> bool {
            self.base.progress(f)
        }
        fn log(&mut self, m: &str) {
            self.base.log(m)
        }
    }
    let (p, r) = (Plane::new(0, 0, 0), (0, 0, 1, 1));
    let mut quiet = Quiet;
    let mut import = ImportOnly(&mut quiet);
    let none = PluginError::unsupported("no stack is open during an import");
    assert_eq!(
        import.read_region_f32_into(p, r, &mut [0.0]),
        Err(none.clone())
    );
    assert_eq!(
        import.read_region_f64_into(p, r, &mut [0.0]),
        Err(none.clone())
    );
    assert_eq!(
        import.read_region_native(p, r, NativeMut::U16(&mut [0])),
        Err(none)
    );
    let host = Counting {
        base: FakeHost::default(),
        asked: std::cell::Cell::new(0),
    };
    let mut dialog = ReadOnly(&host);
    let dialog_refusal = PluginError::failed("pixels cannot be read while declaring a dialog");
    assert_eq!(
        dialog.read_region_f32_into(p, r, &mut [0.0]),
        Err(dialog_refusal.clone())
    );
    assert_eq!(
        dialog.read_region_f64_into(p, r, &mut [0.0]),
        Err(dialog_refusal.clone())
    );
    assert_eq!(
        dialog.read_region_native(p, r, NativeMut::F32(&mut [0.0])),
        Err(dialog_refusal)
    );
    assert_eq!(host.asked.get(), 0, "the host was asked about the plane");
    // What the count would have caught: the provided read asks.
    let mut provided = Counting {
        base: FakeHost::default(),
        asked: std::cell::Cell::new(0),
    };
    provided
        .read_region_f32_into(p, r, &mut [0.0])
        .expect("the provided read");
    assert_eq!(provided.asked.get(), 1);
}

// ------------------------------------------------------------------- tables

/// A table of `rows` rows in every kind of column, with the values a
/// marshalling bug would change: NaN with a payload, a negative zero, a
/// subnormal, the infinities, the ends of `i64`, and text that is empty,
/// not ASCII, or needs quoting in CSV.
fn a_table_of(rows: usize) -> Table {
    let odd = [
        f64::from_bits(0x7FF8_0000_DEAD_BEEF),
        -0.0,
        f64::MIN_POSITIVE / 3.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.1 + 0.2,
    ];
    let words = ["", "région", "a, \"b\"", "two\r\nlines", "Ⅸ"];
    Table::new("Measurements")
        .column(Column::str(
            "Label",
            (0..rows)
                .map(|r| format!("{}{r}", words[r % words.len()]))
                .collect(),
        ))
        .column(Column::i64(
            "Count",
            (0..rows)
                .map(|r| match r % 3 {
                    0 => i64::MIN + r as i64,
                    1 => i64::MAX - r as i64,
                    _ => -(r as i64),
                })
                .collect(),
        ))
        .column(
            Column::f64(
                "Mean",
                (0..rows)
                    .map(|r| match r % 7 {
                        6 => r as f64 / 7.0,
                        k => odd[k],
                    })
                    .collect(),
            )
            .unit("photons"),
        )
}

/// A table's columns, with each float as its bits, so a NaN compares equal to
/// itself and a negative zero unequal to a positive one.
fn exactly(t: &Table) -> Vec<(String, String, Vec<u64>, Vec<String>)> {
    t.columns
        .iter()
        .map(|c| {
            let (bits, text) = match &c.data {
                ColumnData::F64(v) => (v.iter().map(|x| x.to_bits()).collect(), Vec::new()),
                ColumnData::I64(v) => (v.iter().map(|&x| x as u64).collect(), Vec::new()),
                ColumnData::Str(v) => (Vec::new(), v.clone()),
            };
            (c.name.clone(), c.unit.clone(), bits, text)
        })
        .collect()
}

/// How many rows the round trip carries. Miri interprets every copy, so it
/// gets a table that still spans every pattern of values many times over.
const ROUND_TRIP_ROWS: usize = if cfg!(miri) { 300 } else { 100_000 };

/// Returns [`a_table_of`] [`ROUND_TRIP_ROWS`] rows.
#[derive(Default)]
struct Tabulates;

impl Plugin for Tabulates {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.test.tabulates", "Tabulates")
    }
    fn run(&mut self, _h: &mut dyn HostContext, _p: &Params) -> Result<Outcome, PluginError> {
        Ok(Outcome::Table(a_table_of(ROUND_TRIP_ROWS)))
    }
}

/// A hundred thousand rows of every kind of column come through the C ABI
/// exactly — every float's bits, every integer, every string — the plugin's
/// half and the host's both the real ones.
#[test]
fn a_hundred_thousand_rows_cross_the_boundary_exactly() {
    let mut p = plugin_of::<Tabulates>().expect("registers");
    let out = p
        .run(&mut FakeHost::default(), &Params::new())
        .expect("runs");
    let Outcome::Table(got) = out else {
        panic!("a table should arrive, not {out:?}");
    };
    let want = a_table_of(ROUND_TRIP_ROWS);
    assert_eq!(got.rows(), ROUND_TRIP_ROWS);
    assert_eq!(got.title, want.title);
    assert!(exactly(&got) == exactly(&want), "a value changed crossing");
    // And so the same file is saved from it.
    assert_eq!(got.to_csv(), want.to_csv());
}

/// Declare a table titled `T`.
unsafe fn table_begin(t: &abi::FtSink) -> abi::FtStatus {
    (t.begin_table)(t.ctx, abi::FtStr::from_str("T"))
}

/// Push `v` as a column of numbers called `name`.
unsafe fn f64_column(t: &abi::FtSink, name: &str, v: &[f64]) -> abi::FtStatus {
    (t.push_column_f64)(
        t.ctx,
        abi::FtStr::from_str(name),
        abi::FtStr::EMPTY,
        v.as_ptr(),
        v.len() as u64,
    )
}

/// The happy path through the sink alone, so the refusals below are not just
/// "everything is refused".
#[test]
fn a_well_formed_table_arrives_as_one() {
    let sink = against_the_sink(|t| unsafe {
        assert_eq!(table_begin(t), abi::FtStatus::Ok);
        let ints = [3i64, -4];
        assert_eq!(
            (t.push_column_i64)(
                t.ctx,
                abi::FtStr::from_str("N"),
                abi::FtStr::EMPTY,
                ints.as_ptr(),
                2
            ),
            abi::FtStatus::Ok
        );
        let cells = [abi::FtStr::from_str("x"), abi::FtStr::EMPTY];
        assert_eq!(
            (t.push_column_str)(
                t.ctx,
                abi::FtStr::from_str("Label"),
                abi::FtStr::EMPTY,
                cells.as_ptr(),
                2
            ),
            abi::FtStatus::Ok
        );
        let means = [0.5f64, 1.5];
        assert_eq!(
            (t.push_column_f64)(
                t.ctx,
                abi::FtStr::from_str("Mean"),
                abi::FtStr::from_str("µm"),
                means.as_ptr(),
                2
            ),
            abi::FtStatus::Ok
        );
        assert_eq!((t.end_table)(t.ctx), abi::FtStatus::Ok);
        (t.set_outcome)(t.ctx, abi::FtOutcomeKind::Table, abi::FtStr::EMPTY);
    });
    let Ok(Outcome::Table(table)) = sink.finish("test") else {
        panic!("a well-formed table should arrive");
    };
    assert_eq!(
        table,
        Table::new("T")
            .column(Column::i64("N", vec![3, -4]))
            .column(Column::str("Label", vec!["x".into(), String::new()]))
            .column(Column::f64("Mean", vec![0.5, 1.5]).unit("µm"))
    );
}

/// A table of no rows, its columns pushed with null pointers, is a table: the
/// pointer of an empty column is never read.
#[test]
fn an_empty_column_needs_no_values_behind_it() {
    let sink = against_the_sink(|t| unsafe {
        assert_eq!(table_begin(t), abi::FtStatus::Ok);
        let none = abi::FtStr::EMPTY;
        let name = abi::FtStr::from_str("A");
        assert_eq!(
            (t.push_column_f64)(t.ctx, name, none, std::ptr::null(), 0),
            abi::FtStatus::Ok
        );
        assert_eq!(
            (t.push_column_i64)(t.ctx, name, none, std::ptr::null(), 0),
            abi::FtStatus::Ok
        );
        assert_eq!(
            (t.push_column_str)(t.ctx, name, none, std::ptr::null(), 0),
            abi::FtStatus::Ok
        );
        assert_eq!((t.end_table)(t.ctx), abi::FtStatus::Ok);
        (t.set_outcome)(t.ctx, abi::FtOutcomeKind::Table, abi::FtStr::EMPTY);
    });
    let Ok(Outcome::Table(table)) = sink.finish("test") else {
        panic!("a table of no rows is a table");
    };
    assert_eq!((table.rows(), table.columns.len()), (0, 3));
}

/// Run `push` against a begun table, then ask for it to be shown, and say
/// what the host made of that.
fn refusal(push: impl FnOnce(&abi::FtSink) -> abi::FtStatus) -> String {
    let sink = against_the_sink(|t| unsafe {
        assert_eq!(table_begin(t), abi::FtStatus::Ok);
        assert_eq!(push(t), abi::FtStatus::BadArgument, "it should be refused");
        (t.end_table)(t.ctx);
        (t.set_outcome)(t.ctx, abi::FtOutcomeKind::Table, abi::FtStr::EMPTY);
    });
    sink.finish("test")
        .expect_err("a refused column must fail the run")
        .to_string()
}

/// A column of a length other than the first one's is refused as it comes,
/// in `Table::validate`'s words, and nothing of it is kept.
#[test]
fn a_column_of_another_length_is_refused() {
    let err = refusal(|t| unsafe {
        assert_eq!(f64_column(t, "A", &[1.0, 2.0]), abi::FtStatus::Ok);
        f64_column(t, "B", &[1.0])
    });
    assert!(
        err.contains("\"B\" has 1 values where the table has 2 rows"),
        "{err}"
    );
}

/// A null, a misaligned pointer, a cell that is not text: refused, never read
/// as values.
#[test]
fn a_column_with_nothing_sound_behind_it_is_refused() {
    let err = refusal(|t| unsafe {
        (t.push_column_f64)(
            t.ctx,
            abi::FtStr::from_str("A"),
            abi::FtStr::EMPTY,
            std::ptr::null(),
            3,
        )
    });
    assert!(err.contains("no values behind it"), "{err}");

    let backing = [0u64; 3];
    let err = refusal(|t| unsafe {
        let off = backing.as_ptr().cast::<u8>().add(1).cast::<i64>();
        (t.push_column_i64)(t.ctx, abi::FtStr::from_str("A"), abi::FtStr::EMPTY, off, 2)
    });
    assert!(err.contains("not aligned"), "{err}");

    let bad = [0xFFu8, 0xFE];
    let err = refusal(|t| unsafe {
        let cells = [
            abi::FtStr::from_str("fine"),
            abi::FtStr {
                ptr: bad.as_ptr(),
                len: 2,
            },
        ];
        (t.push_column_str)(
            t.ctx,
            abi::FtStr::from_str("L"),
            abi::FtStr::EMPTY,
            cells.as_ptr(),
            2,
        )
    });
    assert!(
        err.contains("row 1 of the column \"L\" is not text"),
        "{err}"
    );
}

/// A length past the most cells a table may have is refused before anything
/// is copied — the pointer here is dangling, and Miri would see it read — and
/// so is a text cell claiming more text than a table may hold. Each refusal
/// names the limit, for a real measurement that reached it.
#[test]
fn a_table_past_its_limits_is_refused_before_it_is_copied() {
    let err = refusal(|t| unsafe {
        let dangling = std::ptr::NonNull::<f64>::dangling().as_ptr();
        (t.push_column_f64)(
            t.ctx,
            abi::FtStr::from_str("A"),
            abi::FtStr::EMPTY,
            dangling,
            1 << 40,
        )
    });
    assert!(
        err.contains("more than 33,554,432 cells, the most a plugin may return"),
        "{err}"
    );

    let err = refusal(|t| unsafe {
        let cells = [abi::FtStr {
            ptr: std::ptr::NonNull::<u8>::dangling().as_ptr(),
            len: u64::MAX,
        }];
        (t.push_column_str)(
            t.ctx,
            abi::FtStr::from_str("A"),
            abi::FtStr::EMPTY,
            cells.as_ptr(),
            1,
        )
    });
    assert!(
        err.contains("more than 256 MiB of text, the most a plugin may return"),
        "{err}"
    );
}

/// A plugin that carries on past a refusal is refused again for what follows
/// from it; the run reports the first reason, the cause.
#[test]
fn the_first_table_refusal_is_the_one_reported() {
    let bad = [0xFFu8, 0xFE];
    let sink = against_the_sink(|t| unsafe {
        let title = abi::FtStr {
            ptr: bad.as_ptr(),
            len: 2,
        };
        assert_eq!((t.begin_table)(t.ctx, title), abi::FtStatus::BadArgument);
        assert_eq!(f64_column(t, "A", &[1.0]), abi::FtStatus::BadArgument);
        assert_eq!((t.end_table)(t.ctx), abi::FtStatus::BadArgument);
        (t.set_outcome)(t.ctx, abi::FtOutcomeKind::Table, abi::FtStr::EMPTY);
    });
    let err = sink
        .finish("test")
        .expect_err("a refused table")
        .to_string();
    assert!(
        err.contains("titled its table with something that is not text"),
        "{err}"
    );

    let err = refusal(|t| unsafe {
        assert_eq!(f64_column(t, "A", &[1.0, 2.0]), abi::FtStatus::Ok);
        let st = f64_column(t, "B", &[1.0]);
        // Carried on regardless, into a refusal of its own.
        let none = (t.push_column_f64)(
            t.ctx,
            abi::FtStr::from_str("C"),
            abi::FtStr::EMPTY,
            std::ptr::null(),
            2,
        );
        assert_eq!(none, abi::FtStatus::BadArgument);
        st
    });
    assert!(err.contains("\"B\" has 1 values"), "{err}");
}

/// Past the last column a table can have, the next is refused.
#[test]
fn a_table_of_too_many_columns_is_refused() {
    let err = refusal(|t| unsafe {
        for _ in 0..MAX_TABLE_COLUMNS {
            assert_eq!(f64_column(t, "A", &[]), abi::FtStatus::Ok);
        }
        f64_column(t, "A", &[])
    });
    assert!(
        err.contains(&format!("more than {MAX_TABLE_COLUMNS} columns")),
        "{err}"
    );
}

/// The order is the contract: begun, its columns, ended, then shown. Each way
/// out of it is refused with a reason, and none shows a table.
#[test]
fn a_table_out_of_order_is_refused() {
    let before = against_the_sink(|t| unsafe {
        assert_eq!(f64_column(t, "A", &[1.0]), abi::FtStatus::BadArgument);
    });
    let err = before.problem.expect("a column before the table");
    assert!(err.contains("before declaring the table"), "{err}");

    let after = against_the_sink(|t| unsafe {
        table_begin(t);
        (t.end_table)(t.ctx);
        assert_eq!(f64_column(t, "A", &[1.0]), abi::FtStatus::BadArgument);
    });
    let err = after.problem.expect("a column after the end");
    assert!(err.contains("after ending its table"), "{err}");

    let twice = against_the_sink(|t| unsafe {
        table_begin(t);
        assert_eq!(table_begin(t), abi::FtStatus::BadArgument);
    });
    let err = twice.problem.expect("a second table");
    assert!(err.contains("second table"), "{err}");

    let ended_twice = against_the_sink(|t| unsafe {
        table_begin(t);
        (t.end_table)(t.ctx);
        assert_eq!((t.end_table)(t.ctx), abi::FtStatus::BadArgument);
    });
    assert!(ended_twice.problem.is_some());

    let never_begun = against_the_sink(|t| unsafe {
        assert_eq!((t.end_table)(t.ctx), abi::FtStatus::BadArgument);
    });
    assert!(never_begun.problem.is_some());

    let unended = against_the_sink(|t| unsafe {
        table_begin(t);
        f64_column(t, "A", &[1.0]);
        (t.set_outcome)(t.ctx, abi::FtOutcomeKind::Table, abi::FtStr::EMPTY);
    });
    let err = unended.finish("test").expect_err("a table not ended");
    assert!(err.to_string().contains("without ending it"), "{err}");

    let undeclared = against_the_sink(|t| unsafe {
        (t.set_outcome)(t.ctx, abi::FtOutcomeKind::Table, abi::FtStr::EMPTY);
    });
    let err = undeclared.finish("test").expect_err("no table at all");
    assert!(err.to_string().contains("without declaring one"), "{err}");
}
