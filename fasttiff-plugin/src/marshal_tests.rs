//! Version skew, from the plugin's side.
//!
//! The contract promises that "an older plugin runs on a newer host and vice
//! versa". Only half of that was true: a plugin refused any host whose tables
//! were smaller than its own, so installing a plugin built against a newer ABI
//! than the running application failed the run with `BadArgument` and no
//! message at all — which is exactly how it was reported.
//!
//! The fix is that a size check answers "is this field there", not "is this
//! host at least as new as me". These pin both directions of that.

use super::*;
use crate::api::{PlaneData, Table};

unsafe extern "C" fn begin(
    _c: *mut core::ffi::c_void,
    _w: u32,
    _h: u32,
    _ch: u64,
    _sl: u64,
    _f: u64,
    _t: FtPixelType,
    _n: FtStr,
) -> FtStatus {
    FtStatus::Ok
}
unsafe extern "C" fn push(
    _c: *mut core::ffi::c_void,
    _d: *const core::ffi::c_void,
    _l: u64,
) -> FtStatus {
    FtStatus::Ok
}
unsafe extern "C" fn outcome(_c: *mut core::ffi::c_void, _k: FtOutcomeKind, _t: FtStr) -> FtStatus {
    FtStatus::Ok
}
unsafe extern "C" fn info(
    _c: *mut core::ffi::c_void,
    _i: *const FtStackInfo,
    _u: FtStr,
    _d: FtStr,
) -> FtStatus {
    FtStatus::Ok
}

unsafe extern "C" fn channel_lut(
    _c: *mut core::ffi::c_void,
    _i: u64,
    _data: *const u8,
    _len: u64,
) -> FtStatus {
    FtStatus::Ok
}

unsafe extern "C" fn finish_document(_c: *mut core::ffi::c_void) -> FtStatus {
    FtStatus::Ok
}

/// Counts the calls a newer host would receive, so "skipped" can be told from
/// "called and ignored".
static CHANNEL_CALLS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

unsafe extern "C" fn channel(_c: *mut core::ffi::c_void, _i: u64, _n: FtStr, _r: u32) -> FtStatus {
    CHANNEL_CALLS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    FtStatus::Ok
}

/// What `set_channel_name` was handed, in order.
static NAMES: std::sync::Mutex<Vec<(u64, String)>> = std::sync::Mutex::new(Vec::new());

unsafe extern "C" fn channel_name(_c: *mut core::ffi::c_void, i: u64, n: FtStr) -> FtStatus {
    NAMES
        .lock()
        .unwrap()
        .push((i, n.as_str().unwrap_or("?").to_string()));
    FtStatus::Ok
}

/// A chart as `begin_plot` received it: title, x label, y label, x start,
/// x step, and the raw `FtSelectionKind`.
type BegunPlot = (String, String, String, f64, f64, u32);

/// A curve as `push_series` received it: label, values, and the raw colour.
type PushedSeries = (String, Vec<f32>, u32);

/// What the plot callbacks were handed, so a marshalled chart can be read back
/// rather than merely counted.
static PLOT: std::sync::Mutex<Option<BegunPlot>> = std::sync::Mutex::new(None);
static SERIES: std::sync::Mutex<Vec<PushedSeries>> = std::sync::Mutex::new(Vec::new());
static LAST_KIND: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(u32::MAX);

/// Held for the length of any test that reads those three back.
///
/// The recording callbacks are statics because a C function pointer has no
/// closure to carry state in, so tests that use them share one set of globals
/// and `cargo test` runs them on several threads at once. Without this, two
/// plot tests interleave and each reads the other's chart — a flake that
/// looks like a marshalling bug.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Take it without caring whether an earlier failure poisoned it: a poisoned
/// lock here would replace a real assertion failure with a confusing one.
fn alone() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

unsafe extern "C" fn begin_plot(
    _c: *mut core::ffi::c_void,
    title: FtStr,
    x_label: FtStr,
    y_label: FtStr,
    x_start: f64,
    x_step: f64,
    wants: FtSelectionKind,
) -> FtStatus {
    *PLOT.lock().unwrap() = Some((
        title.as_str().unwrap_or("").into(),
        x_label.as_str().unwrap_or("").into(),
        y_label.as_str().unwrap_or("").into(),
        x_start,
        x_step,
        wants.0,
    ));
    SERIES.lock().unwrap().clear();
    FtStatus::Ok
}

unsafe extern "C" fn push_series(
    _c: *mut core::ffi::c_void,
    label: FtStr,
    values: *const f32,
    len: u64,
    color: u32,
) -> FtStatus {
    let v = if len == 0 {
        Vec::new()
    } else {
        core::slice::from_raw_parts(values, len as usize).to_vec()
    };
    SERIES
        .lock()
        .unwrap()
        .push((label.as_str().unwrap_or("").into(), v, color));
    FtStatus::Ok
}

/// An animation as `set_animation` received it: fps, output, path, the raw
/// floats, the pose count and the stride.
type SetAnimation = (f32, u32, String, Vec<f32>, u64, u64);

static ANIMATION: std::sync::Mutex<Option<SetAnimation>> = std::sync::Mutex::new(None);

unsafe extern "C" fn set_animation(
    _c: *mut core::ffi::c_void,
    fps: f32,
    output: u32,
    path: FtStr,
    poses: *const f32,
    pose_count: u64,
    floats_per_pose: u64,
) -> FtStatus {
    let n = (pose_count * floats_per_pose) as usize;
    let v = if n == 0 {
        Vec::new()
    } else {
        core::slice::from_raw_parts(poses, n).to_vec()
    };
    *ANIMATION.lock().unwrap() = Some((
        fps,
        output,
        path.as_str().unwrap_or("?").into(),
        v,
        pose_count,
        floats_per_pose,
    ));
    FtStatus::Ok
}

/// A table as the table callbacks received it: its title, each column's
/// name, unit and values, and whether it was ended.
#[derive(Debug, Default, PartialEq)]
struct RecordedTable {
    title: String,
    columns: Vec<crate::api::Column>,
    ended: bool,
    /// Calls that carried a column, to tell a column a call from a cell a
    /// call.
    calls: usize,
}

static TABLE: std::sync::Mutex<Option<RecordedTable>> = std::sync::Mutex::new(None);

unsafe extern "C" fn begin_table(_c: *mut core::ffi::c_void, title: FtStr) -> FtStatus {
    *TABLE.lock().unwrap() = Some(RecordedTable {
        title: title.as_str().unwrap_or("?").into(),
        ..RecordedTable::default()
    });
    FtStatus::Ok
}

/// Keep one column of the table begun, as `push_column_*` received it.
fn record_column(name: FtStr, unit: FtStr, data: ColumnData) -> FtStatus {
    let mut table = TABLE.lock().unwrap();
    let Some(t) = table.as_mut().filter(|t| !t.ended) else {
        return FtStatus::BadArgument;
    };
    t.calls += 1;
    // SAFETY: the plugin's strings, valid for the call that carries them.
    let (name, unit) = unsafe { (name.as_str(), unit.as_str()) };
    t.columns.push(crate::api::Column {
        name: name.unwrap_or("?").into(),
        unit: unit.unwrap_or("?").into(),
        data,
    });
    FtStatus::Ok
}

/// `len` values at `values`, read as a host would: none, and the pointer
/// untouched, when there are none.
unsafe fn values_at<T: Copy>(values: *const T, len: u64) -> Vec<T> {
    if len == 0 {
        Vec::new()
    } else {
        core::slice::from_raw_parts(values, len as usize).to_vec()
    }
}

unsafe extern "C" fn push_column_f64(
    _c: *mut core::ffi::c_void,
    name: FtStr,
    unit: FtStr,
    values: *const f64,
    len: u64,
) -> FtStatus {
    record_column(name, unit, ColumnData::F64(values_at(values, len)))
}

unsafe extern "C" fn push_column_i64(
    _c: *mut core::ffi::c_void,
    name: FtStr,
    unit: FtStr,
    values: *const i64,
    len: u64,
) -> FtStatus {
    record_column(name, unit, ColumnData::I64(values_at(values, len)))
}

unsafe extern "C" fn push_column_str(
    _c: *mut core::ffi::c_void,
    name: FtStr,
    unit: FtStr,
    values: *const FtStr,
    len: u64,
) -> FtStatus {
    let cells = values_at(values, len)
        .iter()
        .map(|c| c.as_str().unwrap_or("?").to_string())
        .collect();
    record_column(name, unit, ColumnData::Str(cells))
}

unsafe extern "C" fn end_table(_c: *mut core::ffi::c_void) -> FtStatus {
    match TABLE.lock().unwrap().as_mut() {
        Some(t) => {
            t.ended = true;
            FtStatus::Ok
        }
        None => FtStatus::BadArgument,
    }
}

unsafe extern "C" fn recording_outcome(
    _c: *mut core::ffi::c_void,
    k: FtOutcomeKind,
    _t: FtStr,
) -> FtStatus {
    LAST_KIND.store(k.0, core::sync::atomic::Ordering::Relaxed);
    FtStatus::Ok
}

/// A sink declaring `size` bytes, whatever this build's `FtSink` really is.
fn sink(size: usize) -> FtSink {
    FtSink {
        struct_size: size as u32,
        _pad: 0,
        ctx: core::ptr::null_mut(),
        begin_image: begin,
        push_plane: push,
        set_outcome: outcome,
        set_info: info,
        set_channel: channel,
        begin_plot,
        push_series,
        set_channel_name: channel_name,
        set_animation,
        set_channel_lut: channel_lut,
        finish_document,
        begin_table,
        push_column_f64,
        push_column_i64,
        push_column_str,
        end_table,
    }
}

/// The same, with a `set_outcome` that remembers what it was told.
fn recording_sink(size: usize) -> FtSink {
    FtSink {
        set_outcome: recording_outcome,
        ..sink(size)
    }
}

/// Counts what an importer's progress callback received.
static PROGRESS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

unsafe extern "C" fn host_progress(_c: *mut core::ffi::c_void, _f: f32) -> u32 {
    PROGRESS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    1
}

unsafe extern "C" fn host_log(_c: *mut core::ffi::c_void, _m: FtStr) {}

unsafe extern "C" fn host_image_info(_c: *mut core::ffi::c_void, _o: *mut FtImageInfo) -> FtStatus {
    FtStatus::Unsupported
}
unsafe extern "C" fn host_view(_c: *mut core::ffi::c_void, _o: *mut FtViewParams) -> FtStatus {
    FtStatus::Unsupported
}
unsafe extern "C" fn host_channel(
    _c: *mut core::ffi::c_void,
    _i: u64,
    _o: *mut FtChannelView,
) -> FtStatus {
    FtStatus::Unsupported
}
unsafe extern "C" fn host_str(_c: *mut core::ffi::c_void) -> FtStr {
    FtStr::EMPTY
}
unsafe extern "C" fn host_read_f32(
    _c: *mut core::ffi::c_void,
    _a: u64,
    _b: u64,
    _d: u64,
    _o: *mut f32,
    _n: u64,
) -> FtStatus {
    FtStatus::Unsupported
}
unsafe extern "C" fn host_read_u16(
    _c: *mut core::ffi::c_void,
    _a: u64,
    _b: u64,
    _d: u64,
    _o: *mut u16,
    _n: u64,
) -> FtStatus {
    FtStatus::Unsupported
}
unsafe extern "C" fn host_read_native(
    _c: *mut core::ffi::c_void,
    _a: u64,
    _b: u64,
    _d: u64,
    _o: *mut core::ffi::c_void,
    _n: u64,
) -> FtStatus {
    FtStatus::Unsupported
}
unsafe extern "C" fn host_read_f64(
    _c: *mut core::ffi::c_void,
    _a: u64,
    _b: u64,
    _d: u64,
    _o: *mut f64,
    _n: u64,
) -> FtStatus {
    FtStatus::Unsupported
}
unsafe extern "C" fn host_check_plane(
    _c: *mut core::ffi::c_void,
    _a: u64,
    _b: u64,
    _d: u64,
) -> FtStatus {
    FtStatus::Unsupported
}
unsafe extern "C" fn host_vertices(
    _c: *mut core::ffi::c_void,
    _i: u64,
    _o: *mut i32,
    _n: u64,
) -> FtStatus {
    FtStatus::OutOfRange
}
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn host_region_native(
    _c: *mut core::ffi::c_void,
    _a: u64,
    _b: u64,
    _d: u64,
    _x: u32,
    _y: u32,
    _w: u32,
    _h: u32,
    _o: *mut core::ffi::c_void,
    _n: u64,
) -> FtStatus {
    FtStatus::Unsupported
}
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn host_region_f32(
    _c: *mut core::ffi::c_void,
    _a: u64,
    _b: u64,
    _d: u64,
    _x: u32,
    _y: u32,
    _w: u32,
    _h: u32,
    _o: *mut f32,
    _n: u64,
) -> FtStatus {
    FtStatus::Unsupported
}
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn host_region_f64(
    _c: *mut core::ffi::c_void,
    _a: u64,
    _b: u64,
    _d: u64,
    _x: u32,
    _y: u32,
    _w: u32,
    _h: u32,
    _o: *mut f64,
    _n: u64,
) -> FtStatus {
    FtStatus::Unsupported
}
unsafe extern "C" fn host_count(_c: *mut core::ffi::c_void) -> u64 {
    0
}
unsafe extern "C" fn host_roi(_c: *mut core::ffi::c_void, _i: u64, _o: *mut FtRoi) -> FtStatus {
    FtStatus::OutOfRange
}
unsafe extern "C" fn host_param_value(
    _c: *mut core::ffi::c_void,
    _i: u64,
    _o: *mut crate::abi::FtValue,
) -> FtStatus {
    FtStatus::OutOfRange
}

/// A host table declaring `size` bytes, whatever this build's `FtHost` is.
fn host_table(size: usize) -> FtHost {
    FtHost {
        struct_size: size as u32,
        _pad: 0,
        ctx: core::ptr::null_mut(),
        image_info: host_image_info,
        view_params: host_view,
        channel_view: host_channel,
        stack_name: host_str,
        stack_path: host_str,
        read_plane_f32: host_read_f32,
        read_plane_u16: host_read_u16,
        progress: host_progress,
        log: host_log,
        stack_info: no_stack_info_fixture,
        stack_string: no_stack_string_fixture,
        selection_count: host_count,
        selection_roi: host_roi,
        param_count: host_count,
        param_value: host_param_value,
        channel_lut: host_no_lut,
        animating: host_not_animating,
        read_plane_native: host_read_native,
        read_plane_f64: host_read_f64,
        check_plane: host_check_plane,
        selection_vertices: host_vertices,
        read_region_native: host_region_native,
        read_region_f32: host_region_f32,
        read_region_f64: host_region_f64,
    }
}

unsafe extern "C" fn host_not_animating(_c: *mut core::ffi::c_void) -> u32 {
    0
}

unsafe extern "C" fn host_no_lut(
    _c: *mut core::ffi::c_void,
    _i: u64,
    _o: *mut u8,
    _n: u64,
) -> FtStatus {
    FtStatus::OutOfRange
}

unsafe extern "C" fn no_stack_info_fixture(
    _c: *mut core::ffi::c_void,
    _o: *mut FtStackInfo,
) -> FtStatus {
    FtStatus::Unsupported
}
unsafe extern "C" fn no_stack_string_fixture(
    _c: *mut core::ffi::c_void,
    _w: u32,
    _i: u64,
) -> FtStr {
    FtStr::EMPTY
}

/// The smallest importer that reports progress and produces a result.
#[derive(Default)]
struct Tiny;

impl crate::api::Importer for Tiny {
    fn info(&self) -> crate::api::PluginInfo {
        crate::api::PluginInfo::new("dev.test.tiny", "Tiny")
    }

    fn file_types(&self) -> Vec<crate::api::FileType> {
        vec![crate::api::FileType::new("Tiny", &["tiny"])]
    }

    fn import(
        &mut self,
        _request: &ImportRequest,
        host: &mut dyn ImportHost,
    ) -> Result<crate::api::ImportResult, crate::api::PluginError> {
        host.progress(0.5);
        host.log("reading");
        Ok(crate::api::ImportResult {
            image: crate::api::ImageResult {
                width: 1,
                height: 1,
                channels: 1,
                slices: 1,
                frames: 1,
                pixel_type: PixelType::U8,
                planes: vec![PlaneData::U8(vec![7])],
                channel_colors: Vec::new(),
                metadata: None,
                name: "tiny".into(),
            },
            info: None,
        })
    }
}

/// A chart with every field filled in, so nothing that fails to cross can hide
/// behind a value that happens to be the default.
fn a_plot() -> crate::api::Plot {
    crate::api::Plot::new("Mean over time")
        .labels("Time (s)", "Mean value")
        .scale(2.5, 0.25)
        .wants(crate::api::SelectionKind::Regions)
        .push(crate::api::Series::new("Region 1", vec![1.0, 2.0, f32::NAN]).color([10, 20, 30]))
        .push(crate::api::Series::new("Region 2", vec![4.0, 5.0, 6.0]))
}

/// The reported failure: a host from before `set_channel` existed.
#[test]
fn a_host_older_than_this_plugin_still_gets_its_result() {
    let older = core::mem::offset_of!(FtSink, set_info);
    assert!(
        older >= FtSink::CORE && older < core::mem::size_of::<FtSink>(),
        "the fixture must be smaller than today's sink but still a valid one"
    );
    let s = sink(older);
    crate::last_error::set("");
    // SAFETY: every callback in the fixture is real; only the declared size is
    // smaller than this build's.
    let st = unsafe { write_outcome(&s, Outcome::Nothing) };
    assert_eq!(
        st,
        FtStatus::Ok,
        "an older host was refused: {:?}",
        unsafe { crate::last_error::get().as_str() }
    );
}

/// The optional callback must actually be skipped, not called into a table
/// that does not contain it.
#[test]
fn an_optional_callback_is_skipped_rather_than_called_past_the_end() {
    let img = crate::api::ImageResult {
        width: 2,
        height: 1,
        channels: 2,
        slices: 1,
        frames: 1,
        pixel_type: crate::api::PixelType::U8,
        planes: vec![
            crate::api::PlaneData::U8(vec![1, 2]),
            crate::api::PlaneData::U8(vec![3, 4]),
        ],
        channel_colors: vec![[255, 0, 255], [0, 255, 0]],
        metadata: None,
        name: "x".into(),
    };

    // A host that has the callback receives it.
    CHANNEL_CALLS.store(0, core::sync::atomic::Ordering::Relaxed);
    let full = sink(core::mem::size_of::<FtSink>());
    let st = unsafe { write_image(&full, img.clone(), None, FtOutcomeKind::NewDocument, "") };
    assert_eq!(st, FtStatus::Ok);
    assert_eq!(
        CHANNEL_CALLS.load(core::sync::atomic::Ordering::Relaxed),
        2,
        "a host that has set_channel should have been given both colours"
    );

    // A host that does not still gets the image, just without the colours.
    CHANNEL_CALLS.store(0, core::sync::atomic::Ordering::Relaxed);
    let old = sink(core::mem::offset_of!(FtSink, set_channel));
    let st = unsafe { write_image(&old, img, None, FtOutcomeKind::NewDocument, "") };
    assert_eq!(st, FtStatus::Ok, "an older host lost the whole image");
    assert_eq!(
        CHANNEL_CALLS.load(core::sync::atomic::Ordering::Relaxed),
        0,
        "set_channel was called on a host whose table does not contain it"
    );
}

/// There is still a floor. A table too small to receive a result at all is not
/// an old host, it is not a host.
#[test]
fn a_sink_below_the_core_is_refused_with_a_reason() {
    let s = sink(FtSink::CORE - 1);
    crate::last_error::set("");
    let st = unsafe { write_outcome(&s, Outcome::Nothing) };
    assert_eq!(st, FtStatus::BadArgument);
    let msg = unsafe { crate::last_error::get().as_str().unwrap_or("") }.to_string();
    assert!(
        msg.contains("too small"),
        "a refusal must say why, not just fail: {msg:?}"
    );
}

/// Every refusal in the run path has to leave something behind, or the host can
/// only report the status — which is what "failed (BadArgument)" was.
#[test]
fn no_refusal_in_the_run_path_is_silent() {
    let s = sink(FtSink::CORE - 1);
    crate::last_error::set("");
    unsafe { write_outcome(&s, Outcome::Nothing) };
    assert!(
        !unsafe { crate::last_error::get().as_str().unwrap_or("") }.is_empty(),
        "write_outcome refused without saying why"
    );
}

// ------------------------------------------------------- registrar skew

/// Counts what a newer host would receive, so "skipped" can be told from
/// "called and ignored" — the same distinction the sink tests above draw.
static EXPORTER_CALLS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
static EXPORTER_ID: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
// The two registrar tests reset and inspect the counters above. Cargo runs
// tests concurrently, so make that shared fixture exclusive rather than
// letting one test's legitimate callback look like another's ABI violation.
static EXPORTER_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

unsafe extern "C" fn add_plugin_stub(
    _c: *mut core::ffi::c_void,
    _d: *const FtPluginDesc,
) -> FtStatus {
    FtStatus::Ok
}
unsafe extern "C" fn add_importer_stub(
    _c: *mut core::ffi::c_void,
    _d: *const FtImporterDesc,
) -> FtStatus {
    FtStatus::Ok
}
unsafe extern "C" fn add_exporter_counting(
    _c: *mut core::ffi::c_void,
    d: *const FtExporterDesc,
) -> FtStatus {
    EXPORTER_CALLS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    if let Some(id) = (*d).id.as_str() {
        *EXPORTER_ID.lock().unwrap() = id.to_string();
    }
    FtStatus::Ok
}

/// A registrar declaring `size` bytes, whatever this build's really is.
fn registrar(size: usize) -> FtRegistrar {
    FtRegistrar {
        struct_size: size as u32,
        host_abi_minor: 0,
        ctx: core::ptr::null_mut(),
        plugin_abi_minor: 0,
        _pad: 0,
        add_plugin: add_plugin_stub,
        add_importer: add_importer_stub,
        add_exporter: add_exporter_counting,
    }
}

#[derive(Default)]
struct Csv;

impl Exporter for Csv {
    fn info(&self) -> crate::api::PluginInfo {
        crate::api::PluginInfo::new("dev.test.csv", "CSV")
    }
    fn file_types(&self) -> Vec<crate::api::FileType> {
        vec![crate::api::FileType::new("CSV", &["csv"])]
    }
    fn export(
        &mut self,
        _r: &ExportRequest,
        _h: &mut dyn crate::api::HostContext,
    ) -> Result<(), crate::api::PluginError> {
        Ok(())
    }
}

/// The direction the whole `registrar_of` dance exists for: a host from before
/// exporters existed must still load a library that carries one.
#[test]
fn a_host_without_add_exporter_installs_everything_else() {
    let _exclusive = EXPORTER_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let older = FtRegistrar::CORE;
    assert!(
        older < core::mem::size_of::<FtRegistrar>(),
        "the fixture must be smaller than today's registrar but still a valid one"
    );
    let mut host = registrar(older);
    EXPORTER_CALLS.store(0, core::sync::atomic::Ordering::Relaxed);

    // SAFETY: every callback in the fixture is real; only the declared size is
    // smaller than this build's.
    let mut copy = unsafe { registrar_of(&mut host) }.expect("an older host must be accepted");
    assert_eq!(
        register_exporter::<Csv>(&mut copy),
        FtStatus::Ok,
        "an exporter with nowhere to go must not fail the whole library"
    );
    assert_eq!(
        EXPORTER_CALLS.load(core::sync::atomic::Ordering::Relaxed),
        0,
        "add_exporter was called on a host whose table does not contain it"
    );
    // And the host still learns what this plugin knows about, which is the one
    // thing written back through the pointer rather than into the copy.
    assert_eq!(host.plugin_abi_minor, crate::abi::ABI_MINOR);
}

/// The other direction: a host that does have the field is given the exporter,
/// descriptor and all.
#[test]
fn a_host_with_add_exporter_receives_it() {
    let _exclusive = EXPORTER_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut host = registrar(core::mem::size_of::<FtRegistrar>());
    EXPORTER_CALLS.store(0, core::sync::atomic::Ordering::Relaxed);
    EXPORTER_ID.lock().unwrap().clear();

    // SAFETY: as above; this fixture declares its true size.
    let mut copy = unsafe { registrar_of(&mut host) }.expect("a current host must be accepted");
    assert_eq!(register_exporter::<Csv>(&mut copy), FtStatus::Ok);
    assert_eq!(
        EXPORTER_CALLS.load(core::sync::atomic::Ordering::Relaxed),
        1
    );
    assert_eq!(*EXPORTER_ID.lock().unwrap(), "dev.test.csv");
}

/// There is still a floor, as there is for the sink.
#[test]
fn a_registrar_below_the_core_is_refused_with_a_reason() {
    let mut host = registrar(FtRegistrar::CORE - 1);
    crate::last_error::set("");
    // SAFETY: the fixture is a real registrar; only its declared size lies.
    // `expect_err` would need the registrar to be `Debug`, and a table of raw
    // function pointers has nothing worth printing.
    let Err(st) = (unsafe { registrar_of(&mut host) }) else {
        panic!("a table this small is not a host");
    };
    assert_eq!(st, FtStatus::BadArgument);
    let msg = unsafe { crate::last_error::get().as_str().unwrap_or("") }.to_string();
    assert!(
        msg.contains("too small"),
        "a refusal must say why, not just fail: {msg:?}"
    );
}

// --------------------------------------------------------------------- plots

/// Every field of a chart reaches the host, including the ones a default would
/// hide: the x scale, the tool it asks for, and a series with no colour.
#[test]
fn a_plot_crosses_field_for_field() {
    let _alone = alone();
    let s = recording_sink(core::mem::size_of::<FtSink>());
    // SAFETY: every callback in the fixture is real, and the declared size is
    // this build's own.
    let st = unsafe { write_outcome(&s, Outcome::Plot(Box::new(a_plot()))) };
    assert_eq!(st, FtStatus::Ok, "{:?}", unsafe {
        crate::last_error::get().as_str()
    });

    let got = PLOT
        .lock()
        .unwrap()
        .clone()
        .expect("begin_plot was not called");
    assert_eq!(got.0, "Mean over time");
    assert_eq!(got.1, "Time (s)");
    assert_eq!(got.2, "Mean value");
    // The x axis is the chart's whole calibration; a dropped one silently
    // relabels every point on it.
    assert_eq!(got.3, 2.5);
    assert_eq!(got.4, 0.25);
    assert_eq!(
        got.5,
        FtSelectionKind::Regions.0,
        "the tool request did not cross, so the host would never call again"
    );

    let series = SERIES.lock().unwrap().clone();
    assert_eq!(series.len(), 2);
    assert_eq!(series[0].0, "Region 1");
    assert_eq!(series[0].1[..2], [1.0, 2.0]);
    // A gap is a value, and has to stay one.
    assert!(series[0].1[2].is_nan(), "the gap did not cross");
    assert_eq!(series[0].2, 0x000A_141E, "the colour did not cross");
    assert_eq!(series[1].0, "Region 2");
    assert_eq!(series[1].1, vec![4.0, 5.0, 6.0]);
    // No colour is not black. Black is a colour a plugin may choose.
    assert_eq!(series[1].2, FT_COLOR_NONE);

    assert_eq!(
        LAST_KIND.load(core::sync::atomic::Ordering::Relaxed),
        FtOutcomeKind::Plot.0,
        "the chart was pushed but never finished"
    );
}

/// A series with no points still crosses, and its pointer is never read.
#[test]
fn an_empty_series_crosses_without_its_pointer_being_read() {
    let _alone = alone();
    let s = sink(core::mem::size_of::<FtSink>());
    let plot =
        crate::api::Plot::new("Nothing").push(crate::api::Series::new("Empty region", Vec::new()));
    // SAFETY: as above.
    let st = unsafe { write_outcome(&s, Outcome::Plot(Box::new(plot))) };
    assert_eq!(st, FtStatus::Ok);
    let series = SERIES.lock().unwrap().clone();
    assert_eq!(series.len(), 1);
    assert!(series[0].1.is_empty());
}

/// A host from before plots says so, rather than reporting a success that
/// nothing came of.
///
/// The alternative — pushing into a table that stops short of `begin_plot` —
/// is a call through whatever happens to sit past the end of the host's
/// allocation.
#[test]
fn a_host_too_old_for_plots_refuses_with_a_reason() {
    let _alone = alone();
    let older = core::mem::offset_of!(FtSink, begin_plot);
    assert!(
        older >= FtSink::CORE && older < core::mem::size_of::<FtSink>(),
        "the fixture must be a real minor-1 sink"
    );
    let s = sink(older);
    crate::last_error::set("");
    // SAFETY: the callbacks are real; only the declared size is older.
    let st = unsafe { write_outcome(&s, Outcome::Plot(Box::new(a_plot()))) };
    assert_eq!(st, FtStatus::Unsupported);
    let msg = unsafe { crate::last_error::get().as_str().unwrap_or("").to_string() };
    assert!(msg.contains("too old"), "unhelpful: {msg}");
    assert!(
        msg.contains("1.2"),
        "the message must name the version: {msg}"
    );
}

/// And that same older host still gets everything it can take.
#[test]
fn a_host_too_old_for_plots_still_gets_its_other_results() {
    let _alone = alone();
    let s = recording_sink(core::mem::offset_of!(FtSink, begin_plot));
    // SAFETY: as above.
    let st = unsafe { write_outcome(&s, Outcome::Message("still fine".into())) };
    assert_eq!(st, FtStatus::Ok);
    assert_eq!(
        LAST_KIND.load(core::sync::atomic::Ordering::Relaxed),
        FtOutcomeKind::Message.0
    );
}

// ------------------------------------------------------ holding a short sink

/// A heap block of exactly `size` bytes, aligned as a `T`.
///
/// The point of the fixture is that the allocation *ends* where the host says
/// its table ends, so a copy that took `size_of::<T>()` bytes would run off a
/// real allocation rather than into slack. That rules out a `Vec<u8>`, which
/// has alignment 1 — every one of these is read through `declared_size`, which
/// loads a `u32` — and it rules out over-allocating to get the alignment,
/// which would put the slack back.
struct Exactly<T> {
    ptr: *mut u8,
    layout: std::alloc::Layout,
    _t: core::marker::PhantomData<T>,
}

impl<T: Copy> Exactly<T> {
    /// The first `size` bytes of `value`, in an allocation that size.
    fn holding(value: &T, size: usize) -> Self {
        assert!(size <= core::mem::size_of::<T>());
        let layout =
            std::alloc::Layout::from_size_align(size, core::mem::align_of::<T>()).expect("layout");
        // SAFETY: a non-zero size, and the alignment comes from `T` itself.
        let ptr = unsafe { std::alloc::alloc(layout) };
        assert!(!ptr.is_null(), "the fixture could not be allocated");
        // SAFETY: `value` is a whole `T` and `size` is at most its size, so
        // this copies a prefix of it into a block that large.
        unsafe {
            core::ptr::copy_nonoverlapping((value as *const T).cast::<u8>(), ptr, size);
        }
        Exactly {
            ptr,
            layout,
            _t: core::marker::PhantomData,
        }
    }

    fn as_ptr(&self) -> *const T {
        self.ptr.cast()
    }
}

impl<T> Drop for Exactly<T> {
    fn drop(&mut self) {
        // SAFETY: the pointer and layout are the ones `holding` allocated with.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) }
    }
}

/// A sink the host allocated to its own, smaller layout is copied, not
/// referenced.
///
/// `&*sink` over a shorter allocation is undefined behaviour the moment the
/// reference exists — before any field is read, and so before any `covers`
/// check could rescue it. The fixture is allocated to exactly the declared
/// size, so a copy that took `size_of::<FtSink>()` bytes would run off the end
/// of it. Without a sanitiser the over-read is silent, so this case earns its
/// keep under `cargo miri test`; what it checks unconditionally is the
/// behaviour that over-read was in aid of.
#[test]
fn a_shorter_sink_is_copied_within_what_the_host_allocated() {
    let _alone = alone();
    let declared = core::mem::offset_of!(FtSink, begin_plot);
    let short = Exactly::holding(&sink(declared), declared);

    // SAFETY: the block holds a well-formed prefix of an `FtSink` whose own
    // `struct_size` says how much of one — which is the whole contract.
    let copied = unsafe { sink_of(short.as_ptr()) }.expect("a minor-1 sink");

    // The host's declared size survives, so every `ft_covers!` on the copy
    // still asks about the host rather than about this plugin.
    assert_eq!(copied.struct_size as usize, declared);
    // SAFETY: `copied` is a fully initialised local.
    assert!(!unsafe { crate::abi::ft_covers!(&copied as *const FtSink, FtSink, begin_plot) });
    // SAFETY: as above.
    assert!(unsafe { crate::abi::ft_covers!(&copied as *const FtSink, FtSink, set_channel) });

    // And it is usable: stubbing the tail did not disturb the real callbacks.
    crate::last_error::set("");
    // SAFETY: `copied` is a valid sink for the duration of the call.
    assert_eq!(
        unsafe { write_outcome(&copied, Outcome::Nothing) },
        FtStatus::Ok
    );
}

/// A sink that cannot even carry the core is refused rather than copied.
#[test]
fn a_sink_smaller_than_the_core_is_refused() {
    let small = sink(FtSink::CORE - 1);
    // SAFETY: the pointer is to a real, full-size allocation; only the
    // declared size is too small, which is the case under test.
    let r = unsafe { sink_of(&small as *const FtSink) };
    assert_eq!(r.err(), Some(FtStatus::BadArgument));

    // SAFETY: `sink_of` checks for null before reading anything.
    let r = unsafe { sink_of(core::ptr::null()) };
    assert_eq!(r.err(), Some(FtStatus::BadArgument));
}

// ------------------------------------------------------- holding a short host

/// The host's table gets the same treatment as its sink.
///
/// It is the table that grew this time, so an already-released host allocates
/// two pointers fewer than this plugin's `FtHost` has.
#[test]
fn a_shorter_host_is_copied_within_what_the_host_allocated() {
    let declared = core::mem::offset_of!(FtHost, selection_count);
    assert!(
        declared >= FtHost::CORE && declared < core::mem::size_of::<FtHost>(),
        "the fixture must be a real minor-1 host"
    );
    let short = Exactly::holding(&host_table(declared), declared);

    // SAFETY: the block holds a well-formed prefix of an `FtHost`, sized by
    // its own `struct_size`.
    let copied = unsafe { crate::host::host_of(short.as_ptr()) }.expect("a minor-1 host");

    assert_eq!(copied.struct_size as usize, declared);
    // SAFETY: `copied` is a fully initialised local.
    assert!(!unsafe { crate::abi::ft_covers!(&copied as *const FtHost, FtHost, selection_count) });
    // SAFETY: as above. The real callbacks below `CORE` came across intact.
    assert_eq!(unsafe { (copied.progress)(copied.ctx, 0.5) }, 1);
}

/// And an importer runs against one, which is the path that read it whole.
///
/// `import_shim` used to copy the host's table by value with no size check at
/// all — a full `size_of::<FtHost>()` load out of whatever the host allocated.
/// That was byte-exact while the table had not grown, and a read past the end
/// of every shipped host's table the moment it did.
#[test]
fn an_importer_runs_against_a_host_from_an_older_minor() {
    let _alone = alone();
    let declared = core::mem::offset_of!(FtHost, selection_count);
    let short = Exactly::holding(&host_table(declared), declared);
    let s = recording_sink(core::mem::size_of::<FtSink>());

    PROGRESS.store(0, core::sync::atomic::Ordering::Relaxed);
    // SAFETY: a well-formed minor-1 host table and this build's own sink.
    let st = unsafe {
        import_shim::<Tiny>(
            FtStr::from_str("x.tiny"),
            core::ptr::null(),
            0,
            short.as_ptr(),
            &s as *const FtSink,
        )
    };
    assert_eq!(st, FtStatus::Ok, "{:?}", unsafe {
        crate::last_error::get().as_str()
    });
    // The callbacks it did have were reached, so the copy carried them.
    assert_eq!(PROGRESS.load(core::sync::atomic::Ordering::Relaxed), 1);
    assert_eq!(
        LAST_KIND.load(core::sync::atomic::Ordering::Relaxed),
        FtOutcomeKind::NewDocument.0
    );
}

/// A host too small to carry even the core leaves an importer without progress
/// or logging, rather than calling through pointers read past the end of it.
#[test]
fn an_importer_survives_a_host_that_is_not_one() {
    let _alone = alone();
    let s = recording_sink(core::mem::size_of::<FtSink>());
    let tiny = host_table(FtHost::CORE - 1);

    PROGRESS.store(0, core::sync::atomic::Ordering::Relaxed);
    // SAFETY: the pointer is to a real, full-size allocation; only the
    // declared size is too small, which is the case under test.
    let st = unsafe {
        import_shim::<Tiny>(
            FtStr::from_str("x.tiny"),
            core::ptr::null(),
            0,
            &tiny as *const FtHost,
            &s as *const FtSink,
        )
    };
    // The import still happens — an importer needs no host to read a file.
    assert_eq!(st, FtStatus::Ok);
    assert_eq!(
        PROGRESS.load(core::sync::atomic::Ordering::Relaxed),
        0,
        "progress must go nowhere rather than through a pointer that was never there"
    );
}

/// A host whose shape and view queries succeed, which `CHost::new` needs
/// before it gets as far as anything else. The table shared by the tests
/// above answers `Unsupported` to both, because those tests never build a
/// `CHost`.
unsafe extern "C" fn ok_image_info(
    _c: *mut core::ffi::c_void,
    o: *mut crate::abi::FtImageInfo,
) -> FtStatus {
    let mut filled = core::mem::zeroed::<crate::abi::FtImageInfo>();
    filled.width = 2;
    filled.height = 2;
    filled.samples_per_pixel = 1;
    filled.channels = 1;
    filled.slices = 1;
    filled.frames = 1;
    if crate::abi::write_prefix(o, filled) {
        FtStatus::Ok
    } else {
        FtStatus::BadArgument
    }
}

unsafe extern "C" fn ok_view(
    _c: *mut core::ffi::c_void,
    o: *mut crate::abi::FtViewParams,
) -> FtStatus {
    let filled = core::mem::zeroed::<crate::abi::FtViewParams>();
    if crate::abi::write_prefix(o, filled) {
        FtStatus::Ok
    } else {
        FtStatus::BadArgument
    }
}

/// The shared table, with those two answering properly.
fn answering_host(size: usize) -> FtHost {
    let mut t = host_table(size);
    t.image_info = ok_image_info;
    t.view_params = ok_view;
    t
}

/// A minor-2 host — one shipped before the dialog could be re-asked — must
/// not have its table read past the end when a plugin asks what the dialog
/// currently holds.
///
/// The whole path, not just `host_of`: `CHost::new` now reads the pending
/// values at construction, and the guard that stops it doing so on an older
/// host is the only thing between this and two calls through uninitialised
/// function pointers. Under Miri a missing stub in `host_of` fails at
/// `assume_init`, and a missing guard fails at the call — which is why this
/// test is worth more here than anywhere else.
#[test]
fn a_host_without_pending_params_is_not_read_past_its_end() {
    let declared = core::mem::offset_of!(FtHost, param_count);
    assert!(
        declared >= FtHost::CORE && declared < core::mem::size_of::<FtHost>(),
        "the fixture must be a real minor-2 host"
    );
    let short = Exactly::holding(&answering_host(declared), declared);

    // SAFETY: the block holds a well-formed prefix of an `FtHost`, sized by
    // its own `struct_size`.
    let h = unsafe { crate::host::CHost::new(short.as_ptr()) }.expect("a minor-2 host");
    assert!(
        fasttiff_plugin_api::HostContext::pending_params(&h).is_empty(),
        "a host that cannot be asked has nothing pending"
    );
}

/// And a host that *can* be asked is read, which is the other half: a guard
/// that refused everything would pass the test above and break the feature.
#[test]
fn a_host_with_pending_params_is_read() {
    unsafe extern "C" fn one(_c: *mut core::ffi::c_void) -> u64 {
        1
    }
    unsafe extern "C" fn value(
        _c: *mut core::ffi::c_void,
        index: u64,
        out: *mut crate::abi::FtValue,
    ) -> FtStatus {
        if index != 0 || out.is_null() {
            return FtStatus::OutOfRange;
        }
        let filled = crate::abi::FtValue {
            struct_size: 0,
            kind: crate::abi::FtParamKind::Choice,
            key: crate::abi::FtStr::from_str("method"),
            i: 4,
            f: 0.0,
            b: 0,
            _pad: 0,
            s: crate::abi::FtStr::EMPTY,
        };
        if crate::abi::write_prefix(out, filled) {
            FtStatus::Ok
        } else {
            FtStatus::BadArgument
        }
    }

    let mut table = answering_host(core::mem::size_of::<FtHost>());
    table.param_count = one;
    table.param_value = value;
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());

    // SAFETY: a complete, well-formed table of this build's own size.
    let h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
    assert_eq!(
        fasttiff_plugin_api::HostContext::pending_params(&h).choice("method", 0),
        4,
        "the chosen method did not cross"
    );
}

// ------------------------------------------------- what minor 4 carries across

/// A result's channel names cross, every entry in its place — an unnamed one
/// between two named ones included — so the host can rebuild the list exactly.
#[test]
fn channel_names_cross_with_their_gaps() {
    let _alone = alone();
    let img = crate::api::ImageResult {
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
        metadata: None,
        name: "x".into(),
    };
    let info = crate::api::StackInfo {
        channel_names: vec!["DAPI".into(), String::new(), "GFP".into()],
        ..Default::default()
    };

    NAMES.lock().unwrap().clear();
    let full = sink(core::mem::size_of::<FtSink>());
    // SAFETY: every callback in the fixture is real.
    let st = unsafe {
        write_image(
            &full,
            img.clone(),
            Some(&info),
            FtOutcomeKind::NewDocument,
            "",
        )
    };
    assert_eq!(st, FtStatus::Ok);
    assert_eq!(
        *NAMES.lock().unwrap(),
        vec![
            (0, "DAPI".to_string()),
            (1, String::new()),
            (2, "GFP".to_string())
        ]
    );

    // A host from before the callback gets the image and no names, rather
    // than a call through a pointer it never had.
    NAMES.lock().unwrap().clear();
    let older = sink(core::mem::offset_of!(FtSink, set_channel_name));
    // SAFETY: as above; only the declared size is smaller.
    let st = unsafe { write_image(&older, img, Some(&info), FtOutcomeKind::NewDocument, "") };
    assert_eq!(st, FtStatus::Ok, "an older host lost the whole image");
    assert!(NAMES.lock().unwrap().is_empty());
}

/// A filter's own metadata is what its names come from, so they go with the
/// outcome and not only with a direct `write_image`.
#[test]
fn a_filters_channel_names_go_with_its_outcome() {
    let _alone = alone();
    let img = crate::api::ImageResult {
        width: 1,
        height: 1,
        channels: 2,
        slices: 1,
        frames: 1,
        pixel_type: PixelType::U8,
        planes: vec![PlaneData::U8(vec![1]), PlaneData::U8(vec![2])],
        channel_colors: Vec::new(),
        metadata: Some(crate::api::StackInfo {
            channel_names: vec!["red".into(), "far red".into()],
            ..Default::default()
        }),
        name: "x".into(),
    };
    NAMES.lock().unwrap().clear();
    let s = sink(core::mem::size_of::<FtSink>());
    // SAFETY: every callback in the fixture is real.
    let st = unsafe { write_outcome(&s, Outcome::NewDocument(Box::new(img))) };
    assert_eq!(st, FtStatus::Ok);
    assert_eq!(
        *NAMES.lock().unwrap(),
        vec![(0, "red".to_string()), (1, "far red".to_string())]
    );
}

/// A host from before `channel_lut` must not have its table read past the
/// end, and leaves a plugin with no tables — what it always had.
#[test]
fn a_host_without_luts_is_not_read_past_its_end() {
    let declared = core::mem::offset_of!(FtHost, channel_lut);
    assert!(
        declared >= FtHost::CORE && declared < core::mem::size_of::<FtHost>(),
        "the fixture must be a real minor-3 host"
    );
    let short = Exactly::holding(&answering_host(declared), declared);
    // SAFETY: the block holds a well-formed prefix of an `FtHost`, sized by
    // its own `struct_size`.
    let h = unsafe { crate::host::CHost::new(short.as_ptr()) }.expect("a minor-3 host");
    assert!(fasttiff_plugin_api::HostContext::view(&h).luts.is_empty());
}

/// And a host that has them hands every one over, in order, byte for byte.
#[test]
fn a_host_with_luts_hands_them_over() {
    unsafe extern "C" fn two(
        _c: *mut core::ffi::c_void,
        index: u64,
        out: *mut u8,
        cap: u64,
    ) -> FtStatus {
        if index >= 2 {
            return FtStatus::OutOfRange;
        }
        if out.is_null() || cap < crate::abi::FT_LUT_BYTES {
            return FtStatus::BadArgument;
        }
        for i in 0..256usize {
            // Channel 0 a red ramp, channel 1 a green one.
            let rgb = if index == 0 {
                [i as u8, 0, 0]
            } else {
                [0, i as u8, 0]
            };
            core::ptr::copy_nonoverlapping(rgb.as_ptr(), out.add(i * 3), 3);
        }
        FtStatus::Ok
    }
    let mut table = answering_host(core::mem::size_of::<FtHost>());
    table.channel_lut = two;
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: a complete, well-formed table of this build's own size.
    let h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
    let luts = &fasttiff_plugin_api::HostContext::view(&h).luts;
    assert_eq!(luts.len(), 2);
    assert_eq!(luts[0][200], [200, 0, 0]);
    assert_eq!(luts[1][17], [0, 17, 0]);
}

/// The stack's channel names reach a plugin with an unnamed channel kept in
/// its place. This used to stop at the first empty name, so a file that named
/// only its second channel arrived with no names at all.
#[test]
fn a_stack_naming_only_its_second_channel_keeps_that_name() {
    unsafe extern "C" fn two_channels(
        _c: *mut core::ffi::c_void,
        o: *mut crate::abi::FtImageInfo,
    ) -> FtStatus {
        let mut filled = core::mem::zeroed::<crate::abi::FtImageInfo>();
        filled.width = 2;
        filled.height = 2;
        filled.samples_per_pixel = 1;
        filled.channels = 3;
        filled.slices = 1;
        filled.frames = 1;
        if crate::abi::write_prefix(o, filled) {
            FtStatus::Ok
        } else {
            FtStatus::BadArgument
        }
    }
    unsafe extern "C" fn names(_c: *mut core::ffi::c_void, which: u32, index: u64) -> FtStr {
        match (which, index) {
            (crate::abi::FT_STRING_CHANNEL_NAME, 1) => FtStr::from_str("GFP"),
            _ => FtStr::EMPTY,
        }
    }
    unsafe extern "C" fn info_ok(_c: *mut core::ffi::c_void, o: *mut FtStackInfo) -> FtStatus {
        let filled = core::mem::zeroed::<FtStackInfo>();
        if crate::abi::write_prefix(o, filled) {
            FtStatus::Ok
        } else {
            FtStatus::BadArgument
        }
    }
    let mut table = answering_host(core::mem::size_of::<FtHost>());
    table.image_info = two_channels;
    table.stack_string = names;
    table.stack_info = info_ok;
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: a complete, well-formed table of this build's own size.
    let h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
    // The third channel is unnamed too, and trailing gaps are not kept: the
    // host answers "unnamed" and "no such channel" the same way.
    assert_eq!(
        fasttiff_plugin_api::HostContext::stack_info(&h).channel_names,
        vec![String::new(), "GFP".to_string()]
    );
}

// ------------------------------------------------- what minor 5 carries across

/// A turn about y in four frames, saved: every field of an animation set to
/// something that is not its default, so one that fails to cross cannot hide.
fn an_animation() -> crate::api::Animation {
    crate::api::Animation::cycle(4, 25.0, |phase| {
        crate::api::Pose::rotation([0.0, 1.0, 0.0], phase)
    })
    .save_tiff("turn.tif")
}

#[test]
fn an_animation_crosses_pose_for_pose() {
    let _alone = alone();
    let s = recording_sink(core::mem::size_of::<FtSink>());
    *ANIMATION.lock().unwrap() = None;
    let a = an_animation();
    // SAFETY: every callback in the fixture is real, and the declared size is
    // this build's own.
    let st = unsafe { write_outcome(&s, Outcome::Animate(Box::new(a.clone()))) };
    assert_eq!(st, FtStatus::Ok, "{:?}", unsafe {
        crate::last_error::get().as_str()
    });
    let (fps, output, path, floats, count, stride) = ANIMATION
        .lock()
        .unwrap()
        .clone()
        .expect("set_animation was not called");
    assert_eq!(fps, 25.0);
    assert_eq!(output, FT_ANIMATION_SAVE_TIFF);
    assert_eq!(path, "turn.tif");
    assert_eq!(count, 4);
    assert_eq!(stride, FT_POSE_FLOATS);
    // Row-major, pose after pose: the layout the host is told to expect.
    let want: Vec<f32> = a
        .poses
        .iter()
        .flat_map(|p| p.rotation.iter().flatten().copied())
        .collect();
    assert_eq!(floats, want);
    assert_eq!(
        LAST_KIND.load(core::sync::atomic::Ordering::Relaxed),
        FtOutcomeKind::Animate.0,
        "the animation was declared but never finished"
    );
}

/// Playing is the other output, with no path.
#[test]
fn an_animation_to_play_says_so() {
    let _alone = alone();
    let s = recording_sink(core::mem::size_of::<FtSink>());
    let a = crate::api::Animation::new(vec![crate::api::Pose::IDENTITY], 30.0);
    // SAFETY: as above.
    let st = unsafe { write_outcome(&s, Outcome::Animate(Box::new(a))) };
    assert_eq!(st, FtStatus::Ok);
    let (_, output, path, _, count, _) = ANIMATION.lock().unwrap().clone().unwrap();
    assert_eq!(output, FT_ANIMATION_PLAY);
    assert_eq!(path, "");
    assert_eq!(count, 1);
}

/// A host from before animations says so, rather than reporting a success
/// nothing came of.
#[test]
fn a_host_too_old_for_animations_refuses_with_a_reason() {
    let _alone = alone();
    let older = core::mem::offset_of!(FtSink, set_animation);
    assert!(
        older >= FtSink::CORE && older < core::mem::size_of::<FtSink>(),
        "the fixture must be a real minor-4 sink"
    );
    let s = sink(older);
    crate::last_error::set("");
    // SAFETY: the callbacks are real; only the declared size is older.
    let st = unsafe { write_outcome(&s, Outcome::Animate(Box::new(an_animation()))) };
    assert_eq!(st, FtStatus::Unsupported);
    let msg = unsafe { crate::last_error::get().as_str().unwrap_or("").to_string() };
    assert!(
        msg.contains("too old") && msg.contains("1.5"),
        "unhelpful: {msg}"
    );
}

/// Stop on a host that could never have started anything is nothing, not an
/// outcome it does not know.
#[test]
fn stopping_on_a_host_without_animations_is_nothing() {
    let _alone = alone();
    let old = recording_sink(core::mem::offset_of!(FtSink, set_animation));
    // SAFETY: as above.
    assert_eq!(
        unsafe { write_outcome(&old, Outcome::StopAnimation) },
        FtStatus::Ok
    );
    assert_eq!(
        LAST_KIND.load(core::sync::atomic::Ordering::Relaxed),
        FtOutcomeKind::Nothing.0
    );
    let new = recording_sink(core::mem::size_of::<FtSink>());
    // SAFETY: as above.
    assert_eq!(
        unsafe { write_outcome(&new, Outcome::StopAnimation) },
        FtStatus::Ok
    );
    assert_eq!(
        LAST_KIND.load(core::sync::atomic::Ordering::Relaxed),
        FtOutcomeKind::StopAnimation.0
    );
}

/// A request for a region crosses as its kind, with the prompt as the text.
#[test]
fn a_request_for_a_region_carries_its_prompt() {
    let _alone = alone();
    let s = recording_sink(core::mem::size_of::<FtSink>());
    let prompt = "Drag a rectangle, then press Enter".to_string();
    // SAFETY: the callbacks are real.
    let st = unsafe { write_outcome(&s, Outcome::SelectRegion { prompt }) };
    assert_eq!(st, FtStatus::Ok);
    assert_eq!(
        LAST_KIND.load(core::sync::atomic::Ordering::Relaxed),
        FtOutcomeKind::SelectRegion.0
    );
}

/// A pose that is not a rotation is the plugin's mistake, and it hears about it
/// before anything crosses.
#[test]
fn an_animation_that_is_not_one_is_refused_before_it_crosses() {
    let _alone = alone();
    let s = recording_sink(core::mem::size_of::<FtSink>());
    *ANIMATION.lock().unwrap() = None;
    let skew = crate::api::Pose::from_matrix([[1.0, 0.4, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let a = crate::api::Animation::new(vec![skew], 30.0);
    crate::last_error::set("");
    // SAFETY: as above.
    let st = unsafe { write_outcome(&s, Outcome::Animate(Box::new(a))) };
    assert_ne!(st, FtStatus::Ok);
    assert!(
        ANIMATION.lock().unwrap().is_none(),
        "a bad animation crossed"
    );
    let msg = unsafe { crate::last_error::get().as_str().unwrap_or("").to_string() };
    assert!(msg.contains("not a rotation"), "{msg}");
}

/// A sink the host allocated to the minor-4 layout is copied, and its missing
/// `set_animation` stubbed rather than read from past the allocation.
#[test]
fn a_minor_4_sink_is_copied_within_what_the_host_allocated() {
    let _alone = alone();
    let declared = core::mem::offset_of!(FtSink, set_animation);
    let short = Exactly::holding(&sink(declared), declared);
    // SAFETY: the block holds a well-formed prefix of an `FtSink`.
    let copied = unsafe { sink_of(short.as_ptr()) }.expect("a minor-4 sink");
    assert_eq!(copied.struct_size as usize, declared);
    // SAFETY: `copied` is a fully initialised local.
    assert!(!unsafe { crate::abi::ft_covers!(&copied as *const FtSink, FtSink, set_animation) });
    // SAFETY: `copied` is a valid sink for the call.
    let st = unsafe { write_outcome(&copied, Outcome::Animate(Box::new(an_animation()))) };
    assert_eq!(st, FtStatus::Unsupported);
}

/// What the dialog sink was handed, kind by kind.
static DECL_KINDS: std::sync::Mutex<Vec<(String, u32)>> = std::sync::Mutex::new(Vec::new());

unsafe extern "C" fn record_decl(_c: *mut core::ffi::c_void, d: *const FtParamDecl) -> FtStatus {
    let d = &*d;
    DECL_KINDS
        .lock()
        .unwrap()
        .push((d.key.as_str().unwrap_or("?").into(), d.kind.0));
    FtStatus::Ok
}

#[test]
fn a_button_crosses_as_its_own_kind() {
    let _alone = alone();
    DECL_KINDS.lock().unwrap().clear();
    let sink = FtParamSink {
        struct_size: core::mem::size_of::<FtParamSink>() as u32,
        _pad: 0,
        ctx: core::ptr::null_mut(),
        push: record_decl,
    };
    let decls = vec![
        crate::api::ParamDecl::new("play", "Play", ParamKind::Action),
        crate::api::ParamDecl::new("note", "A note", ParamKind::Label),
    ];
    // SAFETY: the sink's callback is real and the declarations outlive the call.
    assert_eq!(unsafe { push_decls(&sink, &decls) }, FtStatus::Ok);
    assert_eq!(
        *DECL_KINDS.lock().unwrap(),
        vec![
            ("play".to_string(), FtParamKind::Action.0),
            ("note".to_string(), FtParamKind::Label.0)
        ]
    );
}

/// The press arrives as an ordinary `Bool` under the button's key, which a
/// plugin built before buttons existed reads like any other value it ignores.
#[test]
fn a_press_arrives_as_a_bool_under_the_buttons_key() {
    let v = FtValue {
        struct_size: core::mem::size_of::<FtValue>() as u32,
        kind: FtParamKind::Bool,
        key: FtStr::from_str("play"),
        i: 0,
        f: 0.0,
        b: 1,
        _pad: 0,
        s: FtStr::EMPTY,
    };
    // SAFETY: one valid value.
    let p = unsafe { values_from_c(&v, 1) }.expect("readable");
    assert!(p.pressed("play"));
}

/// A minor-4 host — one shipped before animations — must not have its table
/// read past the end when a plugin asks whether it is animating, and must
/// answer that it is not.
#[test]
fn a_host_without_animating_is_not_read_past_its_end() {
    let declared = core::mem::offset_of!(FtHost, animating);
    assert!(
        declared >= FtHost::CORE && declared < core::mem::size_of::<FtHost>(),
        "the fixture must be a real minor-4 host"
    );
    let short = Exactly::holding(&answering_host(declared), declared);
    // SAFETY: the block holds a well-formed prefix of an `FtHost`.
    let h = unsafe { crate::host::CHost::new(short.as_ptr()) }.expect("a minor-4 host");
    assert!(!fasttiff_plugin_api::HostContext::animating(&h));
}

#[test]
fn a_host_that_is_animating_says_so() {
    unsafe extern "C" fn yes(_c: *mut core::ffi::c_void) -> u32 {
        1
    }
    let mut table = answering_host(core::mem::size_of::<FtHost>());
    table.animating = yes;
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: a complete, well-formed table of this build's own size.
    let h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
    assert!(fasttiff_plugin_api::HostContext::animating(&h));
}

// ------------------------------------------------------- a streamed result

/// What the streaming fixtures saw, in the order they saw it.
static CALLS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

fn called(what: impl Into<String>) {
    CALLS.lock().unwrap().push(what.into());
}

unsafe extern "C" fn calls_begin(
    _c: *mut core::ffi::c_void,
    w: u32,
    h: u32,
    ch: u64,
    sl: u64,
    f: u64,
    _t: FtPixelType,
    n: FtStr,
) -> FtStatus {
    called(format!(
        "begin {w}x{h} {ch}x{sl}x{f} {}",
        n.as_str().unwrap_or("?")
    ));
    FtStatus::Ok
}
unsafe extern "C" fn calls_push(
    _c: *mut core::ffi::c_void,
    d: *const core::ffi::c_void,
    l: u64,
) -> FtStatus {
    let first = *(d as *const u16);
    called(format!("push {first} x{l}"));
    FtStatus::Ok
}
unsafe extern "C" fn calls_info(
    _c: *mut core::ffi::c_void,
    _i: *const FtStackInfo,
    u: FtStr,
    _d: FtStr,
) -> FtStatus {
    called(format!("info {}", u.as_str().unwrap_or("?")));
    FtStatus::Ok
}
unsafe extern "C" fn calls_channel_name(_c: *mut core::ffi::c_void, i: u64, n: FtStr) -> FtStatus {
    called(format!("name {i} {}", n.as_str().unwrap_or("?")));
    FtStatus::Ok
}
unsafe extern "C" fn calls_outcome(
    _c: *mut core::ffi::c_void,
    k: FtOutcomeKind,
    t: FtStr,
) -> FtStatus {
    called(format!("outcome {k:?} {}", t.as_str().unwrap_or("?")));
    FtStatus::Ok
}
unsafe extern "C" fn calls_progress(_c: *mut core::ffi::c_void, f: f32) -> u32 {
    called(format!("progress {f}"));
    1
}

/// Streams three frames, reporting progress between them, so the order of
/// what reaches the host shows whether a plane went over while the run was
/// still going or only once it had returned.
#[derive(Default)]
struct Streamer;

impl crate::api::Plugin for Streamer {
    fn info(&self) -> crate::api::PluginInfo {
        crate::api::PluginInfo::new("dev.test.streamer", "Streamer")
    }
    fn run(
        &mut self,
        host: &mut dyn crate::api::HostContext,
        _p: &Params,
    ) -> Result<Outcome, crate::api::PluginError> {
        let spec = crate::api::ImageSpec {
            width: 2,
            height: 2,
            channels: 1,
            slices: 1,
            frames: 3,
            pixel_type: PixelType::U16,
            channel_colors: Vec::new(),
            metadata: Some(crate::api::StackInfo {
                unit: Some("micron".into()),
                channel_names: vec!["only".into()],
                ..Default::default()
            }),
            name: "streamed".into(),
        };
        let mut out = crate::api::ImageStream::begin(host, spec)?;
        for t in 0..3u16 {
            host.progress(t as f32);
            out.push(host, PlaneRef::U16(&[t * 10; 4]))?;
        }
        // A description changed once the planes are out crosses too.
        out.describe(host, |s| {
            if let Some(m) = s.metadata.as_mut() {
                m.unit = Some("nm".into());
            }
        })?;
        out.finish(StreamTarget::SaveToFile {
            path: "out.tif".into(),
        })
    }
}

/// A streamed result reaches the host's sink one plane at a time *during* the
/// run — each push between two progress reports — declared first, metadata,
/// names and all, and finished as the kind its target names.
#[test]
fn a_streamed_result_crosses_plane_by_plane_while_the_run_goes() {
    let _alone = alone();
    CALLS.lock().unwrap().clear();
    let mut table = answering_host(core::mem::size_of::<FtHost>());
    table.progress = calls_progress;
    table.stack_string = no_stack_string_fixture;
    let host = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    let s = FtSink {
        begin_image: calls_begin,
        push_plane: calls_push,
        set_info: calls_info,
        set_channel_name: calls_channel_name,
        set_outcome: calls_outcome,
        ..sink(core::mem::size_of::<FtSink>())
    };
    // SAFETY: a complete host table and sink, every callback real.
    let st = unsafe { run_shim::<Streamer>(host.as_ptr(), core::ptr::null(), 0, &s) };
    assert_eq!(st, FtStatus::Ok);
    assert_eq!(
        *CALLS.lock().unwrap(),
        vec![
            "info micron",
            "begin 2x2 1x1x3 streamed",
            "name 0 only",
            "progress 0",
            "push 0 x4",
            "progress 1",
            "push 10 x4",
            "progress 2",
            "push 20 x4",
            "info nm",
            "name 0 only",
            "outcome SaveToFile out.tif",
        ]
    );
}

/// A host that refuses a plane stops the run there, with an error rather than
/// a result the host never got all of.
#[test]
fn a_refused_plane_ends_the_stream() {
    unsafe extern "C" fn refuse(
        _c: *mut core::ffi::c_void,
        _d: *const core::ffi::c_void,
        _l: u64,
    ) -> FtStatus {
        FtStatus::Error
    }
    let _alone = alone();
    CALLS.lock().unwrap().clear();
    let table = answering_host(core::mem::size_of::<FtHost>());
    let host = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    let s = FtSink {
        push_plane: refuse,
        set_outcome: calls_outcome,
        ..sink(core::mem::size_of::<FtSink>())
    };
    // SAFETY: as above.
    let st = unsafe { run_shim::<Streamer>(host.as_ptr(), core::ptr::null(), 0, &s) };
    assert_eq!(st, FtStatus::Error);
    assert!(
        CALLS
            .lock()
            .unwrap()
            .iter()
            .all(|c| !c.starts_with("outcome")),
        "a broken stream was finished anyway: {:?}",
        CALLS.lock().unwrap()
    );
}

/// Outside a run there is no sink, so nothing to stream to — and a plugin that
/// tries is told so rather than handed a dangling table.
#[test]
fn a_dialog_host_cannot_be_streamed_to() {
    let table = answering_host(core::mem::size_of::<FtHost>());
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: a complete, well-formed table of this build's own size.
    let mut h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
    use crate::api::HostContext;
    assert!(!h.streams_results());
    assert!(h.push_plane(PlaneRef::U8(&[0; 4])).is_err());
}

// ------------------------------------------- plane reads into the plugin's buffer

/// What a host's plane readers were handed, read back through `ctx`.
///
/// `Cell`s behind a shared reference rather than a `&mut`, because the test
/// looks at it between reads while the table still holds the pointer: under
/// Miri a unique borrow used in between would retire the one the callbacks
/// were given.
#[derive(Default)]
struct Handed {
    calls: core::cell::Cell<usize>,
    at: core::cell::Cell<usize>,
    cap: core::cell::Cell<u64>,
}

/// # Safety
/// `ctx` must be a live `Handed`, as `quiet_host` sets it.
unsafe fn handed(ctx: *mut core::ffi::c_void, out: usize, cap: u64) {
    // SAFETY: the caller's.
    let seen = unsafe { &*(ctx as *const Handed) };
    seen.calls.set(seen.calls.get() + 1);
    seen.at.set(out);
    seen.cap.set(cap);
}

/// A plane reader that says it read the plane and writes nothing at all:
/// whatever the buffer holds after the call is what the plugin's side left
/// in it.
unsafe extern "C" fn quiet_f32(
    ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
    out: *mut f32,
    cap: u64,
) -> FtStatus {
    // SAFETY: `quiet_host` points `ctx` at a live `Handed`.
    unsafe { handed(ctx, out as usize, cap) };
    FtStatus::Ok
}
unsafe extern "C" fn quiet_u16(
    ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
    out: *mut u16,
    cap: u64,
) -> FtStatus {
    // SAFETY: as above.
    unsafe { handed(ctx, out as usize, cap) };
    FtStatus::Ok
}

/// A current host of one 2x2 plane whose readers are the quiet ones above,
/// recording into `seen`.
fn quiet_host(seen: &Handed) -> FtHost {
    let mut t = answering_host(core::mem::size_of::<FtHost>());
    t.ctx = seen as *const Handed as *mut core::ffi::c_void;
    t.read_plane_f32 = quiet_f32;
    t.read_plane_u16 = quiet_u16;
    t
}

/// The bits every sample of a plugin's buffer starts with in these tests.
const AB: u32 = 0xABAB_ABAB;

/// The plugin's own buffer is what the host is given — its pointer, its
/// length — and nothing on the plugin's side of the boundary writes it
/// first: a host that writes nothing leaves 0xAB in every byte. That is what
/// makes a buffer reused from plane to plane cost no clearing, and it is what
/// the host's "never reads what `out` held" rests on from this side.
///
/// It failed while the reads took a `Vec` and ran `out.clear();
/// out.resize(n, 0)` before every call: the host was handed zeros.
#[test]
fn a_plane_read_hands_the_host_the_plugins_own_buffer_untouched() {
    use crate::api::{HostContext, HostContextExt, Plane};
    let seen = Handed::default();
    let table = quiet_host(&seen);
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: a complete, well-formed table of this build's own size, whose
    // `ctx` outlives the host.
    let mut h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
    let p = Plane::new(0, 0, 0);

    let mut f = vec![f32::from_bits(AB); 4];
    h.read_plane_f32_into(p, &mut f).expect("read");
    assert_eq!(seen.calls.get(), 1);
    assert_eq!((seen.at.get(), seen.cap.get()), (f.as_ptr() as usize, 4));
    assert!(f.iter().all(|v| v.to_bits() == AB), "{f:?}");

    // The `Vec` form, over a buffer already a plane long: the same buffer,
    // still as the plugin left it.
    h.read_plane_f32(p, &mut f).expect("read");
    assert_eq!(seen.calls.get(), 2);
    assert_eq!(seen.at.get(), f.as_ptr() as usize);
    assert!(f.iter().all(|v| v.to_bits() == AB), "{f:?}");

    let mut u = vec![AB as u16; 4];
    h.read_plane_u16_into(p, &mut u).expect("read");
    h.read_plane_u16(p, &mut u).expect("read");
    assert_eq!(seen.calls.get(), 4);
    assert_eq!((seen.at.get(), seen.cap.get()), (u.as_ptr() as usize, 4));
    assert!(u.iter().all(|&v| v == AB as u16), "{u:?}");
}

/// A slice that is not exactly one plane is refused before the host is
/// asked, so nothing is written to it. Shorter would be a short read; longer
/// would leave a tail that `Ok` claimed was read.
#[test]
fn a_slice_that_is_not_one_plane_is_refused_with_nothing_written() {
    use crate::api::{HostContext, Plane, PluginError};
    let seen = Handed::default();
    let table = quiet_host(&seen);
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: as above.
    let mut h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
    let p = Plane::new(0, 0, 0);

    for len in [0, 3, 5] {
        let mut f = vec![f32::from_bits(AB); len];
        let r = h.read_plane_f32_into(p, &mut f);
        assert!(matches!(r, Err(PluginError::Failed(_))), "{len}: {r:?}");
        assert!(f.iter().all(|v| v.to_bits() == AB));

        let mut u = vec![AB as u16; len];
        let r = h.read_plane_u16_into(p, &mut u);
        assert!(matches!(r, Err(PluginError::Failed(_))), "{len}: {r:?}");
        assert!(u.iter().all(|&v| v == AB as u16));
    }
    assert_eq!(
        seen.calls.get(),
        0,
        "the host was asked about a buffer it could not fill"
    );
}

// ------------------------------------------------- plane reads in their own type

/// A host for the native reads, behind `ctx`: the type it reports, what its
/// `read_plane_native` answers, and what each reader was handed.
struct Native {
    pixel_type: FtPixelType,
    /// What `read_plane_native` returns.
    answer: FtStatus,
    /// Whether `read_plane_native`, answering `Ok`, writes [`native_byte`]
    /// over every one of its `cap_bytes` bytes, as a host decoding into the
    /// buffer does. It writes nothing otherwise.
    writes: bool,
    /// What `read_plane_f64` returns, having written [`NATIVE_F64`] when it
    /// is `Ok`.
    f64_answer: FtStatus,
    /// What `check_plane` returns.
    check_answer: FtStatus,
    native_calls: core::cell::Cell<usize>,
    native_at: core::cell::Cell<usize>,
    native_cap: core::cell::Cell<u64>,
    f32_calls: core::cell::Cell<usize>,
    f32_at: core::cell::Cell<usize>,
    f64_calls: core::cell::Cell<usize>,
    f64_at: core::cell::Cell<usize>,
    f64_cap: core::cell::Cell<u64>,
    check_calls: core::cell::Cell<usize>,
    /// What the three region reads return; answering `Ok`, each writes the
    /// box of what the plane read of its kind writes.
    region_answer: FtStatus,
    region_calls: core::cell::Cell<usize>,
    region_at: core::cell::Cell<usize>,
    region_box: core::cell::Cell<(u32, u32, u32, u32)>,
    region_cap: core::cell::Cell<u64>,
}

impl Native {
    fn new(pixel_type: FtPixelType, answer: FtStatus) -> Self {
        Native {
            pixel_type,
            answer,
            writes: false,
            f64_answer: FtStatus::Ok,
            check_answer: FtStatus::Ok,
            native_calls: Default::default(),
            native_at: Default::default(),
            native_cap: Default::default(),
            f32_calls: Default::default(),
            f32_at: Default::default(),
            f64_calls: Default::default(),
            f64_at: Default::default(),
            f64_cap: Default::default(),
            check_calls: Default::default(),
            region_answer: FtStatus::Ok,
            region_calls: Default::default(),
            region_at: Default::default(),
            region_box: Default::default(),
            region_cap: Default::default(),
        }
    }

    /// Note a region read, and say whether to write it.
    fn region(&self, at: usize, b: (u32, u32, u32, u32), cap: u64) -> bool {
        self.region_calls.set(self.region_calls.get() + 1);
        self.region_at.set(at);
        self.region_box.set(b);
        self.region_cap.set(cap);
        self.region_answer == FtStatus::Ok
    }
}

/// The box `(x, y, w, h)` of a 2x2 plane, in reading order.
fn box_of<T: Copy>(plane: &[T], (x, y, w, h): (u32, u32, u32, u32)) -> Vec<T> {
    (y..y + h)
        .flat_map(|r| (x..x + w).map(move |c| plane[(r * 2 + c) as usize]))
        .collect()
}

/// Writes the box of [`NATIVE_F32`] when `Native::region_answer` is `Ok`,
/// through the pointer, sample by sample, as a host decoding a box does.
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn native_region_f32(
    ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    out: *mut f32,
    cap: u64,
) -> FtStatus {
    // SAFETY: as above.
    let seen = unsafe { native_of(ctx) };
    if !seen.region(out as usize, (x, y, w, h), cap) {
        return seen.region_answer;
    }
    let values = box_of(&NATIVE_F32, (x, y, w, h));
    if out.is_null() || cap < values.len() as u64 || !out.is_aligned() {
        return FtStatus::BadArgument;
    }
    for (i, v) in values.into_iter().enumerate() {
        // SAFETY: the plugin's buffer, checked non-null, aligned and holding
        // the box; writing through it is the point.
        unsafe { out.add(i).write(v) };
    }
    FtStatus::Ok
}

/// As [`native_region_f32`], for [`NATIVE_F64`].
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn native_region_f64(
    ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    out: *mut f64,
    cap: u64,
) -> FtStatus {
    // SAFETY: as above.
    let seen = unsafe { native_of(ctx) };
    if !seen.region(out as usize, (x, y, w, h), cap) {
        return seen.region_answer;
    }
    let values = box_of(&NATIVE_F64, (x, y, w, h));
    if out.is_null() || cap < values.len() as u64 || !out.is_aligned() {
        return FtStatus::BadArgument;
    }
    for (i, v) in values.into_iter().enumerate() {
        // SAFETY: as above.
        unsafe { out.add(i).write(v) };
    }
    FtStatus::Ok
}

/// Writes [`native_byte`] over every one of its `cap_bytes` bytes when
/// `Native::region_answer` is `Ok`.
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn native_region(
    ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    out: *mut core::ffi::c_void,
    cap_bytes: u64,
) -> FtStatus {
    // SAFETY: as above.
    let seen = unsafe { native_of(ctx) };
    if !seen.region(out as usize, (x, y, w, h), cap_bytes) {
        return seen.region_answer;
    }
    if out.is_null() {
        return FtStatus::BadArgument;
    }
    for i in 0..cap_bytes as usize {
        // SAFETY: the plugin's buffer, `cap_bytes` long under the contract.
        unsafe { out.cast::<u8>().add(i).write(native_byte(i)) };
    }
    FtStatus::Ok
}

/// Every type this build knows, as the host states it.
const ALL_TYPES: [FtPixelType; 7] = [
    FtPixelType::U8,
    FtPixelType::U16,
    FtPixelType::I16,
    FtPixelType::F32,
    FtPixelType::U32,
    FtPixelType::I32,
    FtPixelType::F64,
];

/// `ty` as the plugin's side names it.
fn api_type(ty: FtPixelType) -> crate::api::PixelType {
    use crate::api::PixelType;
    match ty {
        FtPixelType::U8 => PixelType::U8,
        FtPixelType::U16 => PixelType::U16,
        FtPixelType::I16 => PixelType::I16,
        FtPixelType::F32 => PixelType::F32,
        FtPixelType::U32 => PixelType::U32,
        FtPixelType::I32 => PixelType::I32,
        FtPixelType::F64 => PixelType::F64,
        other => panic!("not a type of this build: {other:?}"),
    }
}

/// The plane the `f64` reader writes: values `f32` cannot hold — 2^24 + 1,
/// the ends of the 32-bit integer ranges — and `NaN`, with a payload a copy
/// keeps and a narrowing does not.
const NATIVE_F64: [f64; 4] = [
    16_777_217.0,
    -2_147_483_648.0,
    4_294_967_295.0,
    f64::from_bits(0x7ff8_0000_dead_beef),
];

/// Writes [`NATIVE_F64`] when `Native::f64_answer` is `Ok`, as a host
/// decoding a plane does, and says what it says.
unsafe extern "C" fn native_f64(
    ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
    out: *mut f64,
    cap: u64,
) -> FtStatus {
    // SAFETY: as above.
    let seen = unsafe { native_of(ctx) };
    seen.f64_calls.set(seen.f64_calls.get() + 1);
    seen.f64_at.set(out as usize);
    seen.f64_cap.set(cap);
    if seen.f64_answer != FtStatus::Ok {
        return seen.f64_answer;
    }
    if out.is_null() || cap < 4 || !out.is_aligned() {
        return FtStatus::BadArgument;
    }
    // SAFETY: the plugin's buffer, checked non-null, aligned and four long.
    // Writing through it is the point, as in `native_read`.
    unsafe { core::slice::from_raw_parts_mut(out, 4) }.copy_from_slice(&NATIVE_F64);
    FtStatus::Ok
}

/// Says what `Native::check_answer` says.
unsafe extern "C" fn native_check(
    ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
) -> FtStatus {
    // SAFETY: as above.
    let seen = unsafe { native_of(ctx) };
    seen.check_calls.set(seen.check_calls.get() + 1);
    seen.check_answer
}

/// The plane the `f32` reader writes: a fraction, a negative, a value past
/// every integer type's range, and `NaN`, so narrowing each is visible.
const NATIVE_F32: [f32; 4] = [1.4, -3.0, 70000.0, f32::NAN];

/// # Safety
/// `ctx` must be a live `Native`, as `native_host` sets it.
unsafe fn native_of<'a>(ctx: *mut core::ffi::c_void) -> &'a Native {
    // SAFETY: the caller's.
    unsafe { &*(ctx as *const Native) }
}

unsafe extern "C" fn native_image_info(
    ctx: *mut core::ffi::c_void,
    o: *mut crate::abi::FtImageInfo,
) -> FtStatus {
    let mut filled = core::mem::zeroed::<crate::abi::FtImageInfo>();
    (filled.width, filled.height) = (2, 2);
    filled.samples_per_pixel = 1;
    (filled.channels, filled.slices, filled.frames) = (1, 1, 1);
    // SAFETY: `native_host` points `ctx` at a live `Native`.
    filled.pixel_type = unsafe { native_of(ctx) }.pixel_type;
    if crate::abi::write_prefix(o, filled) {
        FtStatus::Ok
    } else {
        FtStatus::BadArgument
    }
}

/// Writes [`NATIVE_F32`], as a host decoding a plane does.
unsafe extern "C" fn native_f32(
    ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
    out: *mut f32,
    cap: u64,
) -> FtStatus {
    // SAFETY: as above.
    let seen = unsafe { native_of(ctx) };
    seen.f32_calls.set(seen.f32_calls.get() + 1);
    seen.f32_at.set(out as usize);
    if out.is_null() || cap < 4 {
        return FtStatus::BadArgument;
    }
    // SAFETY: the plugin's buffer, checked non-null and four long; the
    // plugin's side hands over only aligned slices.
    unsafe { core::slice::from_raw_parts_mut(out, 4) }.copy_from_slice(&NATIVE_F32);
    FtStatus::Ok
}

/// Byte `i` of a plane a writing [`Native`] host decodes: distinct within a
/// plane of four samples of any type, and no `f32` it makes is a `NaN`, whose
/// payload a copy need not keep.
fn native_byte(i: usize) -> u8 {
    0x31 + i as u8
}

/// Says what `Native::answer` says, having written the plane when
/// `Native::writes` asks it to.
unsafe extern "C" fn native_read(
    ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
    out: *mut core::ffi::c_void,
    cap_bytes: u64,
) -> FtStatus {
    // SAFETY: as above.
    let seen = unsafe { native_of(ctx) };
    seen.native_calls.set(seen.native_calls.get() + 1);
    seen.native_at.set(out as usize);
    seen.native_cap.set(cap_bytes);
    if seen.writes && seen.answer == FtStatus::Ok {
        if out.is_null() {
            return FtStatus::BadArgument;
        }
        // SAFETY: the contract's: `out` is the plugin's buffer, non-null and
        // `cap_bytes` long, lent for the call. Writing through it is the
        // point: a pointer the plugin's side may only read through fails
        // here under Miri.
        let bytes =
            unsafe { core::slice::from_raw_parts_mut(out.cast::<u8>(), cap_bytes as usize) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = native_byte(i);
        }
    }
    seen.answer
}

/// A host of one 2x2 plane of `seen`'s type, declaring `size` bytes.
fn native_host(seen: &Native, size: usize) -> FtHost {
    let mut t = answering_host(size);
    t.ctx = seen as *const Native as *mut core::ffi::c_void;
    t.image_info = native_image_info;
    t.read_plane_f32 = native_f32;
    t.read_plane_native = native_read;
    t.read_plane_f64 = native_f64;
    t.check_plane = native_check;
    t.read_region_native = native_region;
    t.read_region_f32 = native_region_f32;
    t.read_region_f64 = native_region_f64;
    t
}

/// The bits of `values`, so a `NaN`'s payload is compared too: for values
/// copied, never computed, whose payload nothing may change.
fn bits64(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Whether `got` is [`NATIVE_F32`] widened: each value as `f64::from` makes
/// it, the `NaN` as any `NaN`. Not compared by bits: a conversion's `NaN` may
/// carry any payload, and under Miri it does.
fn is_native_f32_widened(got: &[f64]) -> bool {
    got.len() == NATIVE_F32.len()
        && got.iter().zip(NATIVE_F32).all(|(&g, w)| {
            if w.is_nan() {
                g.is_nan()
            } else {
                g.to_bits() == f64::from(w).to_bits()
            }
        })
}

/// [`NATIVE_F32`] stored as `ty`, as the contract narrows.
fn narrowed_native(ty: crate::api::PixelType) -> String {
    stored_as(ty, |out| out.narrow_from(ty, &NATIVE_F32))
}

/// [`NATIVE_F64`] stored as `ty`, as the contract narrows a double.
fn narrowed_native_f64(ty: crate::api::PixelType) -> String {
    stored_as(ty, |out| out.narrow_from_f64(ty, &NATIVE_F64))
}

/// What `store` writes into a four-sample buffer of `ty`'s lane.
fn stored_as(
    ty: crate::api::PixelType,
    store: impl FnOnce(&mut crate::api::NativeMut<'_>) -> Result<(), crate::api::PluginError>,
) -> String {
    use crate::api::{NativeMut, PixelType};
    let (mut a, mut b, mut c, mut d, mut e) =
        ([0u8; 4], [0u16; 4], [0f32; 4], [0u32; 4], [0f64; 4]);
    let mut out = match ty {
        PixelType::U8 => NativeMut::U8(&mut a),
        PixelType::U16 | PixelType::I16 => NativeMut::U16(&mut b),
        PixelType::F32 => NativeMut::F32(&mut c),
        PixelType::U32 | PixelType::I32 => NativeMut::U32(&mut d),
        PixelType::F64 => NativeMut::F64(&mut e),
    };
    store(&mut out).unwrap();
    format!("{:?}", out.as_plane_ref())
}

/// A minor-8 host — one shipped before `read_plane_native` — in an
/// allocation that ends where its table does. Copying it reads no further,
/// its missing field is the stub, the probe says not to ask it, and a native
/// read is the `f32` read narrowed into a buffer kept for the run.
///
/// Under Miri, a copy of the whole table fails as a read past the
/// allocation, and a missing stub at `assume_init`. The stub alone would
/// give the fallback — asked, it refuses, and the plane is read as `f32` —
/// so what pins the probe, which spares every plane that call, is
/// `asks_natively`.
#[test]
fn a_minor_8_host_is_not_read_past_its_end_and_its_planes_are_narrowed() {
    use crate::api::{HostContextExt, NativeBuf, PixelType, Plane, PlaneRef};
    let seen = Native::new(FtPixelType::I16, FtStatus::Ok);
    let declared = core::mem::offset_of!(FtHost, read_plane_native);
    assert!(
        declared >= FtHost::CORE && declared < core::mem::size_of::<FtHost>(),
        "the fixture must be a real minor-8 host"
    );
    let short = Exactly::holding(&native_host(&seen, declared), declared);

    // SAFETY: the block holds a well-formed prefix of an `FtHost`, sized by
    // its own `struct_size`, whose `ctx` outlives every use below.
    let copied = unsafe { crate::host::host_of(short.as_ptr()) }.expect("a minor-8 host");
    assert_eq!(copied.struct_size as usize, declared);
    // SAFETY: `copied` is a fully initialised local.
    assert!(!unsafe {
        crate::abi::ft_covers!(&copied as *const FtHost, FtHost, read_plane_native)
    });
    // The stub stands in, refuses and writes nothing.
    let mut words = [0xababu16; 4];
    // SAFETY: the stub reads none of its arguments.
    let st =
        unsafe { (copied.read_plane_native)(copied.ctx, 0, 0, 0, words.as_mut_ptr().cast(), 8) };
    assert_eq!(st, FtStatus::Unsupported);
    assert_eq!(words, [0xabab; 4]);

    // SAFETY: as above.
    let mut h = unsafe { crate::host::CHost::new(short.as_ptr()) }.expect("a minor-8 host");
    assert!(
        !h.asks_natively(),
        "the probe would ask a host that has no such call"
    );
    let mut buf = NativeBuf::new();
    let got = format!(
        "{:?}",
        h.read_plane_native_buf(Plane::new(0, 0, 0), &mut buf)
            .unwrap()
    );
    assert_eq!(got, narrowed_native(PixelType::I16));
    match h
        .read_plane_native_buf(Plane::new(0, 0, 0), &mut buf)
        .unwrap()
    {
        PlaneRef::U16(s) => assert_eq!(s[1] as i16, -3, "a negative sample kept its sign"),
        other => panic!("an I16 plane travels in U16: {other:?}"),
    }
    assert_eq!(
        seen.native_calls.get(),
        0,
        "the host's call, past the end of its table, was reached"
    );
    assert_eq!(seen.f32_calls.get(), 2);
    let first = seen.f32_at.get();
    h.read_plane_native_buf(Plane::new(0, 0, 0), &mut buf)
        .unwrap();
    assert_eq!(
        seen.f32_at.get(),
        first,
        "the f32 buffer is kept for the run"
    );
}

/// A table that ends inside one of the fields appended last —
/// `read_plane_native`, `read_plane_f64`, `check_plane`, `selection_vertices`
/// and the three region reads — a size no honest host declares, has a field
/// that is neither there nor wholly absent. It is stubbed, from the copy of
/// what bytes there are, and read as a host without it. For
/// `read_region_f64`, the table's last field, this is also the test that
/// `host_of` writes every field: without its line, `assume_init` reads the
/// half-copied pointer, which Miri reports.
#[test]
fn a_host_ending_inside_its_last_field_is_stubbed() {
    use crate::api::{HostContext, HostContextExt, NativeBuf, PixelType, Plane};
    let half = core::mem::size_of::<*const ()>() / 2;
    let fields = [
        core::mem::offset_of!(FtHost, read_plane_native),
        core::mem::offset_of!(FtHost, read_plane_f64),
        core::mem::offset_of!(FtHost, check_plane),
        core::mem::offset_of!(FtHost, selection_vertices),
        core::mem::offset_of!(FtHost, read_region_native),
        core::mem::offset_of!(FtHost, read_region_f32),
        core::mem::offset_of!(FtHost, read_region_f64),
    ];
    for field in fields {
        let seen = Native::new(FtPixelType::U8, FtStatus::Ok);
        let declared = field + half;
        let short = Exactly::holding(&native_host(&seen, declared), declared);

        // SAFETY: the block holds a prefix of an `FtHost` its `struct_size`
        // names.
        let copied = unsafe { crate::host::host_of(short.as_ptr()) }.expect("copied");
        // SAFETY: each stub reads none of its arguments, and every field at
        // or past the half-declared one is a stub.
        let null = core::ptr::null_mut();
        let stubbed = unsafe {
            [
                (copied.read_plane_native)(copied.ctx, 0, 0, 0, null, 0),
                (copied.read_plane_f64)(copied.ctx, 0, 0, 0, null.cast(), 0),
                (copied.check_plane)(copied.ctx, 0, 0, 0),
                (copied.selection_vertices)(copied.ctx, 0, null.cast(), 0),
                (copied.read_region_native)(copied.ctx, 0, 0, 0, 0, 0, 1, 1, null, 0),
                (copied.read_region_f32)(copied.ctx, 0, 0, 0, 0, 0, 1, 1, null.cast(), 0),
                (copied.read_region_f64)(copied.ctx, 0, 0, 0, 0, 0, 1, 1, null.cast(), 0),
            ]
        };
        let from = fields.iter().position(|&f| f == field).unwrap();
        // The calls above reached the host's own for the fields it has.
        let regions_before = seen.region_calls.get();
        assert!(
            stubbed[from..]
                .iter()
                .all(|&st| st == FtStatus::Unsupported),
            "{field}: a half-copied field is not the stub"
        );

        // SAFETY: as above.
        let mut h = unsafe { crate::host::CHost::new(short.as_ptr()) }.expect("a host");
        let mut buf = NativeBuf::new();
        let got = format!(
            "{:?}",
            h.read_plane_native_buf(Plane::new(0, 0, 0), &mut buf)
                .unwrap()
        );
        let mut wide = vec![0f64; 4];
        h.read_plane_f64_into(Plane::new(0, 0, 0), &mut wide)
            .unwrap();
        assert_eq!(h.check_plane(Plane::new(0, 0, 0)), Ok(4));
        if from == 0 {
            assert!(!h.asks_natively(), "a half-declared call is asked for");
            assert_eq!(got, narrowed_native(PixelType::U8));
            assert_eq!(seen.native_calls.get(), 0);
        }
        assert_eq!(h.asks_for_f64(), from > 1, "{field}");
        assert!(
            !h.asks_for_regions(),
            "{field}: a half-declared call is asked for"
        );
        // A region read is the plane read, and the box copied out of it: a
        // `NaN` as any `NaN`, where the plane was the `f32` read widened, as
        // in `is_native_f32_widened`.
        let mut part = vec![0f64; 2];
        h.read_region_f64_into(Plane::new(0, 0, 0), (1, 0, 1, 2), &mut part)
            .unwrap();
        let want = box_of(&wide, (1, 0, 1, 2));
        assert!(
            part.iter()
                .zip(&want)
                .all(|(g, w)| g.to_bits() == w.to_bits() || g.is_nan() && w.is_nan()),
            "{field}: {part:?} where the plane read gives {want:?}"
        );
        assert_eq!(
            seen.region_calls.get(),
            regions_before,
            "{field}: a region read was asked"
        );
        if from <= 1 {
            assert!(
                is_native_f32_widened(&wide),
                "{field}: an f64 read was not the f32 read widened: {wide:?}"
            );
            assert_eq!(seen.f64_calls.get(), 0, "{field}");
        }
        // Asked only of a table that has it whole.
        if from <= 2 {
            assert_eq!(seen.check_calls.get(), 0, "{field}: check_plane was asked");
        }
    }
}

/// Four samples of every lane, each filled with a byte pattern no reader
/// writes, so a byte left alone shows as it was.
struct Dirty {
    a: [u8; 4],
    b: [u16; 4],
    c: [f32; 4],
    d: [u32; 4],
    e: [f64; 4],
}

impl Dirty {
    fn new() -> Self {
        Dirty {
            a: [0xab; 4],
            b: [0xabab; 4],
            c: [f32::from_bits(AB); 4],
            d: [AB; 4],
            e: [f64::from_bits(u64::from(AB) << 32 | u64::from(AB)); 4],
        }
    }

    /// The lane `ty` travels in, its address, and its size in bytes.
    fn lane(&mut self, ty: FtPixelType) -> (usize, crate::api::NativeMut<'_>, u64) {
        use crate::api::NativeMut;
        match ty {
            FtPixelType::U8 => (self.a.as_ptr() as usize, NativeMut::U8(&mut self.a), 4),
            FtPixelType::U16 | FtPixelType::I16 => {
                (self.b.as_ptr() as usize, NativeMut::U16(&mut self.b), 8)
            }
            FtPixelType::F32 => (self.c.as_ptr() as usize, NativeMut::F32(&mut self.c), 16),
            FtPixelType::U32 | FtPixelType::I32 => {
                (self.d.as_ptr() as usize, NativeMut::U32(&mut self.d), 16)
            }
            FtPixelType::F64 => (self.e.as_ptr() as usize, NativeMut::F64(&mut self.e), 32),
            other => panic!("not a type of this build: {other:?}"),
        }
    }

    /// Whether every byte is as `new` left it.
    fn untouched(&self) -> bool {
        let clean = Dirty::new();
        self.a == clean.a
            && self.b == clean.b
            && self.c.map(f32::to_bits) == clean.c.map(f32::to_bits)
            && self.d == clean.d
            && self.e.map(f64::to_bits) == clean.e.map(f64::to_bits)
    }
}

/// On a current host the plugin's own buffer is what the host is given — its
/// address, and its size in bytes for the stack's type — and nothing on this
/// side writes it first: a host that writes nothing leaves every byte as the
/// plugin left it. No `f32` or `f64` read is made.
#[test]
fn a_native_read_hands_the_host_the_plugins_buffer_and_its_bytes() {
    use crate::api::{HostContext, Plane};
    for ty in ALL_TYPES {
        let seen = Native::new(ty, FtStatus::Ok);
        let table = native_host(&seen, core::mem::size_of::<FtHost>());
        let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
        // SAFETY: a complete table of this build's size, whose `ctx`
        // outlives the host.
        let mut h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
        assert!(h.asks_natively(), "{ty:?}: a current host is not asked");
        let p = Plane::new(0, 0, 0);
        let mut dirty = Dirty::new();
        let (out, at, bytes) = dirty.lane(ty);
        h.read_plane_native(p, at).expect("read");
        assert_eq!(seen.native_calls.get(), 1, "{ty:?}");
        assert_eq!(
            (seen.native_at.get(), seen.native_cap.get()),
            (out, bytes),
            "{ty:?}"
        );
        assert_eq!(
            (seen.f32_calls.get(), seen.f64_calls.get()),
            (0, 0),
            "{ty:?}: read in the file's units as well"
        );
        assert!(dirty.untouched(), "{ty:?}: written on this side");
    }
}

/// What a current host writes through the pointer it is handed is what the
/// plugin reads: every byte of the plane, in its own buffer, whether that is
/// a slice of its own or a [`NativeBuf`](crate::api::NativeBuf) kept for the
/// run, in each of the types.
///
/// The host writes all `cap_bytes` bytes, so under Miri this checks the
/// pointer `CHost` hands over may be written through, for that many bytes: a
/// pointer taken from a shared borrow of the plugin's slice, or a size past
/// its end, fails here.
#[test]
fn a_host_writing_the_plane_writes_it_into_the_plugins_buffer() {
    use crate::api::{HostContext, HostContextExt, NativeBuf, Plane, PlaneRef};
    /// A plane's bytes, as the plugin holds them.
    fn bytes_of(plane: PlaneRef<'_>) -> Vec<u8> {
        match plane {
            PlaneRef::U8(s) => s.to_vec(),
            PlaneRef::U16(s) => s.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            PlaneRef::F32(s) => s.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            PlaneRef::U32(s) => s.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            PlaneRef::F64(s) => s.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        }
    }
    for ty in ALL_TYPES {
        let size = api_type(ty).bytes();
        let seen = Native {
            writes: true,
            ..Native::new(ty, FtStatus::Ok)
        };
        let table = native_host(&seen, core::mem::size_of::<FtHost>());
        let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
        // SAFETY: a complete table of this build's size, whose `ctx`
        // outlives the host.
        let mut h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
        let p = Plane::new(0, 0, 0);
        let want: Vec<u8> = (0..4 * size).map(native_byte).collect();

        let mut dirty = Dirty::new();
        h.read_plane_native(p, dirty.lane(ty).1).expect("read");
        let got = bytes_of(dirty.lane(ty).1.as_plane_ref());
        assert_eq!(got, want, "{ty:?}, a slice");

        let mut buf = NativeBuf::new();
        let got = bytes_of(h.read_plane_native_buf(p, &mut buf).expect("read"));
        assert_eq!(got, want, "{ty:?}, a NativeBuf");
        assert_eq!(
            (seen.native_calls.get(), seen.f32_calls.get()),
            (2, 0),
            "{ty:?}"
        );
    }
}

/// `Unsupported` from a host that has the call means what a host without it
/// means: the plane is read as `f32` and narrowed, into the buffer kept for
/// the run, and the plugin sees the narrowed values, not an error. (The wide
/// types are read as `f64`; see the test after this one.)
#[test]
fn a_host_answering_unsupported_is_read_as_f32_and_narrowed() {
    use crate::api::{HostContextExt, NativeBuf, PixelType, Plane};
    for (ty, want) in [
        (FtPixelType::U8, PixelType::U8),
        (FtPixelType::U16, PixelType::U16),
        (FtPixelType::I16, PixelType::I16),
        (FtPixelType::F32, PixelType::F32),
    ] {
        let seen = Native::new(ty, FtStatus::Unsupported);
        let table = native_host(&seen, core::mem::size_of::<FtHost>());
        let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
        // SAFETY: as above.
        let mut h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
        let mut buf = NativeBuf::new();
        let got = format!(
            "{:?}",
            h.read_plane_native_buf(Plane::new(0, 0, 0), &mut buf)
                .unwrap()
        );
        assert_eq!(got, narrowed_native(want), "{ty:?}");
        assert_eq!(
            (seen.native_calls.get(), seen.f32_calls.get()),
            (1, 1),
            "{ty:?}"
        );
    }
}

/// A wide type's native read the host answers `Unsupported` is read as `f64`
/// and narrowed, which keeps what `f32` would round: 16_777_217 and the ends
/// of the 32-bit ranges arrive exactly, and a double's `NaN` with its
/// payload.
#[test]
fn a_wide_native_read_answered_unsupported_is_read_as_f64_and_narrowed() {
    use crate::api::{HostContextExt, NativeBuf, Plane, PlaneRef};
    for ty in [FtPixelType::U32, FtPixelType::I32, FtPixelType::F64] {
        let seen = Native::new(ty, FtStatus::Unsupported);
        let table = native_host(&seen, core::mem::size_of::<FtHost>());
        let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
        // SAFETY: as above.
        let mut h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
        let mut buf = NativeBuf::new();
        let plane = h
            .read_plane_native_buf(Plane::new(0, 0, 0), &mut buf)
            .unwrap();
        assert_eq!(
            format!("{plane:?}"),
            narrowed_native_f64(api_type(ty)),
            "{ty:?}"
        );
        match plane {
            PlaneRef::U32(s) if ty == FtPixelType::I32 => {
                assert_eq!(s[0] as i32, 16_777_217);
                assert_eq!(s[1] as i32, i32::MIN);
            }
            PlaneRef::U32(s) => assert_eq!(&s[..3], &[16_777_217, 0, u32::MAX]),
            PlaneRef::F64(s) => assert_eq!(bits64(s), bits64(&NATIVE_F64)),
            other => panic!("{ty:?} travels in a wide lane: {other:?}"),
        }
        assert_eq!(
            (
                seen.native_calls.get(),
                seen.f64_calls.get(),
                seen.f32_calls.get()
            ),
            (1, 1, 0),
            "{ty:?}"
        );
        // And the buffer it is read into is kept for the run.
        let first = seen.f64_at.get();
        h.read_plane_native_buf(Plane::new(0, 0, 0), &mut buf)
            .unwrap();
        assert_eq!(seen.f64_at.get(), first, "{ty:?}");
    }
}

/// An `f64` read goes to a current host as the plugin's slice, its length in
/// samples, and arrives exactly — `NaN` payload and all — whatever the
/// stack's type; a host answering `Unsupported` is read as `f32` and widened
/// instead, and any other refusal is the plugin's error.
#[test]
fn an_f64_read_is_the_hosts_or_the_f32_read_widened() {
    use crate::api::{HostContext, HostContextExt, Plane, PluginError};
    let p = Plane::new(0, 0, 0);
    let seen = Native::new(FtPixelType::U16, FtStatus::Ok);
    let table = native_host(&seen, core::mem::size_of::<FtHost>());
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: as above.
    let mut h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
    assert!(h.asks_for_f64());
    let mut out = [f64::from_bits(1); 4];
    h.read_plane_f64_into(p, &mut out).unwrap();
    assert_eq!(bits64(&out), bits64(&NATIVE_F64));
    assert_eq!(
        (seen.f64_at.get(), seen.f64_cap.get(), seen.f32_calls.get()),
        (out.as_ptr() as usize, 4, 0)
    );

    let seen = Native {
        f64_answer: FtStatus::Unsupported,
        ..Native::new(FtPixelType::U16, FtStatus::Ok)
    };
    let table = native_host(&seen, core::mem::size_of::<FtHost>());
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: as above.
    let mut h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
    let mut out = Vec::new();
    h.read_plane_f64(p, &mut out).unwrap();
    assert!(is_native_f32_widened(&out), "{out:?}");
    assert_eq!((seen.f64_calls.get(), seen.f32_calls.get()), (1, 1));

    for (answer, refusal) in [
        (FtStatus::OutOfRange, "OutOfRange"),
        (FtStatus::Error, "Failed"),
    ] {
        let seen = Native {
            f64_answer: answer,
            ..Native::new(FtPixelType::U16, FtStatus::Ok)
        };
        let table = native_host(&seen, core::mem::size_of::<FtHost>());
        let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
        // SAFETY: as above.
        let mut h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
        let r = h.read_plane_f64_into(p, &mut [0.0; 4]);
        let got = match r {
            Err(PluginError::OutOfRange(_)) => "OutOfRange",
            Err(PluginError::Failed(_)) => "Failed",
            other => panic!("{answer:?}: {other:?}"),
        };
        assert_eq!(got, refusal);
        assert_eq!(seen.f32_calls.get(), 0, "{answer:?}: read as f32 anyway");
    }

    // A slice that is not a plane is not sent.
    let mut short = [0.0f64; 3];
    assert!(h.read_plane_f64_into(p, &mut short).is_err());
}

/// The host is asked whether a plane can be read before a `Vec` read grows a
/// buffer for it, so a plane the file cannot hold — a damaged header claiming
/// a size no file has — is refused with nothing allocated. A host that
/// cannot tell, by `Unsupported` or by having no such call, leaves the read
/// to refuse it.
#[test]
fn a_plane_the_host_says_it_cannot_read_is_not_allocated_for() {
    use crate::api::{HostContext, HostContextExt, Plane, PluginError};
    let p = Plane::new(0, 0, 0);
    for (answer, want) in [
        (FtStatus::Ok, Ok(4)),
        (FtStatus::Unsupported, Ok(4)),
        (FtStatus::OutOfRange, Err("OutOfRange")),
        (FtStatus::Error, Err("Failed")),
    ] {
        let seen = Native {
            check_answer: answer,
            ..Native::new(FtPixelType::F32, FtStatus::Ok)
        };
        let table = native_host(&seen, core::mem::size_of::<FtHost>());
        let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
        // SAFETY: as above.
        let mut h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
        let got = h.check_plane(p).map_err(|e| match e {
            PluginError::OutOfRange(_) => "OutOfRange",
            PluginError::Failed(_) => "Failed",
            other => panic!("{answer:?}: {other:?}"),
        });
        assert_eq!(got, want, "{answer:?}");
        assert_eq!(seen.check_calls.get(), 1, "{answer:?}");

        let mut buf: Vec<f32> = Vec::new();
        let read = h.read_plane_f32(p, &mut buf);
        assert_eq!(read.is_ok(), want.is_ok(), "{answer:?}: {read:?}");
        if want.is_err() {
            assert_eq!(buf.capacity(), 0, "{answer:?}: allocated for anyway");
            assert_eq!(seen.f32_calls.get(), 0, "{answer:?}: read anyway");
        }
    }

    // A host that cannot tell whether the file holds a plane has still said,
    // in `image()`, which planes the stack has.
    let seen = Native {
        check_answer: FtStatus::Unsupported,
        ..Native::new(FtPixelType::F32, FtStatus::Ok)
    };
    let table = native_host(&seen, core::mem::size_of::<FtHost>());
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: as above.
    let h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
    assert!(matches!(
        h.check_plane(Plane::new(0, 1, 0)),
        Err(PluginError::OutOfRange(_))
    ));
}

/// A minor-9 host — `read_plane_native` but neither `read_plane_f64` nor
/// `check_plane` — is not read past its end: under Miri a copy of the whole
/// table fails as a read past the allocation, and a missing stub at
/// `assume_init`. Its `f64` reads are its `f32` reads widened, a wide native
/// read it refuses is narrowed from those, and its planes are not checked
/// before they are allocated for.
#[test]
fn a_minor_9_host_is_not_read_past_its_end_and_its_f64_reads_are_widened() {
    use crate::api::{HostContext, HostContextExt, NativeBuf, Plane};
    let declared = core::mem::offset_of!(FtHost, read_plane_f64);
    assert!(
        declared > core::mem::offset_of!(FtHost, read_plane_native)
            && declared < core::mem::size_of::<FtHost>(),
        "the fixture must be a real minor-9 host"
    );
    let seen = Native::new(FtPixelType::I32, FtStatus::Unsupported);
    let short = Exactly::holding(&native_host(&seen, declared), declared);

    // SAFETY: the block holds a well-formed prefix of an `FtHost`, sized by
    // its own `struct_size`, whose `ctx` outlives every use below.
    let mut h = unsafe { crate::host::CHost::new(short.as_ptr()) }.expect("a minor-9 host");
    assert!(h.asks_natively());
    assert!(
        !h.asks_for_f64(),
        "the probe would ask a host that has no such call"
    );
    let p = Plane::new(0, 0, 0);
    let mut wide = Vec::new();
    h.read_plane_f64(p, &mut wide).unwrap();
    assert!(is_native_f32_widened(&wide), "{wide:?}");
    assert_eq!(h.check_plane(p), Ok(4));
    // What `image()` alone shows is outside the stack is still out of range.
    assert!(matches!(
        h.check_plane(Plane::new(0, 0, 1)),
        Err(crate::api::PluginError::OutOfRange(_))
    ));

    let mut buf = NativeBuf::new();
    let got = format!("{:?}", h.read_plane_native_buf(p, &mut buf).unwrap());
    let widened = NATIVE_F32.map(f64::from);
    let want = stored_as(crate::api::PixelType::I32, |out| {
        out.narrow_from_f64(crate::api::PixelType::I32, &widened)
    });
    assert_eq!(got, want);
    assert_eq!(
        (seen.f64_calls.get(), seen.check_calls.get()),
        (0, 0),
        "a call past the end of the host's table was reached"
    );
    assert_eq!(seen.native_calls.get(), 1);
}

/// A buffer in another lane than the stack's type, or not one plane long, is
/// refused before the host is asked, with nothing written.
#[test]
fn a_native_buffer_that_is_not_the_plane_is_not_sent() {
    use crate::api::{HostContext, NativeMut, Plane, PluginError};
    let seen = Native::new(FtPixelType::U16, FtStatus::Ok);
    let table = native_host(&seen, core::mem::size_of::<FtHost>());
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: as above.
    let mut h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
    let p = Plane::new(0, 0, 0);
    let mut f = [f32::from_bits(AB); 4];
    let r = h.read_plane_native(p, NativeMut::F32(&mut f));
    assert!(matches!(r, Err(PluginError::Failed(_))), "{r:?}");
    assert!(f.iter().all(|v| v.to_bits() == AB));
    for len in [0, 3, 5] {
        let mut u = vec![0xababu16; len];
        let r = h.read_plane_native(p, NativeMut::U16(&mut u));
        assert!(matches!(r, Err(PluginError::Failed(_))), "{len}: {r:?}");
        assert!(u.iter().all(|&v| v == 0xabab));
    }
    assert_eq!(
        (seen.native_calls.get(), seen.f32_calls.get()),
        (0, 0),
        "the host was asked about a buffer it could not fill"
    );
}

/// A type from a newer host than this plugin is read as `U16`, but its
/// samples are not `u16`s, so it is never asked for them natively: the host
/// would write its own type's samples, of another size, into a buffer sized
/// for `u16`. The `f32` read narrowed is what this plugin can make of it.
#[test]
fn a_type_this_plugin_does_not_know_is_not_asked_for_natively() {
    use crate::api::{HostContextExt, NativeBuf, PixelType, Plane};
    let seen = Native::new(FtPixelType(9), FtStatus::Ok);
    let table = native_host(&seen, core::mem::size_of::<FtHost>());
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: as above.
    let mut h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a current host");
    let mut buf = NativeBuf::new();
    let got = format!(
        "{:?}",
        h.read_plane_native_buf(Plane::new(0, 0, 0), &mut buf)
            .unwrap()
    );
    assert_eq!(got, narrowed_native(PixelType::U16));
    assert_eq!((seen.native_calls.get(), seen.f32_calls.get()), (0, 1));
}

// ------------------------------------------------- reads of part of a plane

/// A region read goes to the host with the plugin's own buffer and the box,
/// and the host's samples are what the plugin gets: the whole plane is not
/// read. A host answering `Unsupported` is read for the whole plane, into
/// the buffer kept for the run, and the box copied out of it.
#[test]
fn a_region_read_hands_the_host_the_plugins_buffer_and_the_box() {
    use crate::api::{HostContext, NativeMut, Plane};
    let p = Plane::new(0, 0, 0);
    let b = (1, 0, 1, 2);
    for answer in [FtStatus::Ok, FtStatus::Unsupported] {
        let mut seen = Native::new(FtPixelType::F32, FtStatus::Ok);
        seen.writes = true;
        seen.region_answer = answer;
        let table = native_host(&seen, core::mem::size_of::<FtHost>());
        let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
        // SAFETY: a complete table, whose `ctx` outlives every use below.
        let mut h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a host");
        assert!(h.asks_for_regions());
        let asked = answer == FtStatus::Ok;

        let mut out = [0f32; 2];
        h.read_region_f32_into(p, b, &mut out).unwrap();
        let want: Vec<u32> = box_of(&NATIVE_F32, b).iter().map(|v| v.to_bits()).collect();
        assert_eq!(out.map(f32::to_bits).to_vec(), want, "{answer:?}");
        assert_eq!(seen.region_calls.get(), 1);
        assert_eq!(seen.region_at.get(), out.as_ptr() as usize);
        assert_eq!((seen.region_box.get(), seen.region_cap.get()), (b, 2));
        assert_eq!(seen.f32_calls.get(), usize::from(!asked), "{answer:?}");

        let mut wide = [0f64; 2];
        h.read_region_f64_into(p, b, &mut wide).unwrap();
        assert_eq!(bits64(&wide), bits64(&box_of(&NATIVE_F64, b)), "{answer:?}");
        assert_eq!(seen.region_at.get(), wide.as_ptr() as usize);
        assert_eq!(seen.f64_calls.get(), usize::from(!asked), "{answer:?}");

        let mut native = [0f32; 2];
        h.read_region_native(p, b, NativeMut::F32(&mut native))
            .unwrap();
        let bytes: Vec<u8> = native.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let want: Vec<u8> = if asked {
            (0..8).map(native_byte).collect()
        } else {
            // Bytes 4..8 and 12..16 of the plane the native read wrote.
            [4, 5, 6, 7, 12, 13, 14, 15].map(native_byte).to_vec()
        };
        assert_eq!(bytes, want, "{answer:?}");
        assert_eq!((seen.region_box.get(), seen.region_cap.get()), (b, 8));
        assert_eq!(seen.native_calls.get(), usize::from(!asked), "{answer:?}");
        assert_eq!(seen.region_calls.get(), 3);

        // Refused before the host is asked: a box past the plane, one with
        // no pixel, and a buffer that is not the box.
        for bad in [(2, 0, 1, 1), (0, 1, 1, 2), (0, 0, 0, 1)] {
            let r = h.read_region_f32_into(p, bad, &mut [0f32; 1]);
            assert!(
                matches!(r, Err(crate::api::PluginError::OutOfRange(_))),
                "{bad:?}: {r:?}"
            );
        }
        let r = h.read_region_f32_into(p, b, &mut [0f32; 3]);
        assert!(r.is_err());
        let r = h.read_region_native(p, b, NativeMut::U16(&mut [0u16; 2]));
        assert!(r.is_err(), "a buffer in another lane");
        assert_eq!(
            seen.region_calls.get(),
            3,
            "the host was asked for a refused box"
        );
    }
}

/// A minor-10 host — one shipped before the region reads — in an allocation
/// that ends where its table does: not read past its end, not asked for a
/// box, and every region read is the plane read with the box copied out,
/// through one buffer kept for the run.
#[test]
fn a_minor_10_host_is_read_for_the_whole_plane_and_the_box_copied_out() {
    use crate::api::{HostContext, NativeMut, Plane};
    let mut seen = Native::new(FtPixelType::U16, FtStatus::Ok);
    seen.writes = true;
    let declared = core::mem::offset_of!(FtHost, selection_vertices);
    let short = Exactly::holding(&native_host(&seen, declared), declared);
    // SAFETY: a well-formed prefix of an `FtHost`, sized by its own
    // `struct_size`, whose `ctx` outlives every use below.
    let mut h = unsafe { crate::host::CHost::new(short.as_ptr()) }.expect("a minor-10 host");
    assert!(!h.asks_for_regions());
    let p = Plane::new(0, 0, 0);
    let mut out = [0u16; 2];
    h.read_region_native(p, (0, 1, 2, 1), NativeMut::U16(&mut out))
        .unwrap();
    // The plane's second row: bytes 4..8 of what the native read wrote.
    let want: Vec<u8> = (4..8).map(native_byte).collect();
    assert_eq!(
        out.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>(),
        want
    );
    let mut f = [0f32; 1];
    h.read_region_f32_into(p, (1, 1, 1, 1), &mut f).unwrap();
    assert_eq!(f[0].to_bits(), NATIVE_F32[3].to_bits());
    let first = seen.f32_at.get();
    h.read_region_f32_into(p, (0, 0, 1, 1), &mut f).unwrap();
    assert_eq!(f[0].to_bits(), NATIVE_F32[0].to_bits());
    assert_eq!(seen.f32_at.get(), first, "the plane is kept for the run");
    assert_eq!(seen.region_calls.get(), 0, "past the end of its table");
    assert_eq!((seen.native_calls.get(), seen.f32_calls.get()), (1, 2));
}

// ------------------------------------------------- regions with vertices

/// A host of a 2x2 plane whose user drew `regions`: each one's record, and
/// the vertices `selection_vertices` gives for it.
struct Drawn {
    regions: Vec<(FtRoi, Vec<i32>)>,
    /// What `selection_vertices` returns; it writes the vertices when `Ok`.
    answer: FtStatus,
    vertex_calls: core::cell::Cell<usize>,
    logged: core::cell::RefCell<Vec<String>>,
}

impl Drawn {
    fn new(regions: Vec<(FtRoi, Vec<i32>)>) -> Self {
        Drawn {
            regions,
            answer: FtStatus::Ok,
            vertex_calls: Default::default(),
            logged: Default::default(),
        }
    }
}

/// # Safety
/// `ctx` must be a live `Drawn`, as `drawn_host` sets it.
unsafe fn drawn_of<'a>(ctx: *mut core::ffi::c_void) -> &'a Drawn {
    // SAFETY: the caller's.
    unsafe { &*(ctx as *const Drawn) }
}

unsafe extern "C" fn drawn_count(ctx: *mut core::ffi::c_void) -> u64 {
    // SAFETY: `drawn_host` points `ctx` at a live `Drawn`.
    unsafe { drawn_of(ctx) }.regions.len() as u64
}

unsafe extern "C" fn drawn_roi(ctx: *mut core::ffi::c_void, i: u64, out: *mut FtRoi) -> FtStatus {
    // SAFETY: as above.
    let Some((record, _)) = unsafe { drawn_of(ctx) }.regions.get(i as usize) else {
        return FtStatus::OutOfRange;
    };
    if crate::abi::write_prefix(out, *record) {
        FtStatus::Ok
    } else {
        FtStatus::BadArgument
    }
}

unsafe extern "C" fn drawn_vertices(
    ctx: *mut core::ffi::c_void,
    i: u64,
    out: *mut i32,
    cap: u64,
) -> FtStatus {
    // SAFETY: as above.
    let seen = unsafe { drawn_of(ctx) };
    seen.vertex_calls.set(seen.vertex_calls.get() + 1);
    let Some((_, vertices)) = seen.regions.get(i as usize) else {
        return FtStatus::OutOfRange;
    };
    if seen.answer != FtStatus::Ok {
        return seen.answer;
    }
    if out.is_null() || cap < vertices.len() as u64 || !out.is_aligned() {
        return FtStatus::BadArgument;
    }
    // SAFETY: the plugin's buffer, checked non-null, aligned and holding
    // them; writing through it is the point, and under Miri a buffer the
    // plugin's side allocated short of them fails here.
    unsafe { core::ptr::copy_nonoverlapping(vertices.as_ptr(), out, vertices.len()) };
    FtStatus::Ok
}

unsafe extern "C" fn drawn_log(ctx: *mut core::ffi::c_void, m: FtStr) {
    // SAFETY: as above.
    let seen = unsafe { drawn_of(ctx) };
    seen.logged
        .borrow_mut()
        .push(m.as_str().unwrap_or("").to_string());
}

/// A host of `seen`'s regions, declaring `size` bytes.
fn drawn_host(seen: &Drawn, size: usize) -> FtHost {
    let mut t = answering_host(size);
    t.ctx = seen as *const Drawn as *mut core::ffi::c_void;
    t.selection_count = drawn_count;
    t.selection_roi = drawn_roi;
    t.selection_vertices = drawn_vertices;
    t.log = drawn_log;
    t
}

/// The record a host sends for a region of `shape`, with box `(x, y, w, h)`.
fn record(shape: u32, (x, y, w, h): (u32, u32, u32, u32), line_width: u32, n: u32) -> FtRoi {
    FtRoi {
        struct_size: 0,
        shape,
        x,
        y,
        w,
        h,
        line_width,
        vertex_count: n,
    }
}

/// The regions [`Drawn`] hands over by default: a polygon reaching off the
/// image, a polyline three pixels wide, points with one marked twice, a
/// rectangle, an ellipse reaching above and left of the image, sent as its
/// box's corners, and one on the image, sent as its box — each record with
/// the box a host sends for it.
fn drawn_regions() -> Vec<(FtRoi, Vec<i32>)> {
    vec![
        (
            record(FT_SHAPE_POLYGON, (0, 0, 2, 2), 0, 3),
            vec![-1, 0, 2, 0, 2, 3],
        ),
        (
            record(FT_SHAPE_POLYLINE, (0, 0, 2, 2), 3, 2),
            vec![0, 1, 2, 1],
        ),
        (
            record(FT_SHAPE_POINTS, (0, 1, 2, 1), 0, 3),
            vec![1, 1, 0, 1, 1, 1],
        ),
        (record(FT_SHAPE_RECT, (1, 0, 1, 2), 0, 0), Vec::new()),
        (
            record(FT_SHAPE_ELLIPSE, (0, 0, 2, 3), 0, 2),
            vec![-1, -1, 2, 3],
        ),
        (record(FT_SHAPE_ELLIPSE, (1, 0, 1, 2), 0, 0), Vec::new()),
    ]
}

/// What a plugin reads [`drawn_regions`] as when it cannot have their
/// vertices: each its record's box, a rectangle, but an ellipse whose record
/// holds its box, which is that ellipse.
fn drawn_boxes() -> Vec<crate::api::Roi> {
    use crate::api::Roi;
    drawn_regions()
        .iter()
        .map(|(r, _)| match (r.shape, r.vertex_count) {
            (FT_SHAPE_ELLIPSE, 0) => Roi::ellipse(r.x as i32, r.y as i32, r.w, r.h).unwrap(),
            _ => Roi::rect(r.x as i32, r.y as i32, r.w, r.h).unwrap(),
        })
        .collect()
}

/// A polygon, a polyline and points cross the table as themselves: the
/// shape, the line width and every vertex, a repeated point kept — so a
/// plugin measures the pixels the user drew around, not their box. So does
/// an ellipse reaching above and left of the image, from its corners.
#[test]
fn vertices_cross_into_the_plugins_selection() {
    use crate::api::{HostContext, Roi};
    let seen = Drawn::new(drawn_regions());
    let table = drawn_host(&seen, core::mem::size_of::<FtHost>());
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: a complete table, whose `ctx` outlives every use below.
    let h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a host");
    let want = [
        Roi::polygon(vec![(-1, 0), (2, 0), (2, 3)]).unwrap(),
        Roi::polyline(vec![(0, 1), (2, 1)], 3).unwrap(),
        Roi::points(vec![(1, 1), (0, 1), (1, 1)]).unwrap(),
        Roi::rect(1, 0, 1, 2).unwrap(),
        Roi::ellipse(-1, -1, 3, 4).unwrap(),
        Roi::ellipse(1, 0, 1, 2).unwrap(),
    ];
    assert_eq!(h.selection(), want);
    assert_eq!(
        seen.vertex_calls.get(),
        4,
        "asked for the vertices of a region with none"
    );
    assert!(
        seen.logged.borrow().is_empty(),
        "{:?}",
        seen.logged.borrow()
    );
}

/// A region whose vertices cannot be had is read as its box, as a shape
/// the plugin does not know is, and the host's log says which and why: a
/// host refusing them, a count past what the plugin takes, and a count of
/// none. A host without the call — minor 10 — is never asked, and a shape
/// with vertices it sends anyway is its box too, an ellipse with corners
/// among them. An ellipse's corners that are not a box's, or are not two,
/// are its box as well.
#[test]
fn a_region_whose_vertices_cannot_be_had_is_its_box() {
    use crate::api::{HostContext, Roi};
    let boxes = drawn_boxes;

    let mut refusing = Drawn::new(drawn_regions());
    refusing.answer = FtStatus::Error;
    let table = drawn_host(&refusing, core::mem::size_of::<FtHost>());
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: as above.
    let h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a host");
    assert_eq!(h.selection(), boxes());
    assert_eq!(
        refusing.logged.borrow().len(),
        4,
        "{:?}",
        refusing.logged.borrow()
    );
    assert!(refusing.logged.borrow()[0].starts_with("region 0 "));

    let mut odd = drawn_regions();
    odd[0].0.vertex_count = u32::MAX;
    odd[1].0.vertex_count = 0;
    let seen = Drawn::new(odd);
    let table = drawn_host(&seen, core::mem::size_of::<FtHost>());
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: as above.
    let h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a host");
    assert_eq!(&h.selection()[..2], &boxes()[..2]);
    assert_eq!(
        h.selection()[2],
        Roi::points(vec![(1, 1), (0, 1), (1, 1)]).unwrap()
    );
    assert_eq!(
        seen.vertex_calls.get(),
        2,
        "asked for vertices it would not take"
    );
    assert_eq!(seen.logged.borrow().len(), 2);

    // Corners past each other, and three of them.
    let mut odd = drawn_regions();
    odd[4].1 = vec![2, 3, -1, -1];
    odd[5] = (
        record(FT_SHAPE_ELLIPSE, (1, 0, 1, 2), 0, 3),
        vec![1, 0, 2, 2, 3, 3],
    );
    let seen = Drawn::new(odd);
    let table = drawn_host(&seen, core::mem::size_of::<FtHost>());
    let full = Exactly::holding(&table, core::mem::size_of::<FtHost>());
    // SAFETY: as above.
    let h = unsafe { crate::host::CHost::new(full.as_ptr()) }.expect("a host");
    assert_eq!(h.selection()[4], boxes()[4]);
    assert_eq!(h.selection()[5], Roi::rect(1, 0, 1, 2).unwrap());
    let logged = seen.logged.borrow();
    assert_eq!(logged.len(), 2, "{logged:?}");
    assert!(logged[0].starts_with("region 4 "), "{logged:?}");
    assert!(logged[1].starts_with("region 5 "), "{logged:?}");
    drop(logged);

    let seen = Drawn::new(drawn_regions());
    let declared = core::mem::offset_of!(FtHost, selection_vertices);
    let short = Exactly::holding(&drawn_host(&seen, declared), declared);
    // SAFETY: a well-formed prefix of an `FtHost`, sized by its own
    // `struct_size`.
    let h = unsafe { crate::host::CHost::new(short.as_ptr()) }.expect("a minor-10 host");
    assert_eq!(h.selection(), boxes());
    assert_eq!(seen.vertex_calls.get(), 0, "past the end of its table");
}

// ------------------------------------------------------------------- tables

/// Every kind of column, an empty text cell, one that needs quoting in CSV,
/// and numbers a decimal form would round.
fn a_table() -> Table {
    Table::new("Areas, per region")
        .column(crate::api::Column::str(
            "Label",
            vec!["a".into(), "".into(), "b, \"c\"".into()],
        ))
        .column(crate::api::Column::i64(
            "Count",
            vec![i64::MIN, 0, i64::MAX],
        ))
        .column(crate::api::Column::f64("Area", vec![0.1 + 0.2, f64::NAN, -0.0]).unit("micron^2"))
}

/// What a plugin returns is what the host is handed: the title, and each
/// column whole in one call, in order, with its name and unit.
#[test]
fn a_table_crosses_a_column_a_call() {
    let _alone = alone();
    *TABLE.lock().unwrap() = None;
    LAST_KIND.store(u32::MAX, core::sync::atomic::Ordering::Relaxed);
    let s = recording_sink(core::mem::size_of::<FtSink>());
    let table = a_table();
    // SAFETY: the callbacks are real and the table outlives the call.
    let st = unsafe { write_outcome(&s, Outcome::Table(table.clone())) };
    assert_eq!(st, FtStatus::Ok);
    assert_eq!(
        LAST_KIND.load(core::sync::atomic::Ordering::Relaxed),
        FtOutcomeKind::Table.0
    );
    let got = TABLE.lock().unwrap().take().expect("no table crossed");
    assert!(got.ended, "the table was not ended");
    assert_eq!(got.calls, 3, "a column a call");
    assert_eq!(got.title, table.title);
    // `NaN != NaN`, so the columns are compared through their bits.
    assert_eq!(got.columns.len(), table.columns.len());
    for (a, b) in got.columns.iter().zip(&table.columns) {
        assert_eq!((&a.name, &a.unit), (&b.name, &b.unit));
        match (&a.data, &b.data) {
            (ColumnData::F64(x), ColumnData::F64(y)) => assert_eq!(
                x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            ),
            (x, y) => assert_eq!(x, y),
        }
    }
}

/// A table of no rows is a table — the measurement of nothing — and crosses
/// with no pointer read.
#[test]
fn a_table_of_no_rows_crosses() {
    let _alone = alone();
    *TABLE.lock().unwrap() = None;
    let s = recording_sink(core::mem::size_of::<FtSink>());
    let table = Table::new("Nothing found")
        .column(crate::api::Column::f64("Mean", Vec::new()))
        .column(crate::api::Column::str("Label", Vec::new()));
    // SAFETY: as above.
    let st = unsafe { write_outcome(&s, Outcome::Table(table.clone())) };
    assert_eq!(st, FtStatus::Ok);
    let got = TABLE.lock().unwrap().take().expect("no table crossed");
    assert_eq!(got.columns, table.columns);
}

/// A ragged table is the plugin's mistake, said in its own words before any
/// of it crosses.
#[test]
fn a_ragged_table_is_refused_before_it_crosses() {
    let _alone = alone();
    *TABLE.lock().unwrap() = None;
    let s = recording_sink(core::mem::size_of::<FtSink>());
    let ragged = Table::new("T")
        .column(crate::api::Column::i64("A", vec![1, 2]))
        .column(crate::api::Column::i64("B", vec![1]));
    crate::last_error::set("");
    // SAFETY: as above.
    let st = unsafe { write_outcome(&s, Outcome::Table(ragged)) };
    assert_eq!(st, FtStatus::BadArgument);
    assert!(TABLE.lock().unwrap().is_none(), "a ragged table crossed");
    let msg = unsafe { crate::last_error::get().as_str().unwrap_or("").to_string() };
    assert!(msg.contains("\"B\" has 1 values"), "{msg}");
}

/// A host from before tables is told nothing it cannot take, and the user is
/// told why the run did not work.
#[test]
fn a_host_too_old_for_tables_refuses_with_a_reason() {
    let _alone = alone();
    *TABLE.lock().unwrap() = None;
    let older = core::mem::offset_of!(FtSink, begin_table);
    let s = sink(older);
    crate::last_error::set("");
    // SAFETY: the callbacks are real; only the declared size is older.
    let st = unsafe { write_outcome(&s, Outcome::Table(a_table())) };
    assert_eq!(st, FtStatus::Unsupported);
    assert!(TABLE.lock().unwrap().is_none(), "the old host was called");
    let msg = unsafe { crate::last_error::get().as_str().unwrap_or("").to_string() };
    assert!(msg.contains("too old"), "unhelpful: {msg}");
    assert!(
        msg.contains("1.12"),
        "the message must name the version: {msg}"
    );
}

/// A sink the host allocated to the minor-11 layout is copied within it, and
/// its missing table callbacks stubbed rather than read from past the end.
#[test]
fn a_minor_11_sink_is_copied_within_what_the_host_allocated() {
    let _alone = alone();
    let declared = core::mem::offset_of!(FtSink, begin_table);
    let short = Exactly::holding(&sink(declared), declared);
    // SAFETY: the block holds a well-formed prefix of an `FtSink`.
    let copied = unsafe { sink_of(short.as_ptr()) }.expect("a minor-11 sink");
    assert_eq!(copied.struct_size as usize, declared);
    // SAFETY: `copied` is a fully initialised local.
    assert!(!unsafe { crate::abi::ft_covers!(&copied as *const FtSink, FtSink, end_table) });
    // The stubs refuse, rather than being whatever followed the allocation.
    // SAFETY: the stubs read none of their arguments.
    unsafe {
        let none = FtStr::EMPTY;
        assert_eq!(
            (copied.begin_table)(copied.ctx, none),
            FtStatus::Unsupported
        );
        let p = core::ptr::NonNull::dangling().as_ptr();
        assert_eq!(
            (copied.push_column_f64)(copied.ctx, none, none, p, 0),
            FtStatus::Unsupported
        );
        let p = core::ptr::NonNull::dangling().as_ptr();
        assert_eq!(
            (copied.push_column_i64)(copied.ctx, none, none, p, 0),
            FtStatus::Unsupported
        );
        let p = core::ptr::NonNull::dangling().as_ptr();
        assert_eq!(
            (copied.push_column_str)(copied.ctx, none, none, p, 0),
            FtStatus::Unsupported
        );
        assert_eq!((copied.end_table)(copied.ctx), FtStatus::Unsupported);
    }
    // SAFETY: `copied` is a valid sink for the call.
    let st = unsafe { write_outcome(&copied, Outcome::Table(a_table())) };
    assert_eq!(st, FtStatus::Unsupported);
}

/// A host that refuses `begin_table` hears nothing more of the table: no
/// column is pushed, and its status is the run's.
#[test]
fn a_refused_begin_table_sends_nothing_more() {
    let _alone = alone();
    unsafe extern "C" fn refuse(_c: *mut core::ffi::c_void, _t: FtStr) -> FtStatus {
        FtStatus::OutOfRange
    }
    *TABLE.lock().unwrap() = None;
    LAST_KIND.store(u32::MAX, core::sync::atomic::Ordering::Relaxed);
    let s = FtSink {
        begin_table: refuse,
        ..recording_sink(core::mem::size_of::<FtSink>())
    };
    // SAFETY: as above.
    let st = unsafe { write_outcome(&s, Outcome::Table(a_table())) };
    assert_eq!(st, FtStatus::OutOfRange);
    assert!(TABLE.lock().unwrap().is_none(), "a column was pushed");
    assert_eq!(
        LAST_KIND.load(core::sync::atomic::Ordering::Relaxed),
        u32::MAX,
        "a table that did not cross was asked to be shown"
    );
}

/// A host that refuses a column stops the table there: the columns before it
/// crossed, none after it is pushed, the table is not ended, and the
/// refusal is the run's status.
#[test]
fn a_refused_column_ends_the_table_there() {
    let _alone = alone();
    // The table's second column, its counts.
    unsafe extern "C" fn refuse(
        _c: *mut core::ffi::c_void,
        _n: FtStr,
        _u: FtStr,
        _v: *const i64,
        _l: u64,
    ) -> FtStatus {
        FtStatus::BadArgument
    }
    *TABLE.lock().unwrap() = None;
    LAST_KIND.store(u32::MAX, core::sync::atomic::Ordering::Relaxed);
    let s = FtSink {
        push_column_i64: refuse,
        ..recording_sink(core::mem::size_of::<FtSink>())
    };
    // SAFETY: as above.
    let st = unsafe { write_outcome(&s, Outcome::Table(a_table())) };
    assert_eq!(st, FtStatus::BadArgument);
    let got = TABLE.lock().unwrap().take().expect("the table was begun");
    let names: Vec<&str> = got.columns.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        names,
        ["Label"],
        "a column after the refused one was pushed"
    );
    assert_eq!(got.calls, 1);
    assert!(!got.ended, "a table refused a column was ended");
    assert_eq!(
        LAST_KIND.load(core::sync::atomic::Ordering::Relaxed),
        u32::MAX,
        "a table refused a column was asked to be shown"
    );
}

/// A host that refuses `end_table` is not then asked to show the table.
#[test]
fn a_refused_end_table_is_not_shown() {
    let _alone = alone();
    unsafe extern "C" fn refuse(_c: *mut core::ffi::c_void) -> FtStatus {
        FtStatus::BadArgument
    }
    *TABLE.lock().unwrap() = None;
    LAST_KIND.store(u32::MAX, core::sync::atomic::Ordering::Relaxed);
    let s = FtSink {
        end_table: refuse,
        ..recording_sink(core::mem::size_of::<FtSink>())
    };
    // SAFETY: as above.
    let st = unsafe { write_outcome(&s, Outcome::Table(a_table())) };
    assert_eq!(st, FtStatus::BadArgument);
    let got = TABLE.lock().unwrap().take().expect("the table was begun");
    assert_eq!(got.calls, 3, "every column crossed before the end");
    assert!(!got.ended);
    assert_eq!(
        LAST_KIND.load(core::sync::atomic::Ordering::Relaxed),
        u32::MAX,
        "a table whose end was refused was asked to be shown"
    );
}
