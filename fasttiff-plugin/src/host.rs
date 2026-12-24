//! The plugin's side of the host callbacks: an [`FtHost`] wearing the ordinary
//! [`HostContext`] trait, so plugin code never sees a raw pointer.

use crate::abi::*;
use crate::api::{
    ChannelView, DisplayMode, HostContext, HostContextExt, ImageInfo, ImageSpec, NativeBuf,
    NativeMut, Params, PixelType, Plane, PlaneRef, PluginError, Roi, Selection, Spacing, StackInfo,
    Vertex, ViewParams, VolumeMode, VolumeView,
};

/// Stands in for `stack_info` on a host too old to have it.
///
/// Answering `Unsupported` rather than filling in zeros: a plugin cannot tell
/// "this file states no calibration" from "this host cannot tell me", and the
/// difference decides whether a measurement is in microns or in pixels.
unsafe extern "C" fn no_stack_info(
    _ctx: *mut core::ffi::c_void,
    _out: *mut FtStackInfo,
) -> FtStatus {
    FtStatus::Unsupported
}

/// Stands in for `stack_string` on a host too old to have it.
unsafe extern "C" fn no_stack_string(
    _ctx: *mut core::ffi::c_void,
    _which: u32,
    _index: u64,
) -> FtStr {
    FtStr::EMPTY
}

/// Stands in for `selection_count` on a host too old to have it.
///
/// Zero, which is not a lie: a host that offers no selection tool has no
/// regions, and the api already reads an empty selection as the whole frame.
/// The difference from `stack_info` — where a missing callback answers
/// `Unsupported` rather than zeros — is that there a zero would be mistaken
/// for a measurement, and here it is the truth.
unsafe extern "C" fn no_selection_count(_ctx: *mut core::ffi::c_void) -> u64 {
    0
}

/// Stands in for `selection_roi` on a host too old to have it. Never reached:
/// A host that predates the dialog being re-asked holds no pending values,
/// which is also what every host reports outside `params`.
unsafe extern "C" fn no_param_count(_ctx: *mut core::ffi::c_void) -> u64 {
    0
}

/// Never reached through a sound caller, for the same reason as
/// `no_selection_roi`: `no_param_count` says there are none.
unsafe extern "C" fn no_param_value(
    _ctx: *mut core::ffi::c_void,
    _index: u64,
    _out: *mut crate::abi::FtValue,
) -> FtStatus {
    FtStatus::OutOfRange
}

/// `no_selection_count` says there are none.
unsafe extern "C" fn no_selection_roi(
    _ctx: *mut core::ffi::c_void,
    _index: u64,
    _out: *mut FtRoi,
) -> FtStatus {
    FtStatus::Unsupported
}

/// Stands in for `channel_lut` on a host too old to have it: there are no
/// tables, which a plugin reads as an empty `luts`, exactly what such a host
/// always handed over.
unsafe extern "C" fn no_channel_lut(
    _ctx: *mut core::ffi::c_void,
    _index: u64,
    _out: *mut u8,
    _cap: u64,
) -> FtStatus {
    FtStatus::OutOfRange
}

/// Stands in for `animating` on a host too old to have it: such a host has no
/// animations, so none of this plugin's is running, which is what 0 says.
unsafe extern "C" fn no_animating(_ctx: *mut core::ffi::c_void) -> u32 {
    0
}

/// Stands in for `read_plane_native` on a host too old to have it:
/// `Unsupported`, which the contract says a plugin answers by reading the
/// plane as `f32` and narrowing it. `CHost` does, so it gets the same values
/// either way and only the cost differs. Writes nothing.
unsafe extern "C" fn no_read_plane_native(
    _ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
    _out: *mut core::ffi::c_void,
    _cap_bytes: u64,
) -> FtStatus {
    FtStatus::Unsupported
}

/// Stands in for `read_plane_f64` on a host too old to have it:
/// `Unsupported`, which the contract says a plugin answers by reading the
/// plane as `f32` and widening it. `CHost` does. Writes nothing.
unsafe extern "C" fn no_read_plane_f64(
    _ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
    _out: *mut f64,
    _cap: u64,
) -> FtStatus {
    FtStatus::Unsupported
}

/// Stands in for `check_plane` on a host too old to have it: `Unsupported`,
/// the host cannot tell, which leaves a plane the file cannot hold to be
/// refused by the read.
unsafe extern "C" fn no_check_plane(
    _ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
) -> FtStatus {
    FtStatus::Unsupported
}

/// Stands in for `selection_vertices` on a host too old to have it. Never
/// reached through a sound caller: such a host sends no region with
/// vertices, and `CHost` asks only a host whose table has the call.
unsafe extern "C" fn no_selection_vertices(
    _ctx: *mut core::ffi::c_void,
    _index: u64,
    _out: *mut i32,
    _cap: u64,
) -> FtStatus {
    FtStatus::Unsupported
}

/// Stands in for `read_region_native` on a host too old to have it:
/// `Unsupported`, which the contract says a plugin answers by reading the
/// whole plane and copying the box out. `CHost` does. Writes nothing.
unsafe extern "C" fn no_read_region_native(
    _ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
    _x: u32,
    _y: u32,
    _w: u32,
    _h: u32,
    _out: *mut core::ffi::c_void,
    _cap_bytes: u64,
) -> FtStatus {
    FtStatus::Unsupported
}

/// Stands in for `read_region_f32`, likewise.
unsafe extern "C" fn no_read_region_f32(
    _ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
    _x: u32,
    _y: u32,
    _w: u32,
    _h: u32,
    _out: *mut f32,
    _cap: u64,
) -> FtStatus {
    FtStatus::Unsupported
}

/// Stands in for `read_region_f64`, likewise.
unsafe extern "C" fn no_read_region_f64(
    _ctx: *mut core::ffi::c_void,
    _c: u64,
    _z: u64,
    _t: u64,
    _x: u32,
    _y: u32,
    _w: u32,
    _h: u32,
    _out: *mut f64,
    _cap: u64,
) -> FtStatus {
    FtStatus::Unsupported
}

/// More regions than anyone draws, so a host answering nonsense cannot make a
/// plugin allocate without bound before it has looked at a single one.
const MAX_REGIONS: u64 = 4096;

/// More vertices than one region drawn or traced by hand has, for the same
/// reason: a million, 8 MiB of them. A region with more is read as its box,
/// as a shape this plugin does not know is, and the host's log says so.
const MAX_VERTICES: u32 = 1 << 20;

/// More colour tables than any stack has channels, for the same reason.
const MAX_LUTS: u64 = 1024;

/// The host's callback table, copied into a value this plugin may safely hold.
///
/// [`FtHost`] grows, so a host built against an earlier minor allocates fewer
/// bytes than this plugin's `FtHost` has. Reading one as a whole — `*host`, or
/// `&*host` — is then a load past the end of the host's allocation, undefined
/// behaviour before a single field has been looked at. So it is a byte copy
/// bounded by what the host says it allocated, with the fields the copy did not
/// reach filled in with stubs.
///
/// Stubs, not `zeroed()`: every field past the prologue is a function pointer,
/// and a null function pointer is not a valid one whether or not it is ever
/// called. Writing the uncovered suffix explicitly is what makes the value
/// initialised.
///
/// The host's own `struct_size` is copied rather than replaced, so
/// `ft_covers!` on the result still asks about the host.
///
/// # Safety
/// `host` must point at a table the host allocated, valid for its own declared
/// size, for the duration of the call.
pub unsafe fn host_of(host: *const FtHost) -> Result<FtHost, FtStatus> {
    // `covers` reads only the four-byte prologue. The obvious spelling — copy
    // the table, then look at its `struct_size` — is the very bug this
    // prevents: the copy reads `size_of::<FtHost>()` bytes out of a shorter
    // allocation, so the check meant to prevent that has already been
    // overtaken by it.
    if !crate::abi::covers(host, FtHost::CORE) {
        crate::last_error::set(
            "the host's callback table is too small to be a FastTIFF plugin host",
        );
        return Err(FtStatus::BadArgument);
    }
    let declared = crate::abi::declared_size(host) as usize;
    let mut buf = core::mem::MaybeUninit::<FtHost>::uninit();
    core::ptr::copy_nonoverlapping(
        host.cast::<u8>(),
        buf.as_mut_ptr().cast::<u8>(),
        declared.min(core::mem::size_of::<FtHost>()),
    );
    // Field by field rather than in the pairs they were appended in: a field
    // the copy reached only halfway is covered by neither, and checking each
    // one separately is what guarantees every byte is written.
    //
    // Nothing at compile time ties this list to the table. An append has to
    // move the ABI crate's last-field assertion
    // (`offset_of!(FtHost, read_region_f64) + p == size_of`) and bump
    // `ABI_MINOR` beside it, which is the reminder to add a line here; what
    // catches a line forgotten is a Miri test of a host that ends before the
    // new field, as `a_host_ending_inside_its_last_field_is_stubbed` is for
    // `read_region_f64`. Without the line, `assume_init` below reads the
    // field uninitialised, which only Miri reports.
    let p = buf.as_mut_ptr();
    if !crate::abi::ft_covers!(host, FtHost, stack_info) {
        core::ptr::addr_of_mut!((*p).stack_info).write(no_stack_info);
    }
    if !crate::abi::ft_covers!(host, FtHost, stack_string) {
        core::ptr::addr_of_mut!((*p).stack_string).write(no_stack_string);
    }
    if !crate::abi::ft_covers!(host, FtHost, selection_count) {
        core::ptr::addr_of_mut!((*p).selection_count).write(no_selection_count);
    }
    if !crate::abi::ft_covers!(host, FtHost, param_count) {
        core::ptr::addr_of_mut!((*p).param_count).write(no_param_count);
    }
    if !crate::abi::ft_covers!(host, FtHost, param_value) {
        core::ptr::addr_of_mut!((*p).param_value).write(no_param_value);
    }
    if !crate::abi::ft_covers!(host, FtHost, selection_roi) {
        core::ptr::addr_of_mut!((*p).selection_roi).write(no_selection_roi);
    }
    if !crate::abi::ft_covers!(host, FtHost, channel_lut) {
        core::ptr::addr_of_mut!((*p).channel_lut).write(no_channel_lut);
    }
    if !crate::abi::ft_covers!(host, FtHost, animating) {
        core::ptr::addr_of_mut!((*p).animating).write(no_animating);
    }
    if !crate::abi::ft_covers!(host, FtHost, read_plane_native) {
        core::ptr::addr_of_mut!((*p).read_plane_native).write(no_read_plane_native);
    }
    if !crate::abi::ft_covers!(host, FtHost, read_plane_f64) {
        core::ptr::addr_of_mut!((*p).read_plane_f64).write(no_read_plane_f64);
    }
    if !crate::abi::ft_covers!(host, FtHost, check_plane) {
        core::ptr::addr_of_mut!((*p).check_plane).write(no_check_plane);
    }
    if !crate::abi::ft_covers!(host, FtHost, selection_vertices) {
        core::ptr::addr_of_mut!((*p).selection_vertices).write(no_selection_vertices);
    }
    if !crate::abi::ft_covers!(host, FtHost, read_region_native) {
        core::ptr::addr_of_mut!((*p).read_region_native).write(no_read_region_native);
    }
    if !crate::abi::ft_covers!(host, FtHost, read_region_f32) {
        core::ptr::addr_of_mut!((*p).read_region_f32).write(no_read_region_f32);
    }
    if !crate::abi::ft_covers!(host, FtHost, read_region_f64) {
        core::ptr::addr_of_mut!((*p).read_region_f64).write(no_read_region_f64);
    }
    Ok(buf.assume_init())
}

/// A [`HostContext`] backed by the host's C callbacks.
pub struct CHost {
    host: FtHost,
    image: ImageInfo,
    frame_axis_is_z: bool,
    view: ViewParams,
    info: StackInfo,
    /// Snapshotted with everything else, because that is what it is: the host
    /// re-runs the plugin when the regions change rather than changing them
    /// under a call that is already going.
    selection: Vec<Roi>,
    /// What the dialog holds while `params` is being asked. Empty otherwise.
    pending: Params,
    /// Whether one of this plugin's animations is running, as of the call.
    animating: bool,
    /// Whether to ask the host for planes in their own type: its table has
    /// `read_plane_native`, which a host of minor 8 or older does not, and
    /// the stack's type is one this plugin knows.
    has_native: bool,
    /// Whether to ask the host for planes as `f64`: its table has
    /// `read_plane_f64`, which a host of minor 9 or older does not.
    has_f64: bool,
    /// Whether to ask the host if a plane can be read before a buffer is
    /// grown for it: its table has `check_plane`, which a host of minor 9
    /// or older does not.
    has_check: bool,
    /// A plane as `f32`, for a read the host cannot answer in the type asked
    /// for: read here, then narrowed into the plugin's buffer, or widened
    /// into it for an `f64` read. Kept for the run, so a run over an older
    /// host allocates it once, not once a plane; empty until the first such
    /// read.
    narrowing: Vec<f32>,
    /// A plane as `f64`, for a native read in a wide lane the host cannot
    /// answer: read here, then narrowed. Kept for the run, like `narrowing`.
    widened: Vec<f64>,
    /// Whether to ask the host for a box of a plane: its table has the
    /// region reads, which a host of minor 10 or older does not. Without
    /// them, or answered `Unsupported`, a region read is the plane read whole
    /// — into `narrowing`, `widened` or `whole` — and the box copied out.
    has_regions: bool,
    /// A plane in the stack's own type, for a native region read the host
    /// cannot answer. Kept for the run, like `narrowing`.
    whole: NativeBuf,
    /// Where a result goes while the run is still going: the sink the run
    /// was handed, which takes a plane at a time whenever it is pushed. `None`
    /// outside a run — a dialog has no result to stream.
    sink: Option<FtSink>,
}

impl CHost {
    /// Let the plugin hand its result over through `sink` as it makes it,
    /// rather than all at once when the run returns.
    ///
    /// The C contract has always allowed this — the only rule is that the
    /// result is declared before its first plane — and a plugin's memory is
    /// what it saves: a registration that rewrites a recording no longer has
    /// to hold the recording's worth of result to give it back.
    ///
    /// # Safety
    /// `sink` must be the run's own sink (a copy made by `sink_of`), whose
    /// callbacks and context stay valid for the lifetime of this value.
    pub unsafe fn with_sink(mut self, sink: FtSink) -> CHost {
        self.sink = Some(sink);
        self
    }
    /// Build from the host's table, reading everything that is snapshot-shaped
    /// once so a plugin's repeated `image()` calls do not cross the boundary.
    ///
    /// # Safety
    /// `host` must point at a valid `FtHost` whose callbacks remain valid for
    /// the lifetime of the returned value.
    pub unsafe fn new(host: *const FtHost) -> Result<CHost, FtStatus> {
        // Only the *core* is required, not the whole table. Requiring all of
        // it would refuse a host that merely predates a callback this plugin
        // might not even use, which is the opposite of what `struct_size` is
        // for. Each optional callback is checked before it is called.
        //
        // `covers` reads only the four-byte prologue. The obvious spelling —
        // copy the table, then look at its `struct_size` — is undefined
        // behaviour when the host is older: the copy reads
        // `size_of::<FtHost>()` bytes out of a shorter allocation, so the check
        // meant to prevent that has already been overtaken by it.
        let h = host_of(host)?;
        // Asked of the copy, which carries the host's own declared size — so
        // these still say what the *host* has, not what this plugin has.
        //
        // `stack_string` decides both metadata callbacks: they were appended
        // together, and a host with only the first of them is not one this
        // plugin has any reason to trust the calibration of.
        let has_metadata = crate::abi::ft_covers!(&h as *const FtHost, FtHost, stack_string);
        // Likewise the later of the selection pair.
        let has_selection = crate::abi::ft_covers!(&h as *const FtHost, FtHost, selection_roi);

        let mut ii = core::mem::zeroed::<FtImageInfo>();
        ii.struct_size = core::mem::size_of::<FtImageInfo>() as u32;
        if (h.image_info)(h.ctx, &mut ii) != FtStatus::Ok {
            return Err(FtStatus::Error);
        }
        // Asked once here, which spares every plane of the run a call an
        // older host's stub can only refuse. And only for a type this plugin
        // knows: a newer host's type is read below as `U16`, and asked for
        // its own samples the host would write those, of another size.
        let has_native = crate::abi::ft_covers!(&h as *const FtHost, FtHost, read_plane_native)
            && matches!(
                ii.pixel_type,
                FtPixelType::U8
                    | FtPixelType::U16
                    | FtPixelType::I16
                    | FtPixelType::F32
                    | FtPixelType::U32
                    | FtPixelType::I32
                    | FtPixelType::F64
            );
        let has_f64 = crate::abi::ft_covers!(&h as *const FtHost, FtHost, read_plane_f64);
        let has_check = crate::abi::ft_covers!(&h as *const FtHost, FtHost, check_plane);
        // The three reads were appended together, so the last decides.
        let has_regions = crate::abi::ft_covers!(&h as *const FtHost, FtHost, read_region_f64);
        let mut vp = core::mem::zeroed::<FtViewParams>();
        vp.struct_size = core::mem::size_of::<FtViewParams>() as u32;
        if (h.view_params)(h.ctx, &mut vp) != FtStatus::Ok {
            return Err(FtStatus::Error);
        }

        let mut channels = Vec::new();
        for i in 0..vp.shown_channels.min(64) {
            let mut cv = FtChannelView {
                // Ours to declare: the host writes only this many bytes.
                struct_size: core::mem::size_of::<FtChannelView>() as u32,
                _pad0: 0,
                min: 0.0,
                max: 0.0,
                enabled: 0,
                _pad: 0,
            };
            if (h.channel_view)(h.ctx, i, &mut cv) == FtStatus::Ok {
                channels.push(ChannelView {
                    min: cv.min,
                    max: cv.max,
                    enabled: cv.enabled != 0,
                });
            }
        }

        // The tables the channels are drawn with. Through the copy, so a host
        // that predates them answers through the stub with none.
        let mut luts = Vec::new();
        for i in 0..MAX_LUTS {
            let mut lut: crate::api::Lut = [[0; 3]; 256];
            // `Lut` is 256 `[u8; 3]`, which is 768 contiguous bytes in red,
            // green, blue order — the layout the host writes.
            let st = (h.channel_lut)(
                h.ctx,
                i,
                lut.as_mut_ptr().cast::<u8>(),
                core::mem::size_of_val(&lut) as u64,
            );
            if st != FtStatus::Ok {
                break;
            }
            luts.push(lut);
        }

        let name = (h.stack_name)(h.ctx).as_str().unwrap_or("").to_string();
        let path = (h.stack_path)(h.ctx).as_str().unwrap_or("").to_string();

        // The file's own units. A plugin that measures anything is quietly
        // wrong without these, so they are read up front with everything else
        // rather than left to a callback a plugin might not know to call.
        //
        // A host too old to have them leaves every field `None`, which is the
        // honest answer — the same one a file that states no calibration gives.
        let mut si = core::mem::zeroed::<FtStackInfo>();
        si.struct_size = core::mem::size_of::<FtStackInfo>() as u32;
        let has_meta = has_metadata && (h.stack_info)(h.ctx, &mut si) == FtStatus::Ok;
        let opt = |flag: u32, v: f64| (has_meta && si.present & flag != 0).then_some(v);
        let string = |which: u32| {
            if !has_metadata {
                return None;
            }
            let s = (h.stack_string)(h.ctx, which, 0).as_str().unwrap_or("");
            (!s.is_empty()).then(|| s.to_string())
        };
        // Every channel's name, gaps included: an unnamed channel between two
        // named ones keeps its place. This stopped at the first empty name,
        // so a file naming only its second channel arrived with no names at
        // all. An empty string is what the host answers both for "unnamed"
        // and for "past the end", so trailing ones are dropped — the api
        // documents the list may be shorter than the channels.
        let mut channel_names = Vec::new();
        for i in 0..if has_metadata {
            ii.channels.min(1024)
        } else {
            0
        } {
            let n = (h.stack_string)(h.ctx, FT_STRING_CHANNEL_NAME, i)
                .as_str()
                .unwrap_or("");
            channel_names.push(n.to_string());
        }
        while channel_names.last().is_some_and(|n| n.is_empty()) {
            channel_names.pop();
        }

        // The regions the plot is a function of. Read here with the rest of
        // the run's inputs so a plugin sees one consistent set for the whole
        // call, however many times it asks.
        let mut selection = Vec::new();
        let has_vertices = crate::abi::ft_covers!(&h as *const FtHost, FtHost, selection_vertices);
        if has_selection {
            let n = (h.selection_count)(h.ctx).min(MAX_REGIONS);
            for i in 0..n {
                let mut r = core::mem::zeroed::<FtRoi>();
                // Ours to declare: the host writes only this many bytes.
                r.struct_size = core::mem::size_of::<FtRoi>() as u32;
                if (h.selection_roi)(h.ctx, i, &mut r) != FtStatus::Ok {
                    break;
                }
                // A record of no extent, or one past the `i32` coordinate
                // range, is not a region the api can build, so it is dropped
                // here. FastTIFF sends no record of no extent: a region with
                // no pixel on the image comes as a 1x1 box past the image's
                // corner, so the regions keep the host's numbering.
                let (Ok(x), Ok(y)) = (i32::try_from(r.x), i32::try_from(r.y)) else {
                    continue;
                };
                // A shape with vertices is rebuilt from them, and so is an
                // ellipse sent with its corners, which reaches above or left
                // of the image. One whose vertices cannot be had, and a
                // shape from a newer host, are their box: the only thing
                // this plugin can honestly use, and that is a rect. A host
                // without `selection_vertices` sends no shape with vertices,
                // but one sending a new number anyway is read by that rule
                // too.
                let roi = match r.shape {
                    FT_SHAPE_ELLIPSE if r.vertex_count == 0 => Roi::ellipse(x, y, r.w, r.h),
                    FT_SHAPE_ELLIPSE | FT_SHAPE_POLYGON | FT_SHAPE_POLYLINE | FT_SHAPE_POINTS
                        if has_vertices =>
                    {
                        vertex_roi(&h, i, &r).or_else(|| Roi::rect(x, y, r.w, r.h))
                    }
                    _ => Roi::rect(x, y, r.w, r.h),
                };
                selection.extend(roi);
            }
        }

        // The dialog values, if this is a `params` call and the host
        // re-asks. Read here rather than on demand because the trait lends a
        // reference to them: the strings inside an `FtValue` belong to the
        // host and are valid only for the length of the call that produced
        // them, so they are copied now or not at all.
        let mut pending = Params::new();
        if crate::abi::ft_covers!(&h as *const FtHost, FtHost, param_value) {
            let count = (h.param_count)(h.ctx).min(4096);
            for i in 0..count {
                let mut v = core::mem::zeroed::<crate::abi::FtValue>();
                v.struct_size = core::mem::size_of::<crate::abi::FtValue>() as u32;
                if (h.param_value)(h.ctx, i, &mut v) != FtStatus::Ok {
                    break;
                }
                if let Some((key, value)) = crate::marshal::value_from_c(&v) {
                    pending.set(key, value);
                }
            }
        }

        // Through the copy, so a host that predates animations answers through
        // the stub: none is running.
        let animating = (h.animating)(h.ctx) != 0;

        Ok(CHost {
            frame_axis_is_z: has_meta && si.present & FT_FRAME_AXIS_IS_Z != 0,
            pending,
            animating,
            has_native,
            has_f64,
            has_check,
            narrowing: Vec::new(),
            widened: Vec::new(),
            has_regions,
            whole: NativeBuf::new(),
            sink: None,
            selection,
            image: ImageInfo {
                width: ii.width,
                height: ii.height,
                channels: ii.channels as usize,
                slices: ii.slices as usize,
                frames: ii.frames as usize,
                samples_per_pixel: ii.samples_per_pixel as u16,
                // A type from a host newer than this plugin is read as
                // `U16`, as it always was; `has_native` keeps such a stack
                // from being asked for its own samples, which are not those.
                pixel_type: match ii.pixel_type {
                    FtPixelType::U8 => PixelType::U8,
                    FtPixelType::I16 => PixelType::I16,
                    FtPixelType::F32 => PixelType::F32,
                    FtPixelType::U32 => PixelType::U32,
                    FtPixelType::I32 => PixelType::I32,
                    FtPixelType::F64 => PixelType::F64,
                    _ => PixelType::U16,
                },
            },
            view: ViewParams {
                frame_index: vp.frame_index as usize,
                volume_view: vp.volume_view != 0,
                channels,
                luts,
                volume: VolumeView {
                    mode: match vp.volume_mode {
                        1 => VolumeMode::Dvr,
                        2 => VolumeMode::Surface,
                        _ => VolumeMode::Mip,
                    },
                    density: vp.density,
                    iso: vp.iso,
                    eye: vp.eye,
                    forward: vp.forward,
                    up: vp.up,
                    right: vp.right,
                },
            },
            info: StackInfo {
                name,
                path: if path.is_empty() { None } else { Some(path) },
                mode: match si.mode {
                    1 => DisplayMode::Composite,
                    2 => DisplayMode::Color,
                    _ => DisplayMode::Grayscale,
                },
                unit: string(FT_STRING_UNIT),
                spacing: Spacing {
                    x: opt(FT_HAS_SPACING_X, si.spacing_x),
                    y: opt(FT_HAS_SPACING_Y, si.spacing_y),
                    z: opt(FT_HAS_SPACING_Z, si.spacing_z),
                },
                frame_interval_s: opt(FT_HAS_FRAME_INTERVAL, si.frame_interval_s),
                channel_names,
                calibration: (has_meta && si.present & FT_HAS_CALIBRATION != 0)
                    .then_some((si.calibration_offset, si.calibration_scale)),
                description: string(FT_STRING_DESCRIPTION),
            },
            host: h,
        })
    }

    /// Whether native reads go to the host, as the probe in [`CHost::new`]
    /// decided. Only a test can tell otherwise: a host without the call
    /// answers through `host_of`'s stub, which refuses, and the read falls
    /// back to the same `f32` narrowed either way — the probe only spares
    /// every plane that call.
    #[cfg(test)]
    pub(crate) fn asks_natively(&self) -> bool {
        self.has_native
    }

    /// Whether `f64` reads go to the host, likewise.
    #[cfg(test)]
    pub(crate) fn asks_for_f64(&self) -> bool {
        self.has_f64
    }

    /// Whether region reads go to the host, likewise.
    #[cfg(test)]
    pub(crate) fn asks_for_regions(&self) -> bool {
        self.has_regions
    }
}

/// Region `index`, of shape `r.shape` — a polygon, a polyline or points, or
/// an ellipse sent as its box's two corners — rebuilt from the vertices the
/// host gives for it; `None` when they cannot be had, which the host's log
/// is told, and the caller reads the region as its box.
///
/// # Safety
/// `h` must be the host's table, as `host_of` copied it, whose callbacks and
/// context are valid for the call.
unsafe fn vertex_roi(h: &FtHost, index: u64, r: &FtRoi) -> Option<Roi> {
    let refuse = |why: &str| {
        let message = format!("region {index} is measured as its bounding box: {why}");
        // SAFETY: the host's callback, with its own context, and a string
        // borrowed for the call.
        unsafe { (h.log)(h.ctx, FtStr::from_str(&message)) };
        None
    };
    if r.vertex_count == 0 {
        return refuse("the host gave a shape with vertices and none of them");
    }
    if r.vertex_count > MAX_VERTICES {
        return refuse(&format!(
            "its {} vertices are more than {MAX_VERTICES}, the most this plugin takes",
            r.vertex_count
        ));
    }
    let n = 2 * r.vertex_count as usize;
    let mut flat: Vec<i32> = Vec::new();
    if flat.try_reserve_exact(n).is_err() {
        return refuse("its vertices are more than this process can allocate");
    }
    flat.resize(n, 0);
    // SAFETY: `flat` is a live, aligned, initialised buffer of `n` `i32`s,
    // borrowed for the call; the host writes within the `cap` it is told and
    // keeps no pointer past the return.
    let st = unsafe { (h.selection_vertices)(h.ctx, index, flat.as_mut_ptr(), n as u64) };
    if st != FtStatus::Ok {
        return refuse(&format!("the host did not give its vertices ({st:?})"));
    }
    let vertices: Vec<Vertex> = flat
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[x, y]| (x, y))
        .collect();
    if r.shape == FT_SHAPE_ELLIPSE {
        let &[(x0, y0), (x1, y1)] = &vertices[..] else {
            return refuse("an ellipse comes as the two corners of its box, and it did not");
        };
        let extent = |a: i32, b: i32| u32::try_from(i64::from(b) - i64::from(a)).ok();
        return extent(x0, x1)
            .zip(extent(y0, y1))
            .and_then(|(w, h)| Roi::ellipse(x0, y0, w, h))
            .or_else(|| refuse("its corners are not those of a box"));
    }
    let roi = match r.shape {
        FT_SHAPE_POLYGON => Roi::polygon(vertices),
        FT_SHAPE_POLYLINE => Roi::polyline(vertices, r.line_width),
        _ => Roi::points(vertices),
    };
    roi.or_else(|| refuse("its vertices are too few for its shape"))
}

impl HostContext for CHost {
    fn frame_axis_is_z(&self) -> bool {
        self.frame_axis_is_z
    }
    fn pending_params(&self) -> &Params {
        &self.pending
    }

    fn image(&self) -> ImageInfo {
        self.image
    }

    fn view(&self) -> &ViewParams {
        &self.view
    }

    fn stack_info(&self) -> &StackInfo {
        &self.info
    }

    // The plugin's own slice goes to the host as it is: no clearing, no
    // resizing, no buffer of this crate's in between. The host writes every
    // sample of it and never reads what it held (`FtHost::read_plane_f32`),
    // so what the plugin left in it from the last plane does not matter, and
    // a `HostContextExt` read sizes it once per run rather than once per
    // plane.
    //
    // `check_plane` asks the host whether a plane can be read before a `Vec`
    // read grows a buffer for it: a damaged header claiming billions of
    // samples is refused there, and nothing is allocated. A host without the
    // call (older than minor 10), or one answering `Unsupported`, cannot
    // tell, and the answer is the provided `check_plane`'s: a plane outside
    // `image()` is out of range, any other is frame 0's header's length, as
    // it always was, with the refusal left to the read.
    fn check_plane(&self, plane: Plane) -> Result<usize, PluginError> {
        let n = self.image.plane_len();
        let outside =
            || PluginError::OutOfRange(format!("plane (c{}, z{}, t{})", plane.c, plane.z, plane.t));
        let in_stack = || {
            if self.image.contains(plane.c, plane.z, plane.t) {
                Ok(n)
            } else {
                Err(outside())
            }
        };
        if !self.has_check {
            return in_stack();
        }
        // SAFETY: the host's callback, called with its own context.
        let st = unsafe {
            (self.host.check_plane)(
                self.host.ctx,
                plane.c as u64,
                plane.z as u64,
                plane.t as u64,
            )
        };
        match st {
            FtStatus::Ok => Ok(n),
            FtStatus::Unsupported => in_stack(),
            FtStatus::OutOfRange => Err(outside()),
            other => Err(PluginError::failed(format!(
                "the host cannot read plane (c{}, z{}, t{}) from this file: {other:?}",
                plane.c, plane.z, plane.t
            ))),
        }
    }

    fn read_plane_u16_into(&mut self, plane: Plane, out: &mut [u16]) -> Result<(), PluginError> {
        fits_plane(out.len(), self.image.plane_len(), plane)?;
        // SAFETY: `out` is a live, aligned slice of exactly the plane's
        // `u16`s, initialised as every slice is, and it stays borrowed for
        // the call; the host writes within the `cap` it is told and keeps no
        // pointer past the return.
        let st = unsafe {
            (self.host.read_plane_u16)(
                self.host.ctx,
                plane.c as u64,
                plane.z as u64,
                plane.t as u64,
                out.as_mut_ptr(),
                out.len() as u64,
            )
        };
        status_to_result(st, plane)
    }

    fn read_plane_f32_into(&mut self, plane: Plane, out: &mut [f32]) -> Result<(), PluginError> {
        fits_plane(out.len(), self.image.plane_len(), plane)?;
        // SAFETY: as above, for `f32`.
        let st = unsafe {
            (self.host.read_plane_f32)(
                self.host.ctx,
                plane.c as u64,
                plane.z as u64,
                plane.t as u64,
                out.as_mut_ptr(),
                out.len() as u64,
            )
        };
        status_to_result(st, plane)
    }

    // The plugin's slice goes to the host as it is, as for the `f32` read. A
    // host without the call — older than minor 10, so stubbed by `host_of`
    // and known from `has_f64` — or one answering `Unsupported` is read as
    // `f32` into the buffer kept for the run and widened: what the ABI says
    // a plugin does then, and all such a host can give.
    fn read_plane_f64_into(&mut self, plane: Plane, out: &mut [f64]) -> Result<(), PluginError> {
        fits_plane(out.len(), self.image.plane_len(), plane)?;
        if self.has_f64 {
            // SAFETY: as above, for `f64`.
            let st = unsafe {
                (self.host.read_plane_f64)(
                    self.host.ctx,
                    plane.c as u64,
                    plane.z as u64,
                    plane.t as u64,
                    out.as_mut_ptr(),
                    out.len() as u64,
                )
            };
            if st != FtStatus::Unsupported {
                return status_to_result(st, plane);
            }
        }
        let mut values = core::mem::take(&mut self.narrowing);
        let read = self.read_widened(plane, &mut values, out);
        self.narrowing = values;
        read
    }

    // The plugin's slice goes to the host as it is, as for the reads above;
    // only its lane decides the sample size the host is told about. A host
    // without the call — older than minor 9, so stubbed by `host_of` and
    // known from `has_native` — or one answering `Unsupported` is read in
    // the file's units and narrowed, into a buffer kept for the run: as
    // `f32`, or as `f64` for the wide lanes, which `f32` would round. That is
    // what the ABI says a plugin does then, and for the stack's own type the
    // same values.
    fn read_plane_native(
        &mut self,
        plane: Plane,
        mut out: NativeMut<'_>,
    ) -> Result<(), PluginError> {
        out.fits(&self.image, plane)?;
        if self.has_native {
            let (at, bytes) = lent(&mut out);
            // SAFETY: `at` starts a live slice of exactly the plane's
            // samples, in the lane of the stack's type (`fits` checked both),
            // so it is non-null, aligned for that type's sample, initialised
            // and `bytes` long; it stays borrowed for the call, and the host
            // writes within the `cap_bytes` it is told and keeps no pointer
            // past the return.
            let st = unsafe {
                (self.host.read_plane_native)(
                    self.host.ctx,
                    plane.c as u64,
                    plane.z as u64,
                    plane.t as u64,
                    at,
                    bytes as u64,
                )
            };
            if st != FtStatus::Unsupported {
                return status_to_result(st, plane);
            }
        }
        if out.is_wide() {
            let mut values = core::mem::take(&mut self.widened);
            let read = self.read_narrowed_f64(plane, &mut values, &mut out);
            self.widened = values;
            return read;
        }
        let mut values = core::mem::take(&mut self.narrowing);
        let read = self.read_narrowed(plane, &mut values, &mut out);
        self.narrowing = values;
        read
    }

    // A box of a plane. The host is asked for just the box when its table has
    // the call — minor 11 and later, known from `has_regions` — and decodes
    // only the strips or tiles under it. One without it, or answering
    // `Unsupported`, is read for the whole plane, into the buffer kept for
    // the run, and the box copied out: what the ABI says a plugin does then,
    // and the same values at the plane's cost.
    fn read_region_f32_into(
        &mut self,
        plane: Plane,
        region: (u32, u32, u32, u32),
        out: &mut [f32],
    ) -> Result<(), PluginError> {
        self.image.fits_region(plane, region, out.len())?;
        if self.has_regions {
            let (x, y, w, h) = region;
            // SAFETY: `out` is a live, aligned slice of exactly the box's
            // `f32`s, initialised as every slice is, borrowed for the call;
            // the host writes within the `cap` it is told and keeps no
            // pointer past the return.
            let st = unsafe {
                (self.host.read_region_f32)(
                    self.host.ctx,
                    plane.c as u64,
                    plane.z as u64,
                    plane.t as u64,
                    x,
                    y,
                    w,
                    h,
                    out.as_mut_ptr(),
                    out.len() as u64,
                )
            };
            if st != FtStatus::Unsupported {
                return status_to_result(st, plane);
            }
        }
        let mut whole = core::mem::take(&mut self.narrowing);
        let read = plane_sized(&mut whole, self.image.plane_len())
            .and_then(|()| self.read_plane_f32_into(plane, &mut whole));
        let read = read.and_then(|()| self.image.copy_region(&whole, region, out));
        self.narrowing = whole;
        read
    }

    fn read_region_f64_into(
        &mut self,
        plane: Plane,
        region: (u32, u32, u32, u32),
        out: &mut [f64],
    ) -> Result<(), PluginError> {
        self.image.fits_region(plane, region, out.len())?;
        if self.has_regions {
            let (x, y, w, h) = region;
            // SAFETY: as above, for `f64`.
            let st = unsafe {
                (self.host.read_region_f64)(
                    self.host.ctx,
                    plane.c as u64,
                    plane.z as u64,
                    plane.t as u64,
                    x,
                    y,
                    w,
                    h,
                    out.as_mut_ptr(),
                    out.len() as u64,
                )
            };
            if st != FtStatus::Unsupported {
                return status_to_result(st, plane);
            }
        }
        let mut whole = core::mem::take(&mut self.widened);
        let read = plane_sized(&mut whole, self.image.plane_len())
            .and_then(|()| self.read_plane_f64_into(plane, &mut whole));
        let read = read.and_then(|()| self.image.copy_region(&whole, region, out));
        self.widened = whole;
        read
    }

    // Asked of the host only for a type this plugin knows (`has_native`), as
    // a whole plane is: a newer host's type has samples of another size.
    fn read_region_native(
        &mut self,
        plane: Plane,
        region: (u32, u32, u32, u32),
        mut out: NativeMut<'_>,
    ) -> Result<(), PluginError> {
        out.fits_region(&self.image, plane, region)?;
        if self.has_regions && self.has_native {
            let (x, y, w, h) = region;
            let (at, bytes) = lent(&mut out);
            // SAFETY: `at` starts a live slice of exactly the box's samples,
            // in the lane of the stack's type (`fits_region` checked both),
            // so it is non-null, aligned for that type's sample, initialised
            // and `bytes` long; it stays borrowed for the call, and the host
            // writes within the `cap_bytes` it is told and keeps no pointer
            // past the return.
            let st = unsafe {
                (self.host.read_region_native)(
                    self.host.ctx,
                    plane.c as u64,
                    plane.z as u64,
                    plane.t as u64,
                    x,
                    y,
                    w,
                    h,
                    at,
                    bytes as u64,
                )
            };
            if st != FtStatus::Unsupported {
                return status_to_result(st, plane);
            }
        }
        let image = self.image;
        let mut whole = core::mem::take(&mut self.whole);
        let read = self
            .read_plane_native_buf(plane, &mut whole)
            .and_then(|from| copy_native_region(&image, from, region, &mut out));
        self.whole = whole;
        read
    }

    fn progress(&mut self, fraction: f32) -> bool {
        // SAFETY: the host's callback, called with its own context.
        unsafe { (self.host.progress)(self.host.ctx, fraction) != 0 }
    }

    fn selection(&self) -> Selection<'_> {
        &self.selection
    }

    fn animating(&self) -> bool {
        self.animating
    }

    fn log(&mut self, message: &str) {
        // SAFETY: the borrow outlives the call, which is all the contract asks.
        unsafe { (self.host.log)(self.host.ctx, FtStr::from_str(message)) }
    }

    /// During a run, always: every host has `begin_image` and `push_plane`
    /// in the core of its sink. Whether *it* writes the planes as they come or
    /// keeps them until the end is the host's business, not this plugin's —
    /// the plugin's memory is the same either way.
    fn streams_results(&self) -> bool {
        self.sink.is_some()
    }

    fn begin_image(&mut self, spec: &ImageSpec) -> Result<(), PluginError> {
        let Some(sink) = &self.sink else {
            return Err(PluginError::unsupported(
                "a result can only be streamed during a run",
            ));
        };
        // SAFETY: the run's sink, valid for as long as this host is (see
        // `with_sink`).
        let st = unsafe { crate::marshal::declare_image(sink, spec, spec.metadata.as_ref()) };
        sink_status(st, "declare the result")
    }

    fn push_plane(&mut self, plane: PlaneRef<'_>) -> Result<(), PluginError> {
        let Some(sink) = &self.sink else {
            return Err(PluginError::unsupported(
                "a result can only be streamed during a run",
            ));
        };
        // SAFETY: as above; `plane` is borrowed for the call, and the host
        // is done with it when the call returns.
        let st = unsafe { crate::marshal::push_plane(sink, plane) };
        sink_status(st, "take a plane of the result")
    }

    fn describe_image(&mut self, spec: &ImageSpec) -> Result<(), PluginError> {
        let Some(sink) = &self.sink else {
            return Err(PluginError::unsupported(
                "a result can only be streamed during a run",
            ));
        };
        // SAFETY: as above.
        let st = unsafe { crate::marshal::describe_image(sink, spec) };
        sink_status(st, "take the result's description")
    }

    fn set_result_luts(&mut self, luts: Vec<crate::api::Lut>) -> Result<(), PluginError> {
        let sink = self
            .sink
            .as_ref()
            .ok_or_else(|| PluginError::unsupported("no result sink"))?;
        // SAFETY: the run owns its sink and each LUT is borrowed for the call.
        sink_status(
            unsafe { crate::marshal::write_luts(sink, &luts) },
            "take the result's LUTs",
        )
    }

    fn finish_document(&mut self) -> Result<(), PluginError> {
        let sink = self
            .sink
            .as_ref()
            .ok_or_else(|| PluginError::unsupported("no result sink"))?;
        // SAFETY: sink_of installed a valid Unsupported stub on older hosts.
        sink_status(
            unsafe { (sink.finish_document)(sink.ctx) },
            "finish a result document",
        )
    }
}

impl CHost {
    /// `plane` as `f32` into `values`, made a plane long if it is not, then
    /// narrowed into `out`: a native read for a host that cannot answer one.
    /// `values` grows fallibly, once a run.
    fn read_narrowed(
        &mut self,
        plane: Plane,
        values: &mut Vec<f32>,
        out: &mut NativeMut<'_>,
    ) -> Result<(), PluginError> {
        plane_sized(values, self.image.plane_len())?;
        self.read_plane_f32_into(plane, values)?;
        out.narrow_from(self.image.pixel_type, values)
    }

    /// [`read_narrowed`](Self::read_narrowed) for a wide lane: `plane` as
    /// `f64`, then narrowed into `out`.
    fn read_narrowed_f64(
        &mut self,
        plane: Plane,
        values: &mut Vec<f64>,
        out: &mut NativeMut<'_>,
    ) -> Result<(), PluginError> {
        plane_sized(values, self.image.plane_len())?;
        self.read_plane_f64_into(plane, values)?;
        out.narrow_from_f64(self.image.pixel_type, values)
    }

    /// `plane` as `f32` into `values`, made a plane long if it is not, then
    /// widened into `out`: an `f64` read for a host that cannot answer one.
    fn read_widened(
        &mut self,
        plane: Plane,
        values: &mut Vec<f32>,
        out: &mut [f64],
    ) -> Result<(), PluginError> {
        plane_sized(values, self.image.plane_len())?;
        self.read_plane_f32_into(plane, values)?;
        for (o, &v) in out.iter_mut().zip(values.iter()) {
            *o = f64::from(v);
        }
        Ok(())
    }
}

/// Make `values` `n` long if it is not, growing it fallibly: a buffer kept
/// for the run, so it is sized once.
fn plane_sized<T: Copy + Default>(values: &mut Vec<T>, n: usize) -> Result<(), PluginError> {
    if values.len() != n {
        values.clear();
        values.try_reserve_exact(n).map_err(|_| {
            PluginError::failed(format!(
                "a plane of {n} samples is more than this process can allocate"
            ))
        })?;
        values.resize(n, T::default());
    }
    Ok(())
}

/// Where `out`'s samples start and how many bytes they take: what a native
/// read hands the host.
fn lent(out: &mut NativeMut<'_>) -> (*mut core::ffi::c_void, usize) {
    match out {
        NativeMut::U8(s) => (s.as_mut_ptr().cast(), core::mem::size_of_val(&**s)),
        NativeMut::U16(s) => (s.as_mut_ptr().cast(), core::mem::size_of_val(&**s)),
        NativeMut::F32(s) => (s.as_mut_ptr().cast(), core::mem::size_of_val(&**s)),
        NativeMut::U32(s) => (s.as_mut_ptr().cast(), core::mem::size_of_val(&**s)),
        NativeMut::F64(s) => (s.as_mut_ptr().cast(), core::mem::size_of_val(&**s)),
    }
}

/// [`ImageInfo::copy_region`] from a plane of `image` read in the stack's
/// own type into `out`, which is in the same lane: both follow the stack's
/// type.
fn copy_native_region(
    image: &ImageInfo,
    whole: PlaneRef<'_>,
    region: (u32, u32, u32, u32),
    out: &mut NativeMut<'_>,
) -> Result<(), PluginError> {
    match (whole, out) {
        (PlaneRef::U8(w), NativeMut::U8(o)) => image.copy_region(w, region, o),
        (PlaneRef::U16(w), NativeMut::U16(o)) => image.copy_region(w, region, o),
        (PlaneRef::F32(w), NativeMut::F32(o)) => image.copy_region(w, region, o),
        (PlaneRef::U32(w), NativeMut::U32(o)) => image.copy_region(w, region, o),
        (PlaneRef::F64(w), NativeMut::F64(o)) => image.copy_region(w, region, o),
        _ => Err(PluginError::failed(
            "the plane was read in another lane than the box was asked for in",
        )),
    }
}

/// A refusal from the host's sink, as an error. The host keeps its own reason
/// and reports it in place of this one; this is what a plugin sees.
fn sink_status(st: FtStatus, what: &str) -> Result<(), PluginError> {
    match st {
        FtStatus::Ok => Ok(()),
        FtStatus::Unsupported => Err(PluginError::unsupported(format!(
            "the host could not {what}"
        ))),
        other => Err(PluginError::failed(format!(
            "the host could not {what} ({other:?})"
        ))),
    }
}

/// Refuse a buffer that is not one plane long, before the host is asked.
///
/// The C contract takes any buffer at least a plane long and writes the
/// plane's worth; the Rust one promises that `Ok` wrote every sample of the
/// slice. A longer slice would satisfy the first and break the second, with a
/// tail the plugin thinks was read, so it goes no further than a shorter one.
fn fits_plane(len: usize, plane_len: usize, plane: Plane) -> Result<(), PluginError> {
    if len == plane_len {
        return Ok(());
    }
    Err(PluginError::failed(format!(
        "a buffer of {len} samples cannot hold plane (c{}, z{}, t{}), which has {plane_len}",
        plane.c, plane.z, plane.t
    )))
}

fn status_to_result(st: FtStatus, plane: Plane) -> Result<(), PluginError> {
    match st {
        FtStatus::Ok => Ok(()),
        FtStatus::OutOfRange => Err(PluginError::OutOfRange(format!(
            "plane (c{}, z{}, t{})",
            plane.c, plane.z, plane.t
        ))),
        other => Err(PluginError::failed(format!(
            "the host could not decode (c{}, z{}, t{}): {other:?}",
            plane.c, plane.z, plane.t
        ))),
    }
}
