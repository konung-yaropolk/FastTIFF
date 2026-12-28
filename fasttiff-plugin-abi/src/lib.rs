//! The binary contract between FastTIFF and a plugin shared library.
//!
//! # The rule
//!
//! Nothing crosses this boundary but fixed-width integers, `f32`/`f64`, raw
//! pointers, `extern "C"` function pointers, and `#[repr(C)]` structs and
//! `#[repr(u32)]` enums built only from those.
//!
//! No `Vec`, no `String`, no `&mut`, no `dyn Trait`, no `Result`, no
//! `Option<T>` of a non-pointer, no `egui::Ui`, no monomorphised generic.
//! Those have a layout Rust does not promise to keep stable between compiler
//! versions, optimisation levels or dependency resolutions — which is exactly
//! the set of things a third party building a plugin in five years will have
//! different from the host that loads it. The types here have a layout fixed by
//! the *target triple*, which both sides already agree on.
//!
//! # Five things make it sound
//!
//! **The major version is in the symbol name.** A v1 host looks up
//! [`QUERY_SYMBOL`] — `ft_plugin_v1_query`. A v2 host will look for
//! `ft_plugin_v2_query` and simply not find it in a v1 library, so the
//! mismatch is a clean missing-symbol error at load rather than two sides
//! disagreeing about a struct layout after the call has already begun.
//!
//! **Every struct starts with `struct_size`.** Fields are only ever appended.
//! Both sides read `min(theirs, mine)` bytes and treat the rest as absent, so a
//! plugin built against an older minor version runs on a newer host and vice
//! versa. [`ABI_MINOR`] says which fields to expect.
//!
//! **But only in one direction.** Which structs may actually grow is not a
//! matter of taste, and the answer is not "all of them":
//!
//! * The **tables the host hands the plugin** — [`FtHost`], [`FtSink`],
//!   [`FtRegistrar`] — are read with [`covers`], which asks "is this field
//!   there". They grow. A plugin checks each optional callback before calling
//!   it and does without the ones an older host lacks.
//! * Everything the **plugin hands the host** — the three vtables,
//!   [`FtPluginDesc`], [`FtImporterDesc`], [`FtExporterDesc`], [`FtParamDecl`],
//!   [`FtStackInfo`] — is read with [`fits`], which asks "is this at least as
//!   new as me". Those are **frozen**: appending a field to one makes every
//!   plugin already in the wild fail to register, because the host would now
//!   require a struct they were built too early to provide.
//!
//! [`FtParamSink`] is the odd one: the host builds it, like the three tables
//! above, but the plugin reads it with strict [`fits`]. It may therefore grow
//! — an older plugin sees a bigger struct than it knows and is satisfied — but
//! a plugin built *after* the growth refuses every older host outright rather
//! than doing without the new field, which is the failure mode [`covers`]
//! exists to avoid. Grow it only alongside a major version, or convert it to
//! [`covers`] first.
//!
//! To carry something new from a plugin to the host, then, the room is in a
//! *sink callback* — which is the host's table, and may grow — rather than in
//! the struct the plugin returns. That is why a plot crosses as
//! [`FtSink::begin_plot`] and [`FtSink::push_series`] rather than as a field on
//! a vtable, and why [`FtFileType`] carries a separate warning of its own: an
//! arrayed struct cannot grow in *either* direction.
//!
//! Appending to a table has one more obligation, easy to miss and undefined
//! behaviour to get wrong. The receiving side copies the caller's declared
//! bytes into a local and must then write **every field the copy did not
//! reach**, with a stub — never `zeroed()`, because a null function pointer is
//! not a valid one whether or not it is ever called. `registrar_of`, `sink_of`
//! and `CHost::new` in the `fasttiff-plugin` crate each do this, and the
//! `offset_of!(T, newest_field) + size_of::<*const ()>() == size_of::<T>()`
//! assertions below are what fail the build if a later append forgets.
//!
//! **Layout is pinned by assertions, not by hope.** A `const` block below
//! asserts hard-coded sizes and offsets, so reordering a field fails the build,
//! on every target, rather than a user's microscope. What a layout cannot pin
//! is a side that copies more of a table than the other side declared: the
//! over-read passes every ordinary test, reading whatever lies next to the
//! table, and only Miri fails it. CI runs the tests of this crate, of
//! `fasttiff-plugin` and of the host's side under Miri (`plugin-abi-miri` in
//! `scripts/ci-local.sh`); run them before pushing a change to either side.
//!
//! **No allocator is shared.** The plugin never frees host memory and the host
//! never frees plugin memory. Pixels flow host → plugin into a buffer the
//! *plugin* allocated, sized and initialised, which the host decodes straight
//! into without ever reading what it held (see [`FtHost::read_plane_f32`]);
//! results flow plugin → host through a sink the host copies out of before
//! the call returns. A plugin linked against a different `malloc` is
//! therefore fine.
//!
//! **Panics never unwind across the boundary.** Unwinding out of an
//! `extern "C"` function is undefined behaviour, and this workspace builds with
//! `panic = "unwind"`. Every entry point on both sides is wrapped in
//! `catch_unwind` and converted to [`FtStatus::Panic`].
//!
//! # What a plugin author sees
//!
//! None of this, ideally. The `fasttiff-plugin` crate wraps it: an author
//! implements the ordinary Rust `Plugin` or `Importer` trait from
//! `fasttiff-plugin-api` and writes `export_plugin!`.
//!
//! # Who else uses it
//!
//! FastTIFF itself, for its built-in plugins. They are registered through this
//! contract in the host's own process — the same `fasttiff-plugin`
//! registration a library's query function runs — so there is one kind of
//! plugin, and this contract is all of it. Anything a built-in can see or
//! return has to be expressible here, which is what minor 4 was for.

#![allow(clippy::missing_safety_doc)]

use core::ffi::c_void;

/// The contract's major version. Part of [`QUERY_SYMBOL`].
pub const ABI_MAJOR: u32 = 1;

/// The contract's minor version: how many optional trailing fields exist.
/// Bumped when a field is appended; never when one changes meaning.
///
/// * **0** — the original contract, which already had [`FtHost::stack_info`],
///   [`FtHost::stack_string`] and [`FtSink::set_info`]. [`FtSink::set_channel`]
///   was appended later and *did not* bump this, so a plugin cannot tell from
///   the number whether a minor-0 host has it. That is what
///   [`ft_covers!`] is for, and why every call site asks about its own field
///   rather than about the version.
/// * **1** — [`FtRegistrar::add_exporter`], and with it exporters.
/// * **2** — plots: [`FtSink::begin_plot`] and [`FtSink::push_series`], and
///   the selection they are a function of, [`FtHost::selection_count`] and
///   [`FtHost::selection_roi`].
/// * **3** — dialogs that follow what is chosen in them:
///   [`FtHost::param_count`] and [`FtHost::param_value`] let a plugin see the
///   values while it is being asked what controls to declare, and the host
///   asks again after every change. Plus [`FtParamKind::Section`], a group
///   heading, which is a new *value* of an open enum rather than a new field
///   and so costs nothing in either direction.
/// * **4** — the last two things a plugin compiled into the app could see or
///   say and one in a library could not: [`FtHost::channel_lut`], the colour
///   table each channel is drawn with, and [`FtSink::set_channel_name`], what
///   a result's channel is called. With those, the app registers its own
///   built-in plugins through this contract too, so a built-in and a library
///   cannot differ in what they can do — there is only one way in.
/// * **5** — the 3D view, and dialogs that stay open. [`FtSink::set_animation`]
///   carries an animation — one rotation of the volume per frame — for the
///   host to play or to render to a file, finished by
///   [`FtOutcomeKind::Animate`]; [`FtOutcomeKind::StopAnimation`] stops it;
///   [`FtHost::animating`] tells a plugin whether one of its own is running.
///   And [`FtParamKind::Action`], a button, which makes a dialog a panel whose
///   every press is a run. The two kinds are new values of open enums and cost
///   nothing in either direction; the two callbacks are appended to tables
///   that are read with [`covers`].
/// * **6** — [`FtOutcomeKind::SelectRegion`]: ask the user for a rectangle,
///   and be run again with it. A new value of an open enum, carrying its
///   prompt in the text every outcome already has, so nothing is appended; a
///   host that predates it refuses the run as it does any kind it does not
///   know. Also [`FtParamKind::Radio`], a choice drawn as radio buttons, and
///   [`FT_ANIMATION_SAVE_TIFF_WINDOW`], a movie saved at the size of the 3D
///   view rather than at full detail: two more new values, which an older
///   host draws as a label and refuses with a message respectively.
/// * **7** — multi-document results. [`FtSink::set_channel_lut`] carries a
///   whole per-channel table, and [`FtSink::finish_document`] closes one
///   result before the plugin starts the next; [`FtOutcomeKind::NewDocuments`]
///   then asks the host to open them all.
/// * **8** — render one cycle into a new viewer window at either movie resolution.
/// * **9** — [`FtHost::read_plane_native`]: a plane in the stack's own sample
///   type, written straight into the plugin's buffer. A tool that moves
///   samples rather than computing with them — a crop, a subset of the
///   slices, a split — reads each plane once at its own width, rather than as
///   float it narrows back. Appended to a table read with [`covers`]; on an
///   older host `fasttiff-plugin` reads float and narrows, which gives the
///   same values.
/// * **10** — wide samples. [`FtPixelType`] gains `U32`, `I32` and `F64`,
///   new values of an open enum: an older host refuses a result declared in
///   one at `begin_image`, as it does any type it does not know, and a host
///   reports one only to a plugin that registered at this minor or later.
///   [`FtHost::read_plane_f64`] reads a plane in the file's units as `f64`,
///   which holds every 32-bit integer and every double exactly, where `f32`
///   rounds past 2^24; on an older host `fasttiff-plugin` widens the `f32`
///   read. And [`FtHost::check_plane`], which asks whether a plane can be
///   read before the plugin allocates for it: a damaged header can claim a
///   plane of billions of samples, and a plugin sizing its buffer from
///   [`FtImageInfo`] alone would allocate them only for the read to refuse.
///   Both appended to a table read with [`covers`].
/// * **11** — selections with vertices, and reads of part of a plane. An
///   [`FtRoi`] may be a polygon, a polyline or points
///   ([`FT_SHAPE_POLYGON`], [`FT_SHAPE_POLYLINE`], [`FT_SHAPE_POINTS`]):
///   new shape numbers, which a reader that does not know one already takes
///   as its box. The record gains [`FtRoi::line_width`] and
///   [`FtRoi::vertex_count`], appended and filled only as far as the
///   plugin's `struct_size` reaches, and [`FtHost::selection_vertices`]
///   hands over the vertices themselves, so the record stays one fixed size.
///   An ellipse reaching above or left of the image, which the record's
///   unsigned corner cannot hold, comes as [`FT_SHAPE_ELLIPSE`] with two
///   vertices, its box's corners. A host sends the new shapes, and such an
///   ellipse, only to a plugin registered at this minor or later; one built
///   before is sent the tight box of the pixels such a region covers, a
///   rectangle, as it always was.
///   [`FtHost::read_region_native`], [`FtHost::read_region_f32`] and
///   [`FtHost::read_region_f64`] read a box of a plane, the host decoding
///   only the strips or tiles that cover it; on an older host
///   `fasttiff-plugin` reads the whole plane and copies the box out. All four
///   appended to a table read with [`covers`].
/// * **12** — tables of results. [`FtSink::begin_table`] declares one,
///   [`FtSink::push_column_f64`], [`FtSink::push_column_i64`] and
///   [`FtSink::push_column_str`] hand it over a whole column a call, and
///   [`FtSink::end_table`] closes it; [`FtOutcomeKind::Table`] asks the host
///   to show it. The five are appended to a table read with [`covers`], and
///   the kind is a new value of an open enum: on an older host
///   `fasttiff-plugin` refuses the run, saying the host is too old to show a
///   table, and a host that does not know the kind refuses it as any kind it
///   does not know.
pub const ABI_MINOR: u32 = 12;

/// The one symbol a plugin library must export, NUL-terminated for `dlsym`.
///
/// The major version is part of the name on purpose — see the module docs.
pub const QUERY_SYMBOL: &[u8] = b"ft_plugin_v1_query\0";

/// The signature of [`QUERY_SYMBOL`].
///
/// Called once when the host first loads the library. The plugin registers
/// everything it provides through `registrar` and returns [`FtStatus::Ok`].
pub type FtQueryFn = unsafe extern "C" fn(registrar: *mut FtRegistrar) -> FtStatus;

/// Define an *open* enumeration: a `#[repr(transparent)]` `u32` newtype with
/// named constants, rather than a Rust `enum`.
///
/// This is not stylistic. A Rust enum with variants `0..=6` holding the value
/// `7` is **undefined behaviour**, and the whole forward-compatibility story
/// here is that a plugin built against a later minor version may hand back a
/// value this host has never heard of. An `enum` in that position would make
/// the documented evolution path UB on receipt, before any code could check
/// it. A newtype has no invalid values, so an unknown one is data — matched
/// with a wildcard and refused, or ignored, as each site decides.
///
/// The constants keep the `Ok`/`U16` spelling of variants deliberately: they
/// read the same at every call site, and the wire numbers stay visible in one
/// place.
macro_rules! open_enum {
    (
        $(#[$outer:meta])*
        $name:ident {
            $( $(#[$inner:meta])* $variant:ident = $value:literal ),* $(,)?
        }
    ) => {
        $(#[$outer])*
        #[repr(transparent)]
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $name(pub u32);

        #[allow(non_upper_case_globals)]
        impl $name {
            $( $(#[$inner])* pub const $variant: $name = $name($value); )*
        }

        impl core::fmt::Debug for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                match self.0 {
                    $( $value => f.write_str(stringify!($variant)), )*
                    other => write!(f, "{}({})", stringify!($name), other),
                }
            }
        }
    };
}

open_enum! {
    /// How a call ended.
    ///
    /// These numbers are part of the contract. Never renumber, never remove;
    /// append only.
    FtStatus {
        Ok = 0,
        /// The plugin failed. Its reason is available from `last_error`.
        Error = 1,
        /// The user cancelled.
        Cancelled = 2,
        /// A panic was caught at the boundary. The plugin is not trusted again
        /// during this run.
        Panic = 3,
        /// Not applicable to this stack — distinct from `Error`, and the host
        /// says so differently.
        Unsupported = 4,
        /// A pointer was null, a length absurd, or a string not UTF-8.
        BadArgument = 5,
        /// A plane outside the stack was requested.
        OutOfRange = 6,
    }
}

/// Borrowed UTF-8. **Not** NUL-terminated, and valid only for the duration of
/// the call that produced it.
///
/// The receiver validates with `from_utf8` — never the unchecked form — and
/// copies before returning. A plugin that hands back rubbish gets
/// [`FtStatus::BadArgument`], not a crash.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtStr {
    /// May be null only when `len` is 0.
    pub ptr: *const u8,
    pub len: u64,
}

impl FtStr {
    pub const EMPTY: FtStr = FtStr {
        ptr: core::ptr::null(),
        len: 0,
    };

    /// Borrow a `&str` as an `FtStr`. The borrow must outlive the call.
    // Not `std::str::FromStr`: that trait is fallible and owns its output,
    // while this borrows and cannot fail.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> FtStr {
        FtStr {
            ptr: s.as_ptr(),
            len: s.len() as u64,
        }
    }

    /// # Safety
    /// `ptr` must be valid for `len` bytes for the lifetime `'a`.
    pub unsafe fn as_str<'a>(&self) -> Option<&'a str> {
        if self.len == 0 {
            return Some("");
        }
        if self.ptr.is_null() {
            return None;
        }
        // A length past what any real string can be is a corrupt struct, not a
        // long name; refuse rather than construct an enormous slice.
        if self.len > (1 << 30) {
            return None;
        }
        let bytes = core::slice::from_raw_parts(self.ptr, self.len as usize);
        core::str::from_utf8(bytes).ok()
    }
}

// ------------------------------------------------- versioned-struct handling

/// The `struct_size` a caller declared, read without forming a reference.
///
/// Every struct that crosses this boundary begins with `struct_size: u32`, and
/// this reads exactly that — four bytes — and nothing else.
///
/// The distinction matters more than it looks. `&*ptr` on a struct the other
/// side built to an *older*, smaller layout is undefined behaviour the instant
/// the reference exists, whether or not the trailing fields are ever touched:
/// a reference must be dereferenceable for the whole of its type. So the size
/// check cannot be written as "make the reference, then look at its
/// `struct_size`" — by then the damage is done. It has to be this, first.
///
/// # Safety
/// `p` must point at four readable, `u32`-aligned bytes. That is the floor of
/// the contract: a caller passing a pointer that cannot even carry its own
/// prologue is not participating in this ABI, and no check can rescue it. (The
/// same floor every versioned-struct ABI assumes — Vulkan's `sType`, COM's
/// `cbSize`.)
#[inline]
pub unsafe fn declared_size<T>(p: *const T) -> u32 {
    p.cast::<u32>().read()
}

/// Whether a `&T` may be formed from `p`: non-null, and at least `size_of::<T>()`
/// bytes according to the caller's own `struct_size`.
///
/// # Safety
/// As [`declared_size`].
#[inline]
pub unsafe fn fits<T>(p: *const T) -> bool {
    !p.is_null() && declared_size(p) as usize >= core::mem::size_of::<T>()
}

/// Whether the caller's declared size reaches through a field that ends at
/// `end` bytes — that is, whether that field is actually there.
///
/// This is the half of the versioning scheme that [`fits`] is not. `fits` asks
/// "is this at least as new as me", which is the right question for a struct
/// whose every field is read. It is the *wrong* question for a table of
/// optional callbacks: refusing a host because it lacks a function you were
/// not going to call turns "an older host runs a newer plugin" — the thing
/// this contract promises — into a hard failure with nothing useful to say.
///
/// Use [`ft_covers!`] rather than calling this with a hand-computed offset.
///
/// # Safety
/// As [`declared_size`].
#[inline]
pub unsafe fn covers<T>(p: *const T, end: usize) -> bool {
    !p.is_null() && declared_size(p) as usize >= end
}

/// Whether `$p` carries `$field`, which must be pointer-sized — every field
/// that has ever been appended to a table in this contract is a callback.
///
/// ```ignore
/// if ft_covers!(sink, FtSink, set_channel) {
///     (sink.set_channel)(sink.ctx, 0, name, rgb);
/// }
/// ```
#[macro_export]
macro_rules! ft_covers {
    ($p:expr, $t:ty, $field:ident) => {
        $crate::covers(
            $p,
            ::core::mem::offset_of!($t, $field) + ::core::mem::size_of::<*const ()>(),
        )
    };
}

impl FtHost {
    /// The callbacks every version of this contract has had. A host declaring
    /// less than this is not participating in it.
    pub const CORE: usize = core::mem::offset_of!(FtHost, log) + core::mem::size_of::<*const ()>();
}

impl FtSink {
    /// As [`FtHost::CORE`]: a result needs somewhere to go, and somewhere to
    /// say what to do with it. Everything past `set_outcome` is optional.
    pub const CORE: usize =
        core::mem::offset_of!(FtSink, set_outcome) + core::mem::size_of::<*const ()>();
}

/// Fill a caller-supplied out-parameter, writing only as much as the caller
/// said it allocated.
///
/// The mirror of [`fits`] for the other direction. When the receiver is older
/// than the writer, its struct is a *prefix* of the writer's — fields are only
/// ever appended — so writing `min(theirs, ours)` bytes of a locally built
/// value gives it exactly the fields it knows about and touches nothing beyond.
/// Writing `size_of::<T>()` unconditionally would run past the end of a struct
/// the caller allocated to a smaller layout.
///
/// The caller's own `struct_size` is preserved, not overwritten with ours: it
/// describes their allocation, not our idea of it.
///
/// Returns `false` without writing if `out` is null or declares less than the
/// four bytes of its own prologue.
///
/// # Safety
/// `out` must point at `declared_size(out)` writable bytes, correctly aligned
/// for `T`, and `T` must begin with `struct_size: u32`.
pub unsafe fn write_prefix<T: Copy>(out: *mut T, mut value: T) -> bool {
    if out.is_null() {
        return false;
    }
    let declared = declared_size(out.cast_const()) as usize;
    if declared < core::mem::size_of::<u32>() {
        return false;
    }
    // Keep the size the caller wrote; the rest of `value` is ours.
    *(&mut value as *mut T).cast::<u32>() = declared as u32;
    let n = declared.min(core::mem::size_of::<T>());
    core::ptr::copy_nonoverlapping((&value as *const T).cast::<u8>(), out.cast::<u8>(), n);
    true
}

open_enum! {
    /// Sample format of a plane, matching `fasttiff_plugin_api::PixelType`.
    ///
    /// Signed integers travel in the unsigned lane of their width as their
    /// bits: an `I16` plane is pushed and read as `u16`s, an `I32` plane as
    /// `u32`s, the declared type saying what they mean.
    FtPixelType {
        U8 = 0,
        U16 = 1,
        I16 = 2,
        F32 = 3,
        /// Unsigned 32-bit integers. Added in minor 10.
        U32 = 4,
        /// Signed 32-bit integers, as their bits in `u32`s. Added in minor 10.
        I32 = 5,
        /// 64-bit floats. Added in minor 10.
        F64 = 6,
    }
}

open_enum! {
    /// A dialog control's kind, matching `fasttiff_plugin_api::ParamKind`.
    FtParamKind {
        Int = 0,
        Float = 1,
        Bool = 2,
        Choice = 3,
        Text = 4,
        Path = 5,
        Label = 6,
        /// Not a control: a group heading, drawn with a rule under it.
        ///
        /// Appending a *value* to an open enum is the one kind of growth that
        /// costs nothing in either direction: an older host falls through its
        /// catch-all arm and draws a plain label, and an older plugin never
        /// sends it. That is why the dialog vocabulary grows here and not as
        /// a field on `FtParamDecl`, which is frozen.
        Section = 7,
        /// A button. Pressing it runs the plugin with the dialog's values
        /// and one more: this control's key, as a `Bool` of 1. A dialog
        /// that declares one stays open after a run. An older host draws it
        /// as a label saying it needs a newer FastTIFF.
        Action = 8,
        /// A choice drawn as radio buttons: the fields and the value are a
        /// [`Choice`](Self::Choice)'s. An older host draws it as a label
        /// saying it needs a newer FastTIFF. Added in minor 6.
        Radio = 9,
    }
}

/// One declared control.
///
/// A single struct rather than a tagged union, because a union's layout is the
/// hardest thing to keep stable across compilers and the waste here is a few
/// dozen bytes per control in a dialog that has perhaps ten.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtParamDecl {
    pub struct_size: u32,
    pub kind: FtParamKind,
    pub key: FtStr,
    pub label: FtStr,
    /// Empty when there is none.
    pub help: FtStr,
    /// `Int`: the default, min and max. `Choice`: the default index in
    /// `i_default`. Unused by other kinds.
    pub i_default: i64,
    pub i_min: i64,
    pub i_max: i64,
    /// `Float`: the default, min and max.
    pub f_default: f64,
    pub f_min: f64,
    pub f_max: f64,
    /// `Bool`: the default, as 0 or 1.
    pub b_default: u32,
    /// `Path`: 1 for a save dialog, 0 for open.
    pub save: u32,
    /// `Text` and `Path`: the default.
    pub s_default: FtStr,
    /// `Choice`: the options, as an array the plugin owns for the call.
    pub options: *const FtStr,
    pub option_count: u64,
}

/// One value the user chose.///
/// **Arrayed: this struct's size is frozen.** It is passed as `*const` plus a
/// count, so both sides walk it with `ptr.add(i)` — using *their own*
/// `size_of` as the stride. Appending a field would change that stride on one
/// side only, and every element after the first would be read from the wrong
/// address: the append-a-field rule that the rest of this contract relies on
/// does not reach through an array. To carry more per-element data in a later
/// version, add a *parallel* array with its own count, or a new struct; never
/// grow this one. The `const` block of layout assertions below pins the size,
/// so a well-meaning addition fails the build rather than a user's microscope.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtValue {
    pub struct_size: u32,
    pub kind: FtParamKind,
    pub key: FtStr,
    pub i: i64,
    pub f: f64,
    pub b: u32,
    pub _pad: u32,
    pub s: FtStr,
}

/// The stack's shape, in file coordinates.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtImageInfo {
    pub struct_size: u32,
    pub width: u32,
    pub height: u32,
    pub samples_per_pixel: u32,
    pub channels: u64,
    pub slices: u64,
    pub frames: u64,
    /// The stack's sample type, among those of the minor the plugin
    /// registered at ([`FtRegistrar::plugin_abi_minor`]): one added later is
    /// reported as `F32`, which is how the plane reads then give it.
    pub pixel_type: FtPixelType,
    pub _pad: u32,
}

/// One displayed channel's contrast window.
///
/// `min` (shown black) and `max` (shown at full intensity) are in the
/// channel's own sample units: the file's values, as `read_plane_f32` returns
/// them — `0..=255` for 8-bit data, possibly negative for signed data, the
/// data's own values for float. Not the `read_plane_u16` display scale.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtChannelView {
    /// Present for the same reason every other struct here has one: the host
    /// *writes* into this, and without a declared size it would write
    /// `size_of::<FtChannelView>()` bytes into whatever an older plugin
    /// allocated. See [`write_prefix`].
    pub struct_size: u32,
    pub _pad0: u32,
    pub min: f32,
    pub max: f32,
    /// 0 or 1.
    pub enabled: u32,
    pub _pad: u32,
}

/// What the viewer is showing, snapshotted for the run.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtViewParams {
    pub struct_size: u32,
    /// 0 or 1.
    pub volume_view: u32,
    pub frame_index: u64,
    /// How many entries `channel` may be asked for. Capped by the renderer's
    /// slot count, so it can be fewer than `FtImageInfo::channels`.
    pub shown_channels: u64,
    /// 0 = MIP, 1 = alpha DVR, 2 = isosurface.
    pub volume_mode: u32,
    pub _pad: u32,
    pub density: f32,
    pub iso: f32,
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
}

open_enum! {
    /// What a plot asks the host to offer on the canvas. Matches
    /// `fasttiff_plugin_api::SelectionKind`.
    FtSelectionKind {
        /// No tool. The plot is what it is, and the host will not call again.
        None = 0,
        /// Regions, snapped to whole pixels.
        Regions = 1,
    }
}

/// One region the user drew, in whole image pixels.
///
/// An out-parameter rather than an array, so it may grow like every other
/// struct here: the host fills as much of it as the plugin's own `struct_size`
/// says the plugin allocated. Minor 11 grew it by `line_width` and
/// `vertex_count`; a plugin built before declares the 24 bytes it knows and
/// is written those, and a plugin built since, on an older host, keeps what
/// it put in the two (zeros, read as "no vertices") — such a host sends no
/// shape that has any.
///
/// Integers because a selection is over samples. Half a pixel is not something
/// the data has, and a region whose edge fell between samples would measure
/// differently depending on how it was rounded later.
///
/// The vertices of a polygon, a polyline or points are not in here: they are
/// as many as the user drew, and an array in an out-parameter would make the
/// host promise a lifetime it cannot state. They come from
/// [`FtHost::selection_vertices`], into the plugin's own buffer, sized from
/// `vertex_count`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtRoi {
    pub struct_size: u32,
    /// An `FT_SHAPE_*` constant, matching `fasttiff_plugin_api::Shape`:
    /// [`FT_SHAPE_RECT`], [`FT_SHAPE_ELLIPSE`], and since minor 11
    /// [`FT_SHAPE_POLYGON`], [`FT_SHAPE_POLYLINE`] and [`FT_SHAPE_POINTS`].
    /// An unknown shape should be read as a rectangle of the box below: the
    /// box is the only thing a reader that does not know the shape can
    /// honestly use.
    pub shape: u32,
    /// The top-left corner, from the image's top-left. For a rectangle or an
    /// ellipse, the region's own box. For a shape with vertices — an
    /// ellipse sent with its corners among them — the tight box of the
    /// pixels it covers on the image, the box a region read has to fetch,
    /// with the vertices themselves free to lie outside it.
    pub x: u32,
    pub y: u32,
    /// The extent. Never zero: a region covering nothing has no mean. One
    /// that covers no pixel of the image is a 1x1 box just past its
    /// bottom-right corner, which covers none either.
    pub w: u32,
    pub h: u32,
    /// A polyline's width in pixels, from 1; 0 for every other shape.
    /// Appended in minor 11.
    pub line_width: u32,
    /// How many vertices [`FtHost::selection_vertices`] gives for this
    /// region: at least three for a polygon, two for a polyline, one for
    /// points; 0 for a rectangle. 0 for an ellipse too, but for one whose
    /// box reaches above or left of the image, which the unsigned corner
    /// above cannot hold: two, the corners of its box. Appended in minor 11.
    pub vertex_count: u32,
}

/// [`FtRoi::shape`]: a rectangle, the record's box.
pub const FT_SHAPE_RECT: u32 = 0;
/// [`FtRoi::shape`]: the ellipse inscribed in the record's box; or, from
/// minor 11, when [`FtRoi::vertex_count`] is two, in the box between its
/// vertices — the top-left corner and the corner past the bottom-right
/// pixel — which may start above or left of the image, the record's box
/// then being the tight box of the pixels it covers there.
pub const FT_SHAPE_ELLIPSE: u32 = 1;
/// [`FtRoi::shape`]: a closed outline through the vertices, filled even-odd.
/// Added in minor 11.
pub const FT_SHAPE_POLYGON: u32 = 2;
/// [`FtRoi::shape`]: an open line through the vertices,
/// [`FtRoi::line_width`] pixels wide. Added in minor 11.
pub const FT_SHAPE_POLYLINE: u32 = 3;
/// [`FtRoi::shape`]: the pixels at the vertices, each the top-left corner of
/// its pixel. Added in minor 11.
pub const FT_SHAPE_POINTS: u32 = 4;

/// Callbacks the host provides. Every one takes the opaque `ctx` first.
///
/// A plugin must check `struct_size` before using any field: a host older than
/// the plugin will have a shorter struct, and reading past it is exactly the
/// kind of thing this prologue exists to prevent.
///
/// # Threads
///
/// Every callback here and in the [`FtSink`] (and [`FtParamSink`]) a call was
/// handed is made from the thread the host called the plugin on, and one at a
/// time: never two at once, never one from inside another. A plugin that
/// works on several threads brings what they made back to that thread to
/// read the next plane, report progress or push a plane. The host's context
/// is one object behind both tables — a streaming host writes a pushed plane
/// through the same state a read goes through — so two calls at once would be
/// two writers of it. A host may refuse a call that arrives while another is
/// in progress, with a failure status, and fail the run saying why; the
/// FastTIFF host does.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtHost {
    pub struct_size: u32,
    pub _pad: u32,
    pub ctx: *mut c_void,

    /// Fill `out` with the stack's shape.
    pub image_info: unsafe extern "C" fn(ctx: *mut c_void, out: *mut FtImageInfo) -> FtStatus,
    /// Fill `out` with the viewer's state.
    pub view_params: unsafe extern "C" fn(ctx: *mut c_void, out: *mut FtViewParams) -> FtStatus,
    /// One displayed channel's window; `index < FtViewParams::shown_channels`.
    pub channel_view:
        unsafe extern "C" fn(ctx: *mut c_void, index: u64, out: *mut FtChannelView) -> FtStatus,
    /// The document's name. Borrowed; copy before returning.
    pub stack_name: unsafe extern "C" fn(ctx: *mut c_void) -> FtStr,
    /// The file's path, or an empty string for a stack loaded from bytes.
    pub stack_path: unsafe extern "C" fn(ctx: *mut c_void) -> FtStr,

    /// Decode one plane as `f32`, in the file's own units, into a buffer the
    /// **plugin** owns.
    ///
    /// `out` must be non-null, aligned for `f32`, and point to `cap`
    /// **initialised** `f32`s, which the plugin leaves alone until the call
    /// returns; `cap` must be at least `width * height`. The host writes
    /// exactly `width * height` of them, never more, and **never reads what
    /// `out` held**: a sample it reads at all — a byte swap or a predictor
    /// undone in place — it wrote earlier in the same call. So what the
    /// buffer held does not matter, and one reused from plane to plane needs
    /// no clearing; but it is read as well as written, so it must be ordinary
    /// memory, not memory that may only be written. A null, misaligned or
    /// short buffer is `BadArgument` with nothing written. On any other
    /// failure what `out` holds is unspecified.
    ///
    /// Initialised rather than merely allocated because the host decodes into
    /// it as a Rust slice, and a slice over uninitialised memory is undefined
    /// behaviour in Rust's model whether or not it is ever read. A C plugin
    /// zeroes a fresh buffer once (`calloc`, or `memset` after `malloc`) and
    /// reuses it; one written by the last read is initialised already.
    pub read_plane_f32: unsafe extern "C" fn(
        ctx: *mut c_void,
        c: u64,
        z: u64,
        t: u64,
        out: *mut f32,
        cap: u64,
    ) -> FtStatus,
    /// As [`read_plane_f32`](Self::read_plane_f32), in `u16` display units,
    /// with `out` aligned for `u16` and the same rules for it.
    pub read_plane_u16: unsafe extern "C" fn(
        ctx: *mut c_void,
        c: u64,
        z: u64,
        t: u64,
        out: *mut u16,
        cap: u64,
    ) -> FtStatus,

    /// Report progress `0.0..=1.0`. Returns 0 when the user has cancelled.
    pub progress: unsafe extern "C" fn(ctx: *mut c_void, fraction: f32) -> u32,
    /// A line for the host to show.
    pub log: unsafe extern "C" fn(ctx: *mut c_void, message: FtStr),

    /// The file's spacing, calibration and display mode.
    pub stack_info: unsafe extern "C" fn(ctx: *mut c_void, out: *mut FtStackInfo) -> FtStatus,
    /// One of the file's strings, chosen by `which` (an `FT_STRING_*`
    /// constant). `index` is used only by `FT_STRING_CHANNEL_NAME`. Returns an
    /// empty string when there is none — a single call rather than one
    /// callback per string, because the set of strings is the part of this
    /// contract most likely to grow, and a selector grows without touching the
    /// table's layout.
    pub stack_string: unsafe extern "C" fn(ctx: *mut c_void, which: u32, index: u64) -> FtStr,

    /// How many regions the user has drawn.
    ///
    /// **Zero is not "no answer" — it is the whole frame.** That is the
    /// question the plugin was asked before anything was selected, and a
    /// plugin that treated it as "measure nothing" would show an empty chart
    /// every time a plot was first opened.
    pub selection_count: unsafe extern "C" fn(ctx: *mut c_void) -> u64,
    /// Region `index`, counting from zero, into `out`.
    ///
    /// The regions only ever change between runs, never during one: the host
    /// re-runs the plugin when the selection changes rather than mutating what
    /// a running call can see.
    pub selection_roi:
        unsafe extern "C" fn(ctx: *mut c_void, index: u64, out: *mut FtRoi) -> FtStatus,

    /// How many values the dialog is holding, while `params` is being asked.
    ///
    /// Zero everywhere else, and zero from a host that does not re-ask: a
    /// plugin reading nothing here declares the dialog it would have declared
    /// anyway. See `HostContext::pending_params`.
    pub param_count: unsafe extern "C" fn(ctx: *mut c_void) -> u64,
    /// Value `index`, into `out`.
    ///
    /// The strings in the filled `FtValue` are **borrowed** from the host and
    /// valid only until this call returns; copy them. One at a time rather
    /// than a lent array, for the reason `selection_roi` is: an array would
    /// make the host promise a lifetime it has no way to state here.
    pub param_value:
        unsafe extern "C" fn(ctx: *mut c_void, index: u64, out: *mut FtValue) -> FtStatus,

    /// The colour table channel `index` is drawn with: 256 RGB triples,
    /// [`FT_LUT_BYTES`] bytes, written into `out`. `cap` is how many bytes
    /// `out` holds; less than a whole table is refused rather than filled in
    /// part. `OutOfRange` past the last channel that has one.
    ///
    /// For a plugin that draws what the user sees — an exporter writing the
    /// displayed frame as a picture — the window alone is not enough: a
    /// composite is magenta and green, or Fire, and without the tables it
    /// comes out grey.
    pub channel_lut:
        unsafe extern "C" fn(ctx: *mut c_void, index: u64, out: *mut u8, cap: u64) -> FtStatus,

    /// 1 when an animation this plugin started is playing on the 3D view or
    /// being rendered to a file, 0 otherwise. Appended in minor 5; a host
    /// that predates it has no animations, which a plugin should read as 0.
    pub animating: unsafe extern "C" fn(ctx: *mut c_void) -> u32,

    /// Decode one plane in the stack's own sample type,
    /// [`FtImageInfo::pixel_type`], into a buffer the **plugin** owns.
    /// Appended in minor 9.
    ///
    /// The samples are the file's values, the ones
    /// [`read_plane_f32`](Self::read_plane_f32) gives, held in that type
    /// rather than in float: `U8` one byte each, `U16` two, `I16` two
    /// holding the signed value's bits, `F32` four, and since minor 10 `U32`
    /// four, `I32` four holding the signed value's bits and `F64` eight,
    /// every sample in the host's byte order. Nothing is rescaled or
    /// windowed. A value the type holds arrives as it is, so a narrower
    /// sample reported in a wider type is sign- or zero-extended — FastTIFF
    /// reports signed 8-bit stacks as `I16`. A value it cannot hold, as in a
    /// frame stored in another sign or format than the reported type,
    /// arrives as the fallback below gives it: rounded and clamped. A plugin
    /// that moves samples rather than computing with them — a crop, a subset
    /// of the slices, a split — reads each plane once at its own width this
    /// way, where reading float and narrowing back moves it three times.
    ///
    /// `out` holds `cap_bytes` bytes. It must be non-null, aligned for the
    /// type's sample (1, 2, 4 or 8 bytes) and **initialised**, under the rules
    /// of `read_plane_f32`, and `cap_bytes` must be at least
    /// `width * height` samples' worth. The host writes exactly that many
    /// bytes, never more, and never reads what `out` held. A null,
    /// misaligned or short buffer is `BadArgument` with nothing written; on
    /// any other failure what `out` holds is unspecified.
    ///
    /// A host that predates it does not have it, and `Unsupported` from one
    /// that does means the same: read the plane as `f32` — as `f64`
    /// ([`read_plane_f64`](Self::read_plane_f64)) for `U32`, `I32` and
    /// `F64`, which `f32` would round — and narrow it, rounding to the
    /// nearest whole sample and clamping into the type's range, which for
    /// the stack's own type gives these values exactly.
    /// `fasttiff-plugin` does that itself, so a plugin built on it sees one
    /// read either way.
    pub read_plane_native: unsafe extern "C" fn(
        ctx: *mut c_void,
        c: u64,
        z: u64,
        t: u64,
        out: *mut c_void,
        cap_bytes: u64,
    ) -> FtStatus,

    /// Decode one plane as `f64`, in the file's own units, into a buffer the
    /// **plugin** owns. Appended in minor 10.
    ///
    /// The values [`read_plane_f32`](Self::read_plane_f32) gives, without its
    /// rounding: every integer of 32 bits or fewer and every double arrives
    /// exactly, where `f32` holds integers exactly only to 2^24. 64-bit
    /// integers past 2^53 are rounded to the nearest double.
    ///
    /// `out` must be non-null, aligned for `f64` and point to `cap`
    /// **initialised** `f64`s, under the rules of `read_plane_f32`, and `cap`
    /// must be at least `width * height`; the host writes exactly that many,
    /// never more, and never reads what `out` held. A null, misaligned or
    /// short buffer is `BadArgument` with nothing written; on any other
    /// failure what `out` holds is unspecified.
    ///
    /// A host that predates it does not have it, and `Unsupported` from one
    /// that does means the same: read the plane as `f32` and widen it, which
    /// is what such a host can give. `fasttiff-plugin` does that itself.
    pub read_plane_f64: unsafe extern "C" fn(
        ctx: *mut c_void,
        c: u64,
        z: u64,
        t: u64,
        out: *mut f64,
        cap: u64,
    ) -> FtStatus,

    /// Whether plane `(c, z, t)` can be read, asked before a buffer is
    /// allocated for it. Appended in minor 10.
    ///
    /// `Ok`: the plane is in the stack and the file holds it, `width *
    /// height` samples like every plane. `OutOfRange`: it is not in the
    /// stack. `Error`: the file cannot hold it — a header claiming more
    /// pixels than the file has bytes for, which is what a damaged or hostile
    /// file looks like — so a buffer for it would be allocated, and zeroed,
    /// only for the read to refuse it. Nothing is read into anything.
    ///
    /// A host that predates it does not have it, and `Unsupported` from one
    /// that does means the same: the host cannot tell, and the read itself
    /// is where a plane the file cannot hold is refused. A host that can
    /// tell a plane is in the stack but not whether the file holds it —
    /// one built on `fasttiff-plugin-api`'s provided `check_plane` — answers
    /// `Ok`, and there too the read decides.
    pub check_plane: unsafe extern "C" fn(ctx: *mut c_void, c: u64, z: u64, t: u64) -> FtStatus,

    /// The vertices of region `index` — the record
    /// [`selection_roi`](Self::selection_roi) fills — into a buffer the
    /// **plugin** owns. Appended in minor 11.
    ///
    /// Each vertex is two `i32`s, `x` then `y`, a pixel corner: `(x, y)` is
    /// the top-left corner of pixel `(x, y)`. A polygon's are its corners in
    /// order, closed back to the first; a polyline's its path; each of a
    /// points region's is the corner of the pixel it marks, and one marked
    /// twice is there twice; an ellipse's, when it has them, the top-left
    /// corner of its box and the corner past its bottom-right pixel. They
    /// may be negative or past the image, as the region may reach outside
    /// it.
    ///
    /// `out` holds `cap` `i32`s, and `cap` must be at least twice the
    /// record's [`vertex_count`](FtRoi::vertex_count). The host writes
    /// exactly that many, never more, and never reads `out`, which therefore
    /// need not be initialised. A region of none — a rectangle, and an
    /// ellipse whose record holds its box — is `Ok` with nothing written,
    /// and `out` may be null. A null (for a
    /// region that has vertices), misaligned or short `out` is `BadArgument`
    /// with nothing written; an index past the last region is `OutOfRange`.
    /// A plugin registered before minor 11 has every region as a rectangle
    /// or an ellipse whose record holds its box, so none with vertices.
    ///
    /// The selection only changes between runs, never during one, so what
    /// this says for a region agrees with its record for the whole run.
    ///
    /// A host that predates it does not have it, and sends no region with
    /// vertices.
    pub selection_vertices:
        unsafe extern "C" fn(ctx: *mut c_void, index: u64, out: *mut i32, cap: u64) -> FtStatus,

    /// Decode a box of one plane in the stack's own sample type,
    /// [`FtImageInfo::pixel_type`], into a buffer the **plugin** owns: the
    /// `w * h` samples of columns `x..x + w` of rows `y..y + h`, row by row,
    /// as [`read_plane_native`](Self::read_plane_native) gives them in the
    /// whole plane. Appended in minor 11.
    ///
    /// Only the strips or tiles covering the box are decoded, so the cost is
    /// that of the region rather than of the plane: a measurement over a
    /// small region of a large stack reads about the region. A stripped file
    /// decodes its strips' rows whole, so there the cost follows the box's
    /// height; a tiled one's follows its area.
    ///
    /// The box must have a pixel and lie in the plane: `w` and `h` at least
    /// 1, `x + w` at most the width, `y + h` at most the height. One that
    /// does not is `OutOfRange`, as a plane outside the stack is.
    ///
    /// `out` holds `cap_bytes` bytes, under the rules of `read_plane_native`
    /// with `w * h` samples in place of the plane's: non-null, aligned for
    /// the type's sample, initialised, and holding at least `w * h` samples'
    /// worth. The host writes exactly that many bytes, never more, and never
    /// reads what `out` held. A null, misaligned or short buffer is
    /// `BadArgument` with nothing written; on any other failure what `out`
    /// holds is unspecified.
    ///
    /// A host that predates it does not have it, and `Unsupported` from one
    /// that does means the same: read the whole plane and copy the box out
    /// of it. `fasttiff-plugin` does that itself, into a plane it keeps for
    /// the run, so a plugin built on it sees one read either way.
    pub read_region_native: unsafe extern "C" fn(
        ctx: *mut c_void,
        c: u64,
        z: u64,
        t: u64,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        out: *mut c_void,
        cap_bytes: u64,
    ) -> FtStatus,

    /// As [`read_region_native`](Self::read_region_native), as `f32` in the
    /// file's own units — the values [`read_plane_f32`](Self::read_plane_f32)
    /// gives — with `out` holding `cap` `f32`s. Appended in minor 11.
    pub read_region_f32: unsafe extern "C" fn(
        ctx: *mut c_void,
        c: u64,
        z: u64,
        t: u64,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        out: *mut f32,
        cap: u64,
    ) -> FtStatus,

    /// As [`read_region_native`](Self::read_region_native), as `f64` in the
    /// file's own units — the values [`read_plane_f64`](Self::read_plane_f64)
    /// gives — with `out` holding `cap` `f64`s. Appended in minor 11.
    pub read_region_f64: unsafe extern "C" fn(
        ctx: *mut c_void,
        c: u64,
        z: u64,
        t: u64,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        out: *mut f64,
        cap: u64,
    ) -> FtStatus,
}

/// One channel's colour table as [`FtHost::channel_lut`] writes it: 256
/// entries of red, green, blue.
pub const FT_LUT_BYTES: u64 = 256 * 3;

open_enum! {
    /// What a plugin decided to produce. Matches `fasttiff_plugin_api::Outcome`.
    FtOutcomeKind {
        Nothing = 0,
        Message = 1,
        NewDocument = 2,
        SaveToFile = 3,
        /// Show the chart declared through [`FtSink::begin_plot`].
        Plot = 4,
        /// Replace the document the plugin ran on with the pushed image.
        ///
        /// A value rather than a callback, so there is nothing to probe: a host
        /// that does not know it refuses the run and says so, which is what the
        /// catch-all arm of a host's outcome handling is for.
        ReplaceDocument = 5,
        /// Play the animation declared through [`FtSink::set_animation`], or
        /// render it to a file, as it says.
        Animate = 6,
        /// Stop this plugin's animation, if one is running. Nothing is pushed
        /// for it.
        StopAnimation = 7,
        /// Ask the user to draw a rectangle, then run this plugin again with it
        /// as the selection. The text is the prompt to show while they do.
        SelectRegion = 8,
        /// Open each completed result as its own document. Each one was ended
        /// with [`FtSink::finish_document`] before this final outcome.
        NewDocuments = 9,
        /// Show the table declared through [`FtSink::begin_table`] and closed
        /// with [`FtSink::end_table`]. Added in minor 12.
        Table = 10,
    }
}

/// The file's own metadata: what a plugin needs to turn pixel indices into
/// microns and seconds.
///
/// Not optional decoration. A plugin that measures anything — a distance, a
/// volume, a rate — is wrong without the calibration, and wrong *quietly*: the
/// numbers still come out, in the wrong units. Before this crossed, a plugin in
/// a shared library saw zeros here while the identical plugin compiled into the
/// app saw the real values, which is the worst possible way for the two to
/// differ.
///
/// The strings (`unit`, `description`) are not in here because they are
/// borrowed, not owned; they come from their own callbacks.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtStackInfo {
    pub struct_size: u32,
    /// 0 grayscale, 1 composite, 2 color — matching
    /// `fasttiff_plugin_api::DisplayMode`.
    pub mode: u32,
    /// Which of the numbers below the file actually stated: see the
    /// `FT_HAS_*` constants. `Option<f64>` has no C spelling, and a sentinel
    /// value would be indistinguishable from a real measurement, so presence
    /// is carried separately.
    pub present: u32,
    pub _pad: u32,
    /// Physical pixel size, in `unit`s.
    pub spacing_x: f64,
    pub spacing_y: f64,
    /// Z step between slices.
    pub spacing_z: f64,
    /// Seconds between timepoints.
    pub frame_interval_s: f64,
    /// Linear calibration: a raw sample `r` means `offset + scale * r`.
    pub calibration_offset: f64,
    pub calibration_scale: f64,
}

/// Flags for [`FtStackInfo::present`].
pub const FT_HAS_SPACING_X: u32 = 1 << 0;
pub const FT_HAS_SPACING_Y: u32 = 1 << 1;
pub const FT_HAS_SPACING_Z: u32 = 1 << 2;
pub const FT_HAS_FRAME_INTERVAL: u32 = 1 << 3;
pub const FT_HAS_CALIBRATION: u32 = 1 << 4;
/// Input stack flag: the resolved frame axis addresses the file's Z slices.
pub const FT_FRAME_AXIS_IS_Z: u32 = 1 << 5;

/// Which string [`FtHost::stack_string`] should return.
pub const FT_STRING_UNIT: u32 = 0;
/// The file's `ImageDescription`, verbatim.
pub const FT_STRING_DESCRIPTION: u32 = 1;
/// The name of channel `index`, when the file names them.
pub const FT_STRING_CHANNEL_NAME: u32 = 2;

/// Where a plugin puts its result. The host owns everything pushed here and
/// copies it before the call returns, so no allocation crosses the boundary.
///
/// # Order
///
/// `begin_image` before the first `push_plane`, and may be repeated before
/// it to restate the result; once a plane is pushed, another `begin_image`
/// is a second result and is refused. `set_info`, `set_channel` and
/// `set_channel_name` may come at any point up to `set_outcome`, before the
/// planes or after them: a host that writes planes into a file as they
/// arrive writes the description when it finishes the file. Each adds to or
/// replaces what was said before — a colour or name for the same index
/// replaces the earlier one, `set_info` replaces the earlier metadata — so
/// what is said last is what the result says.
///
/// A table is `begin_table`, its columns, then `end_table`, all before
/// `set_outcome`.
///
/// # Threads
///
/// The rule of [`FtHost`]: every call from the thread the plugin was called
/// on, one at a time. A plane pushed from a second thread while the first
/// is reading one through the host is two writers of the same host state.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtSink {
    pub struct_size: u32,
    pub _pad: u32,
    pub ctx: *mut c_void,

    /// Declare the result's shape. Must precede any `push_plane`.
    pub begin_image: unsafe extern "C" fn(
        ctx: *mut c_void,
        width: u32,
        height: u32,
        channels: u64,
        slices: u64,
        frames: u64,
        pixel_type: FtPixelType,
        name: FtStr,
    ) -> FtStatus,
    /// One plane, in `xyczt` order. `data` points at `len` *samples* of the
    /// declared type, aligned for it — a signed type's as its bits in the
    /// unsigned type of its width — and the host copies immediately. A null
    /// or misaligned `data` is `BadArgument`.
    pub push_plane:
        unsafe extern "C" fn(ctx: *mut c_void, data: *const c_void, len: u64) -> FtStatus,
    /// What to do with what was pushed.
    pub set_outcome:
        unsafe extern "C" fn(ctx: *mut c_void, kind: FtOutcomeKind, text: FtStr) -> FtStatus,
    /// Metadata for the result: what an importer read out of the file it just
    /// parsed. Optional — a filter transforming an open stack has nothing to
    /// add here, and the host keeps what the source already had.
    pub set_info: unsafe extern "C" fn(
        ctx: *mut c_void,
        info: *const FtStackInfo,
        unit: FtStr,
        description: FtStr,
    ) -> FtStatus,
    /// Colour one channel of the result, `0`-based.
    ///
    /// A callback rather than an array on [`FtSink::begin_image`], for the same
    /// reason `push_plane` is one: the count is not known to this contract in
    /// advance, and a repeated call needs no ownership rules. `rgb` is
    /// `0x00RRGGBB`. Optional; uncoloured channels get the host's defaults.
    ///
    /// `name` is ignored, and always has been: no host ever read it. A name
    /// goes through [`set_channel_name`](Self::set_channel_name), which can
    /// carry one without also forcing a colour.
    pub set_channel:
        unsafe extern "C" fn(ctx: *mut c_void, index: u64, name: FtStr, rgb: u32) -> FtStatus,

    /// Declare a chart. Must precede any [`push_series`](Self::push_series),
    /// and is finished by `set_outcome(FtOutcomeKind::Plot, ...)` like an image
    /// is.
    ///
    /// The x axis is two numbers rather than an array: it cannot be ragged, it
    /// cannot disagree with a series' length, and it covers what a calibrated
    /// axis actually is — seconds from a frame interval, microns from a z step.
    /// Both must be finite.
    ///
    /// `wants` is an [`FtSelectionKind`]: ask for a tool and the host arms it,
    /// then runs the plugin **again** whenever the regions change. There is no
    /// session and no second entry point — a run is still one call that returns
    /// and is done.
    pub begin_plot: unsafe extern "C" fn(
        ctx: *mut c_void,
        title: FtStr,
        x_label: FtStr,
        y_label: FtStr,
        x_start: f64,
        x_step: f64,
        wants: FtSelectionKind,
    ) -> FtStatus,
    /// One curve. `values` points at `len` `f32`s, which the host copies
    /// immediately; `len` may be zero, in which case `values` is never read.
    ///
    /// A non-finite value is a **gap**: the host breaks the line there rather
    /// than drawing through it, because a line across a hole asserts a
    /// measurement nobody made.
    ///
    /// `color` is `0x00RRGGBB`, or [`FT_COLOR_NONE`] to take the next colour
    /// from the host's palette.
    pub push_series: unsafe extern "C" fn(
        ctx: *mut c_void,
        label: FtStr,
        values: *const f32,
        len: u64,
        color: u32,
    ) -> FtStatus,

    /// Name one channel of the result, `0`-based.
    ///
    /// A name is part of the result's metadata, so it is kept only alongside
    /// what [`set_info`](Self::set_info) declared — a result that says nothing
    /// else about itself is shown the way an unannotated one is.
    pub set_channel_name:
        unsafe extern "C" fn(ctx: *mut c_void, index: u64, name: FtStr) -> FtStatus,

    /// Declare an animation of the 3D view, finished by
    /// `set_outcome(FtOutcomeKind::Animate, ...)`.
    ///
    /// `poses` points at `pose_count * floats_per_pose` `f32`s, which the
    /// host copies immediately. Each pose begins with a rotation of the volume
    /// about a point in the volume at the centre of the view — nine floats, row-major, in volume coordinates (x
    /// along the image's width, y its height, z through the slices) — relative
    /// to how it lay when the animation started. `floats_per_pose` is the
    /// stride, so that a later minor can append to a pose without changing
    /// this callback: a host reads the first [`FT_POSE_FLOATS`] of each and
    /// steps over the rest, and refuses a stride shorter than that.
    ///
    /// The `FT_ANIMATION_*` output selects playback, file export or a new window.
    /// File exports use `path` as the destination, with an empty path requesting a picker.
    /// `fps` sets the playback rate.
    pub set_animation: unsafe extern "C" fn(
        ctx: *mut c_void,
        fps: f32,
        output: u32,
        path: FtStr,
        poses: *const f32,
        pose_count: u64,
        floats_per_pose: u64,
    ) -> FtStatus,

    /// Set a whole 256-entry RGB lookup table for one result channel. `data`
    /// points at exactly [`FT_LUT_BYTES`] bytes in RGB order; the host copies
    /// them before returning.
    pub set_channel_lut:
        unsafe extern "C" fn(ctx: *mut c_void, index: u64, data: *const u8, len: u64) -> FtStatus,

    /// Finish the image currently being pushed, retaining it as one member of
    /// a later [`FtOutcomeKind::NewDocuments`] result. A new `begin_image` may
    /// follow. This is separate from `set_outcome`: it cannot accidentally
    /// turn a normal single-image result into several documents.
    pub finish_document: unsafe extern "C" fn(ctx: *mut c_void) -> FtStatus,

    /// Declare a table of results called `title`: a measurement's row per
    /// region, a count per group. Its columns follow, one call each, in the
    /// order they are shown; [`end_table`](Self::end_table) closes it, and
    /// `set_outcome(FtOutcomeKind::Table, ...)` shows it. Appended in minor
    /// 12.
    ///
    /// A column crosses whole, as a series of a plot does, rather than a call
    /// per cell: a table of a hundred thousand rows is a handful of calls.
    /// One table a run; a second `begin_table` is `BadArgument`.
    pub begin_table: unsafe extern "C" fn(ctx: *mut c_void, title: FtStr) -> FtStatus,
    /// One column of numbers: its name, what its values are in (`unit`, such
    /// as `"micron^2"`; empty for a plain number), and `len` `f64`s at
    /// `values`, aligned for them, which the host copies before returning.
    /// Every column is as long as the first one pushed, and one of another
    /// length is `BadArgument` with nothing of it kept. `len` may be zero,
    /// and then `values` is never read; otherwise a null or misaligned
    /// `values` is `BadArgument`. Appended in minor 12.
    pub push_column_f64: unsafe extern "C" fn(
        ctx: *mut c_void,
        name: FtStr,
        unit: FtStr,
        values: *const f64,
        len: u64,
    ) -> FtStatus,
    /// One column of whole numbers, `len` `i64`s at `values`, under
    /// [`push_column_f64`](Self::push_column_f64)'s rules. Appended in minor
    /// 12.
    pub push_column_i64: unsafe extern "C" fn(
        ctx: *mut c_void,
        name: FtStr,
        unit: FtStr,
        values: *const i64,
        len: u64,
    ) -> FtStatus,
    /// One column of text, `len` [`FtStr`]s at `values`, each one cell,
    /// under [`push_column_f64`](Self::push_column_f64)'s rules; the host
    /// copies every cell before returning, and a cell that is not UTF-8 is
    /// `BadArgument`. Appended in minor 12.
    pub push_column_str: unsafe extern "C" fn(
        ctx: *mut c_void,
        name: FtStr,
        unit: FtStr,
        values: *const FtStr,
        len: u64,
    ) -> FtStatus,
    /// Close the table [`begin_table`](Self::begin_table) declared: no column
    /// may follow, and it is what `set_outcome(FtOutcomeKind::Table, ...)`
    /// shows. A table the plugin did not close is refused there, so one the
    /// plugin gave up on half way is never shown as if it were whole.
    /// Appended in minor 12.
    pub end_table: unsafe extern "C" fn(ctx: *mut c_void) -> FtStatus,
}

/// The floats of a pose this minor defines: a 3×3 rotation, row-major. See
/// [`FtSink::set_animation`].
pub const FT_POSE_FLOATS: u64 = 9;

/// [`FtSink::set_animation`]'s `output`: play on the 3D view, looping.
pub const FT_ANIMATION_PLAY: u32 = 0;
/// [`FtSink::set_animation`]'s `output`: render every pose once and write the
/// frames as a TIFF, at full detail (see
/// `fasttiff_plugin_api::MovieResolution::Max`).
pub const FT_ANIMATION_SAVE_TIFF: u32 = 1;
/// [`FtSink::set_animation`]'s `output`: as [`FT_ANIMATION_SAVE_TIFF`], at the
/// size of the 3D view on screen. Added in minor 6; an older host refuses it.
pub const FT_ANIMATION_SAVE_TIFF_WINDOW: u32 = 2;
/// Open the render as a new document at full detail.
pub const FT_ANIMATION_NEW_WINDOW: u32 = 3;
/// Open the render as a new document at the on-screen resolution.
pub const FT_ANIMATION_NEW_WINDOW_VIEW_SIZE: u32 = 4;

/// No colour of its own: let the host choose. For [`FtSink::push_series`].
///
/// A sentinel because `Option<[u8; 3]>` has no C spelling and every value of a
/// bare `u32` in `0x00RRGGBB` range is a real colour. This one is out of that
/// range, so it cannot collide with one.
pub const FT_COLOR_NONE: u32 = 0xFFFF_FFFF;

/// Where a plugin declares its dialog, one control at a time.
///
/// A callback rather than a returned array, so the host owns the collection and
/// no ownership question arises at all.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtParamSink {
    pub struct_size: u32,
    pub _pad: u32,
    pub ctx: *mut c_void,
    pub push: unsafe extern "C" fn(ctx: *mut c_void, decl: *const FtParamDecl) -> FtStatus,
}

/// A processing plugin's entry points.
///
/// Stateless on purpose: there is no opaque instance handle whose lifetime both
/// sides must agree on, and nothing to leak if a call fails. A plugin that
/// needs state keeps it in its own statics, where its own allocator owns it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtPluginVtable {
    pub struct_size: u32,
    pub _pad: u32,
    /// Declare the dialog.
    pub params: unsafe extern "C" fn(host: *const FtHost, sink: *const FtParamSink) -> FtStatus,
    /// Do the work.
    pub run: unsafe extern "C" fn(
        host: *const FtHost,
        values: *const FtValue,
        value_count: u64,
        sink: *const FtSink,
    ) -> FtStatus,
    /// Why the last call returned a non-`Ok` status. Borrowed from the plugin;
    /// the host copies it at once.
    pub last_error: unsafe extern "C" fn() -> FtStr,
}

/// An importer's entry points.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtImporterVtable {
    pub struct_size: u32,
    pub _pad: u32,
    /// How sure this importer is about a file, given its first bytes.
    /// Returns an [`FtConfidence`].
    pub probe: unsafe extern "C" fn(path: FtStr, head: *const u8, head_len: u64) -> u32,
    /// Declare a dialog for this file, if any.
    pub params: unsafe extern "C" fn(path: FtStr, sink: *const FtParamSink) -> FtStatus,
    /// Read the file into `sink`.
    pub import: unsafe extern "C" fn(
        path: FtStr,
        values: *const FtValue,
        value_count: u64,
        host: *const FtHost,
        sink: *const FtSink,
    ) -> FtStatus,
    pub last_error: unsafe extern "C" fn() -> FtStr,
}

open_enum! {
    /// How sure an importer is. Matches `fasttiff_plugin_api::Confidence`.
    ///
    /// Carried as a bare `u32` in [`FtImporterVtable::probe`]'s return, because
    /// that is the only place it crosses.
    FtConfidence {
        No = 0,
        Maybe = 1,
        Certain = 2,
    }
}

/// One file type an importer offers.///
/// **Arrayed: this struct's size is frozen.** It is passed as `*const` plus a
/// count, so both sides walk it with `ptr.add(i)` — using *their own*
/// `size_of` as the stride. Appending a field would change that stride on one
/// side only, and every element after the first would be read from the wrong
/// address: the append-a-field rule that the rest of this contract relies on
/// does not reach through an array. To carry more per-element data in a later
/// version, add a *parallel* array with its own count, or a new struct; never
/// grow this one. The `const` block of layout assertions below pins the size,
/// so a well-meaning addition fails the build rather than a user's microscope.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtFileType {
    pub struct_size: u32,
    pub _pad: u32,
    pub description: FtStr,
    /// Lowercase, without the dot.
    pub extensions: *const FtStr,
    pub extension_count: u64,
}

/// An exporter's entry points.
///
/// Smaller than an importer's, and the difference is the whole shape of the
/// two: an importer hands back an image the host then owns, so its result
/// crosses through a sink; an exporter is given the host and a path and writes
/// the file itself, so nothing comes back but a status.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtExporterVtable {
    pub struct_size: u32,
    pub _pad: u32,
    /// Declare a dialog for this export, if any.
    pub params: unsafe extern "C" fn(host: *const FtHost, sink: *const FtParamSink) -> FtStatus,
    /// Write the open stack to `path`.
    pub export: unsafe extern "C" fn(
        path: FtStr,
        values: *const FtValue,
        value_count: u64,
        host: *const FtHost,
    ) -> FtStatus,
    pub last_error: unsafe extern "C" fn() -> FtStr,
}

/// An exporter being registered.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtExporterDesc {
    pub struct_size: u32,
    pub _pad: u32,
    pub id: FtStr,
    pub name: FtStr,
    pub version: FtStr,
    pub author: FtStr,
    pub description: FtStr,
    pub file_types: *const FtFileType,
    pub file_type_count: u64,
    pub vtable: *const FtExporterVtable,
}

/// A plugin being registered.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtPluginDesc {
    pub struct_size: u32,
    pub _pad: u32,
    pub id: FtStr,
    pub name: FtStr,
    pub menu_path: FtStr,
    pub version: FtStr,
    pub author: FtStr,
    pub description: FtStr,
    pub vtable: *const FtPluginVtable,
}

/// An importer being registered.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtImporterDesc {
    pub struct_size: u32,
    pub _pad: u32,
    pub id: FtStr,
    pub name: FtStr,
    pub version: FtStr,
    pub author: FtStr,
    pub description: FtStr,
    pub file_types: *const FtFileType,
    pub file_type_count: u64,
    pub vtable: *const FtImporterVtable,
}

/// What the plugin registers itself through, handed to [`FtQueryFn`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FtRegistrar {
    pub struct_size: u32,
    /// The host's ABI minor version. A plugin built against a newer minor must
    /// not use fields the host does not have.
    pub host_abi_minor: u32,
    pub ctx: *mut c_void,
    /// The plugin's ABI minor version, written by the plugin. What the host
    /// tells it is held to this minor: a stack whose [`FtPixelType`] came in
    /// a later minor is reported to it as `F32`, and read as `f32`, its
    /// native read included. A plugin that writes nothing here is held to
    /// minor 0. `fasttiff-plugin`'s registrations write the minor they were
    /// built against.
    pub plugin_abi_minor: u32,
    pub _pad: u32,
    pub add_plugin: unsafe extern "C" fn(ctx: *mut c_void, desc: *const FtPluginDesc) -> FtStatus,
    pub add_importer:
        unsafe extern "C" fn(ctx: *mut c_void, desc: *const FtImporterDesc) -> FtStatus,
    /// Appended in minor 1. A plugin must check
    /// [`FtRegistrar::WITH_EXPORTERS`] with [`covers`] before calling it — an
    /// older host's table stops at `add_importer`, and reading past it is
    /// reading whatever follows the allocation.
    pub add_exporter:
        unsafe extern "C" fn(ctx: *mut c_void, desc: *const FtExporterDesc) -> FtStatus,
}

impl FtRegistrar {
    /// Through `add_importer`: every version of this contract has had it.
    pub const CORE: usize =
        core::mem::offset_of!(FtRegistrar, add_importer) + core::mem::size_of::<*const ()>();

    /// Through `add_exporter`, which minor 1 appended. A host that declares
    /// less than this cannot take an exporter, and a plugin carrying one skips
    /// registering it rather than failing to load — the filters and importers
    /// in the same library still work.
    pub const WITH_EXPORTERS: usize =
        core::mem::offset_of!(FtRegistrar, add_exporter) + core::mem::size_of::<*const ()>();
}

// ------------------------------------------------------------ layout, pinned
//
// Asserted in a `const` block rather than a `#[test]`, deliberately.
//
// A layout is a compile-time property, so a compile-time assertion checks it
// for **every target this crate is built for** — including the 32-bit ones
// nobody runs a test suite on. The runtime version could only check the host
// that happened to run `cargo test`, and the earlier form of these tests
// quietly returned early on any target that was not 64-bit, which meant they
// passed green on i686 while asserting nothing at all.
//
// Reordering a field, changing a type, or inserting one anywhere but the end
// now fails the build, on the target where it is wrong, before anything ships.
// The alternative is a plugin built last year reading a host's struct with last
// year's offsets and getting silent nonsense.
//
// When the contract genuinely grows, a field is *appended* and `ABI_MINOR` is
// bumped; the numbers below then change only by adding new ones. The two
// arrayed structs are the exception — see their doc comments.
const _: () = {
    use core::mem::{align_of, offset_of, size_of};

    // Every struct that crosses begins with `struct_size`, or the versioning
    // scheme has nothing to stand on.
    assert!(offset_of!(FtStr, ptr) == 0);
    assert!(offset_of!(FtParamDecl, struct_size) == 0);
    assert!(offset_of!(FtValue, struct_size) == 0);
    assert!(offset_of!(FtImageInfo, struct_size) == 0);
    assert!(offset_of!(FtChannelView, struct_size) == 0);
    assert!(offset_of!(FtViewParams, struct_size) == 0);
    assert!(offset_of!(FtHost, struct_size) == 0);
    assert!(offset_of!(FtStackInfo, struct_size) == 0);
    assert!(offset_of!(FtSink, struct_size) == 0);
    assert!(offset_of!(FtParamSink, struct_size) == 0);
    assert!(offset_of!(FtPluginVtable, struct_size) == 0);
    assert!(offset_of!(FtImporterVtable, struct_size) == 0);
    assert!(offset_of!(FtFileType, struct_size) == 0);
    assert!(offset_of!(FtPluginDesc, struct_size) == 0);
    assert!(offset_of!(FtImporterDesc, struct_size) == 0);
    assert!(offset_of!(FtExporterVtable, struct_size) == 0);
    assert!(offset_of!(FtExporterDesc, struct_size) == 0);
    assert!(offset_of!(FtRegistrar, struct_size) == 0);

    // The open enumerations are `u32` on the wire.
    assert!(size_of::<FtStatus>() == 4);
    assert!(size_of::<FtPixelType>() == 4);
    assert!(size_of::<FtParamKind>() == 4);
    assert!(size_of::<FtOutcomeKind>() == 4);
    assert!(size_of::<FtConfidence>() == 4);
    assert!(size_of::<FtSelectionKind>() == 4);

    // A pointer followed by a `u64` is 8-aligned on every target, so these
    // sizes are the same on 32- and 64-bit and can be written as one number.
    assert!(size_of::<FtStr>() == 16);
    assert!(align_of::<FtStr>() == 8);
    assert!(offset_of!(FtStr, len) == 8);

    assert!(size_of::<FtImageInfo>() == 48);
    assert!(offset_of!(FtImageInfo, width) == 4);
    assert!(offset_of!(FtImageInfo, height) == 8);
    assert!(offset_of!(FtImageInfo, samples_per_pixel) == 12);
    assert!(offset_of!(FtImageInfo, channels) == 16);
    assert!(offset_of!(FtImageInfo, slices) == 24);
    assert!(offset_of!(FtImageInfo, frames) == 32);
    assert!(offset_of!(FtImageInfo, pixel_type) == 40);

    assert!(size_of::<FtChannelView>() == 24);
    assert!(offset_of!(FtChannelView, min) == 8);
    assert!(offset_of!(FtChannelView, max) == 12);
    assert!(offset_of!(FtChannelView, enabled) == 16);

    assert!(offset_of!(FtViewParams, volume_view) == 4);
    assert!(offset_of!(FtViewParams, frame_index) == 8);
    assert!(offset_of!(FtViewParams, shown_channels) == 16);
    assert!(offset_of!(FtViewParams, volume_mode) == 24);
    assert!(offset_of!(FtViewParams, density) == 32);
    assert!(offset_of!(FtViewParams, iso) == 36);
    assert!(offset_of!(FtViewParams, eye) == 40);

    assert!(offset_of!(FtParamDecl, kind) == 4);
    assert!(offset_of!(FtParamDecl, key) == 8);
    assert!(offset_of!(FtParamDecl, label) == 24);
    assert!(offset_of!(FtParamDecl, help) == 40);

    assert!(offset_of!(FtValue, kind) == 4);
    assert!(offset_of!(FtValue, key) == 8);

    assert!(offset_of!(FtFileType, description) == 8);

    // Arrayed, so their size is part of the contract in a way the others' is
    // not: both sides walk them with their own `size_of` as the stride.
    assert!(size_of::<FtValue>() == 64);
    assert!(size_of::<FtFileType>() == 40);
    assert!(align_of::<FtValue>() == 8);
    assert!(align_of::<FtFileType>() == 8);

    // The tables are a size, a pad, and then nothing but pointers, so their
    // size scales with the target's pointer width rather than being fixed.
    let p = size_of::<*const u8>();
    assert!(size_of::<FtPluginVtable>() == 8 + 3 * p);
    assert!(size_of::<FtImporterVtable>() == 8 + 4 * p);
    assert!(size_of::<FtExporterVtable>() == 8 + 3 * p);
    assert!(size_of::<FtParamSink>() == 8 + 2 * p);
    assert!(size_of::<FtSink>() == 8 + 17 * p);
    assert!(size_of::<FtHost>() == 8 + 25 * p);

    // The append rule, pinned. `CORE` is what an older host declares, so it
    // has to end exactly where the appended field begins; and the appended
    // field has to be the last one, or the next append lands in the middle of
    // the struct and every existing `covers` check silently means something
    // else.
    assert!(FtRegistrar::CORE == offset_of!(FtRegistrar, add_exporter));
    assert!(FtRegistrar::WITH_EXPORTERS == size_of::<FtRegistrar>());

    // The same rule for the two tables minors 2 to 12 appended to. `CORE` still
    // ends where the first optional field begins, and the newest field is last
    // — which is what every `ft_covers!` check in the workspace assumes, and
    // what the stub-the-uncovered-tail code in `fasttiff-plugin` relies on.
    assert!(FtSink::CORE == offset_of!(FtSink, set_info));
    assert!(offset_of!(FtSink, push_series) + p == offset_of!(FtSink, set_channel_name));
    assert!(offset_of!(FtSink, set_channel_name) + p == offset_of!(FtSink, set_animation));
    assert!(offset_of!(FtSink, set_animation) + p == offset_of!(FtSink, set_channel_lut));
    assert!(offset_of!(FtSink, set_channel_lut) + p == offset_of!(FtSink, finish_document));
    assert!(offset_of!(FtSink, finish_document) + p == offset_of!(FtSink, begin_table));
    assert!(offset_of!(FtSink, begin_table) + p == offset_of!(FtSink, push_column_f64));
    assert!(offset_of!(FtSink, push_column_f64) + p == offset_of!(FtSink, push_column_i64));
    assert!(offset_of!(FtSink, push_column_i64) + p == offset_of!(FtSink, push_column_str));
    assert!(offset_of!(FtSink, push_column_str) + p == offset_of!(FtSink, end_table));
    assert!(offset_of!(FtSink, end_table) + p == size_of::<FtSink>());
    assert!(FtHost::CORE == offset_of!(FtHost, stack_info));
    assert!(offset_of!(FtHost, param_value) + p == offset_of!(FtHost, channel_lut));
    assert!(offset_of!(FtHost, channel_lut) + p == offset_of!(FtHost, animating));
    assert!(offset_of!(FtHost, animating) + p == offset_of!(FtHost, read_plane_native));
    assert!(offset_of!(FtHost, read_plane_native) + p == offset_of!(FtHost, read_plane_f64));
    assert!(offset_of!(FtHost, read_plane_f64) + p == offset_of!(FtHost, check_plane));
    assert!(offset_of!(FtHost, check_plane) + p == offset_of!(FtHost, selection_vertices));
    assert!(offset_of!(FtHost, selection_vertices) + p == offset_of!(FtHost, read_region_native));
    assert!(offset_of!(FtHost, read_region_native) + p == offset_of!(FtHost, read_region_f32));
    assert!(offset_of!(FtHost, read_region_f32) + p == offset_of!(FtHost, read_region_f64));
    assert!(offset_of!(FtHost, read_region_f64) + p == size_of::<FtHost>());
    assert!(FT_LUT_BYTES == 768);
    // The minor the newest field was appended in, beside the assertions an
    // append has to move: one that moves them without the bump fails here.
    assert!(ABI_MINOR == 12);

    // Carried by value into a plugin's own allocation, so its prologue is
    // where a shorter one is detected. Grown in minor 11 from 24 bytes, the
    // size a plugin built before declares, by two `u32`s, so its alignment
    // is still a `u32`'s and an older plugin's allocation still fits it.
    assert!(size_of::<FtRoi>() == 32);
    assert!(align_of::<FtRoi>() == 4);
    assert!(offset_of!(FtRoi, struct_size) == 0);
    assert!(offset_of!(FtRoi, shape) == 4);
    assert!(offset_of!(FtRoi, x) == 8);
    assert!(offset_of!(FtRoi, y) == 12);
    assert!(offset_of!(FtRoi, w) == 16);
    assert!(offset_of!(FtRoi, h) == 20);
    assert!(offset_of!(FtRoi, line_width) == 24);
    assert!(offset_of!(FtRoi, vertex_count) == 28);
    assert!(FT_SHAPE_RECT == 0);
    assert!(FT_SHAPE_ELLIPSE == 1);
    assert!(FT_SHAPE_POLYGON == 2);
    assert!(FT_SHAPE_POLYLINE == 3);
    assert!(FT_SHAPE_POINTS == 4);

    assert!(size_of::<FtStackInfo>() == 64);
    assert!(offset_of!(FtStackInfo, mode) == 4);
    assert!(offset_of!(FtStackInfo, present) == 8);
    assert!(offset_of!(FtStackInfo, spacing_x) == 16);
    assert!(offset_of!(FtStackInfo, calibration_scale) == 56);

    // The wire numbers of every open enumeration. Renumbering silently changes
    // what a plugin built against the old values is telling the host.
    assert!(FtStatus::Ok.0 == 0);
    assert!(FtStatus::Error.0 == 1);
    assert!(FtStatus::Cancelled.0 == 2);
    assert!(FtStatus::Panic.0 == 3);
    assert!(FtStatus::Unsupported.0 == 4);
    assert!(FtStatus::BadArgument.0 == 5);
    assert!(FtStatus::OutOfRange.0 == 6);

    assert!(FtPixelType::U8.0 == 0);
    assert!(FtPixelType::U16.0 == 1);
    assert!(FtPixelType::I16.0 == 2);
    assert!(FtPixelType::F32.0 == 3);
    assert!(FtPixelType::U32.0 == 4);
    assert!(FtPixelType::I32.0 == 5);
    assert!(FtPixelType::F64.0 == 6);

    assert!(FtParamKind::Int.0 == 0);
    assert!(FtParamKind::Float.0 == 1);
    assert!(FtParamKind::Bool.0 == 2);
    assert!(FtParamKind::Choice.0 == 3);
    assert!(FtParamKind::Text.0 == 4);
    assert!(FtParamKind::Path.0 == 5);
    assert!(FtParamKind::Label.0 == 6);
    assert!(FtParamKind::Section.0 == 7);
    assert!(FtParamKind::Action.0 == 8);
    assert!(FtParamKind::Radio.0 == 9);

    assert!(FtConfidence::No.0 == 0);
    assert!(FtConfidence::Maybe.0 == 1);
    assert!(FtConfidence::Certain.0 == 2);

    assert!(FtOutcomeKind::Nothing.0 == 0);
    assert!(FtOutcomeKind::Message.0 == 1);
    assert!(FtOutcomeKind::NewDocument.0 == 2);
    assert!(FtOutcomeKind::SaveToFile.0 == 3);
    assert!(FtOutcomeKind::Plot.0 == 4);
    assert!(FtOutcomeKind::ReplaceDocument.0 == 5);
    assert!(FtOutcomeKind::Animate.0 == 6);
    assert!(FtOutcomeKind::StopAnimation.0 == 7);
    assert!(FtOutcomeKind::SelectRegion.0 == 8);
    assert!(FtOutcomeKind::NewDocuments.0 == 9);
    assert!(FtOutcomeKind::Table.0 == 10);

    assert!(FT_POSE_FLOATS == 9);
    assert!(FT_ANIMATION_PLAY == 0);
    assert!(FT_ANIMATION_SAVE_TIFF == 1);
    assert!(FT_ANIMATION_SAVE_TIFF_WINDOW == 2);
    assert!(FT_ANIMATION_NEW_WINDOW == 3);
    assert!(FT_ANIMATION_NEW_WINDOW_VIEW_SIZE == 4);

    assert!(FtSelectionKind::None.0 == 0);
    assert!(FtSelectionKind::Regions.0 == 1);

    // Out of the `0x00RRGGBB` range every real colour is in, or it could not
    // mean "no colour".
    assert!(FT_COLOR_NONE > 0x00FF_FFFF);
};

/// Whether `name` is the entry symbol this ABI's host looks up.
///
/// A symbol name cannot be built from a constant, so `export_plugin!` spells
/// `ft_plugin_v1_query` out as a literal. This lets the macro assert, at
/// compile time in every plugin, that its literal still matches
/// [`QUERY_SYMBOL`] — otherwise bumping [`ABI_MAJOR`] would update the constant
/// and the host's lookup while leaving every plugin quietly exporting the old
/// name.
pub const fn is_query_symbol(name: &[u8]) -> bool {
    if name.len() != QUERY_SYMBOL.len() {
        return false;
    }
    let mut i = 0;
    while i < name.len() {
        if name[i] != QUERY_SYMBOL[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(test)]
#[path = "layout_tests.rs"]
mod layout_tests;
