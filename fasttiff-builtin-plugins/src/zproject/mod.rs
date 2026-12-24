//! Z Project: flatten one of a stack's axes with a per-pixel statistic.
//!
//! # The result's type
//!
//! Max and Min pick one of the samples, so they are taken in the stack's own
//! type and give a result in it, as ImageJ's do: the maximum of a 16-bit
//! stack is a 16-bit plane, exact and half the bytes of a float one, and that
//! of a stack of 32-bit integers keeps 16 777 217, which `f32` cannot hold.
//! Exact for a stack whose frames share frame 0's format; a frame stored in
//! another is clamped into frame 0's type as it is read ([`Extremes`]).
//!
//! Sum and Mean add, in `f64` ([`Sums`]), and give a float. Mean gives `f32`
//! for a stack of 16-bit or narrower samples or of `f32` floats, and `F64`
//! for 32-bit integers and doubles, whose means `f32` would round. Sum gives
//! `F64` for doubles and `f32` for everything else, integers of every width
//! included: each pixel's sum is exact up to 2^24 and rounded once past it.

use fasttiff_plugin_api::{
    HostContext, HostContextExt, ImageInfo, ImageResult, Lane, Outcome, ParamDecl, ParamKind,
    Params, PixelType, Plane, PlaneData, Plugin, PluginError, PluginInfo,
};

/// An axis a projection can run along.
///
/// Not every stack has both, and one with a single plane along an axis has
/// nothing to project there — flattening it would be a copy. So the dialog is
/// offered only the axes that exist, which is why this is a list rather than a
/// fixed pair.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Axis {
    Z,
    T,
}

impl Axis {
    fn label(self) -> &'static str {
        match self {
            Axis::Z => "Z (slices)",
            Axis::T => "T (frames)",
        }
    }

    /// The suffix on the result's name, so two projections of one stack are
    /// told apart by what they are rather than by the order they were made in.
    fn tag(self) -> &'static str {
        match self {
            Axis::Z => "z",
            Axis::T => "t",
        }
    }

    /// How many planes this stack has along the axis.
    fn depth(self, info: &ImageInfo) -> usize {
        match self {
            Axis::Z => info.slices,
            Axis::T => info.frames,
        }
    }
}

/// The per-pixel statistic, in dialog order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Method {
    Max,
    Mean,
    Min,
    Sum,
}

impl Method {
    /// Dialog order: the choice's index is a position in this list.
    const ALL: [Method; 4] = [Method::Max, Method::Mean, Method::Min, Method::Sum];

    fn label(self) -> &'static str {
        match self {
            Method::Max => "Maximum",
            Method::Mean => "Mean",
            Method::Min => "Minimum",
            Method::Sum => "Sum",
        }
    }

    /// The end of the result's name.
    fn tag(self) -> &'static str {
        match self {
            Method::Max => "max",
            Method::Mean => "mean",
            Method::Min => "min",
            Method::Sum => "sum",
        }
    }

    /// The type of the result this gives for a stack of `source`; see the
    /// module's docs.
    fn result_type(self, source: PixelType) -> PixelType {
        match (self, source) {
            (Method::Max | Method::Min, _) => source,
            (_, PixelType::F64) | (Method::Mean, PixelType::U32 | PixelType::I32) => PixelType::F64,
            _ => PixelType::F32,
        }
    }
}

/// What one output plane is gathered in while the axis is walked: what its
/// planes are read as, how a group of them is added in, and the plane it
/// gives at the end. One for each statistic and sample type, so a group is
/// added by a loop with nothing to decide per sample.
trait Gather {
    /// What a plane is read into.
    type Sample: Copy + Default;
    /// Read `plane` into `buf`, sized to it if it is not already.
    fn read(
        host: &mut dyn HostContext,
        plane: Plane,
        buf: &mut Vec<Self::Sample>,
    ) -> Result<(), PluginError>;
    /// Add a group of planes, in order.
    fn add(&mut self, planes: &[Vec<Self::Sample>]);
    /// The output plane, after `depth` planes were added.
    fn finish(self, depth: usize) -> PlaneData;
}

// ----------------------------------------------------------- Max and Min

/// A stack's sample type as Max and Min take it: the lane its planes travel
/// in, and the order of its samples. Signed samples travel as their bits in
/// the unsigned lane of their width, so `I16` and `I32` compare their lanes'
/// bits as the signed numbers they are.
trait Ordered {
    type Lane: Lane;
    /// Below every sample, where a maximum starts. For floats, minus
    /// infinity: a pixel that is `NaN` in every plane stays there, as it did
    /// when Max was taken in `f32` for every type.
    const LOWEST: Self::Lane;
    /// Above every sample, where a minimum starts.
    const HIGHEST: Self::Lane;
    /// The larger. For floats `f32::max` and `f64::max`, which pass over a
    /// `NaN`.
    fn max(a: Self::Lane, b: Self::Lane) -> Self::Lane;
    /// The smaller, as [`max`](Self::max).
    fn min(a: Self::Lane, b: Self::Lane) -> Self::Lane;
}

macro_rules! ordered {
    // A type whose lane is itself.
    ($name:ident: $lane:ty, $lowest:expr, $highest:expr) => {
        struct $name;
        impl Ordered for $name {
            type Lane = $lane;
            const LOWEST: $lane = $lowest;
            const HIGHEST: $lane = $highest;
            #[inline(always)]
            fn max(a: $lane, b: $lane) -> $lane {
                a.max(b)
            }
            #[inline(always)]
            fn min(a: $lane, b: $lane) -> $lane {
                a.min(b)
            }
        }
    };
    // A signed type, carried as its bits in the unsigned lane of its width.
    ($name:ident: $lane:ty as $signed:ty) => {
        struct $name;
        impl Ordered for $name {
            type Lane = $lane;
            const LOWEST: $lane = <$signed>::MIN as $lane;
            const HIGHEST: $lane = <$signed>::MAX as $lane;
            #[inline(always)]
            fn max(a: $lane, b: $lane) -> $lane {
                (a as $signed).max(b as $signed) as $lane
            }
            #[inline(always)]
            fn min(a: $lane, b: $lane) -> $lane {
                (a as $signed).min(b as $signed) as $lane
            }
        }
    };
}

ordered!(U8: u8, u8::MIN, u8::MAX);
ordered!(U16: u16, u16::MIN, u16::MAX);
ordered!(I16: u16 as i16);
ordered!(U32: u32, u32::MIN, u32::MAX);
ordered!(I32: u32 as i32);
ordered!(F32: f32, f32::NEG_INFINITY, f32::INFINITY);
ordered!(F64: f64, f64::NEG_INFINITY, f64::INFINITY);

/// Max or Min of a stack of `K`, kept in `K`'s own lane.
///
/// The extreme of a set is one of its members, so nothing wider than the
/// samples could hold more, and taken in their own type it is exact for
/// every type: `f32` rounded 32-bit integers past 2^24 and doubles. Each
/// plane is read as it is stored
/// ([`read_plane_native_vec`](HostContextExt::read_plane_native_vec)), a
/// copy where the file holds it as one run, with nothing converted on the
/// way, and the accumulator is as wide as a sample: for a 16-bit stack, half
/// the bytes an `f32` one moved through every pass.
///
/// Exact, that is, for a stack whose frames are stored as frame 0 is, which
/// is the type the host reports. A frame stored in another format arrives in
/// frame 0's type, rounded and clamped to it by the host, as any plane read
/// in the stack's type does: a frame of unsigned 16-bit samples in a stack
/// whose frame 0 is signed gives 40 000 as 32 767, and so can its maximum.
/// The host logs a note for the run when that changes a value. Sum and Mean,
/// which read the file's units, add 40 000 as itself.
enum Extremes<K: Ordered> {
    Max(Vec<K::Lane>),
    Min(Vec<K::Lane>),
}

impl<K: Ordered> Extremes<K> {
    fn new(method: Method, n_px: usize) -> Self {
        match method {
            Method::Min => Extremes::Min(vec![K::HIGHEST; n_px]),
            _ => Extremes::Max(vec![K::LOWEST; n_px]),
        }
    }
}

impl<K: Ordered> Gather for Extremes<K> {
    type Sample = K::Lane;

    fn read(
        host: &mut dyn HostContext,
        plane: Plane,
        buf: &mut Vec<K::Lane>,
    ) -> Result<(), PluginError> {
        host.read_plane_native_vec(plane, buf)
    }

    fn add(&mut self, planes: &[Vec<K::Lane>]) {
        match self {
            Extremes::Max(acc) => fold(acc, planes, |a, v| *a = K::max(*a, v)),
            Extremes::Min(acc) => fold(acc, planes, |a, v| *a = K::min(*a, v)),
        }
    }

    fn finish(self, _depth: usize) -> PlaneData {
        match self {
            Extremes::Max(acc) | Extremes::Min(acc) => K::Lane::plane(acc),
        }
    }
}

// ----------------------------------------------------------- Sum and Mean

/// What Sum and Mean read a plane as: the file's units, in `f32` for stacks
/// of 16-bit or narrower samples and of `f32` floats, every value of which
/// it holds, and in `f64` for 32-bit integers and doubles, which `f32` would
/// round before they were added. In the file's units rather than the stack's
/// type, so a frame stored with another sign than frame 0 adds its own
/// values rather than those clamped into the reported type.
trait Value: Copy + Default {
    fn read(
        host: &mut dyn HostContext,
        plane: Plane,
        buf: &mut Vec<Self>,
    ) -> Result<(), PluginError>;
    /// The value, exactly.
    fn wide(self) -> f64;
    /// The value as an `f32` run adds it: exact for the samples runs are
    /// kept for ([`Sums`]), which are all read as `f32`.
    fn narrow(self) -> f32;
}

impl Value for f32 {
    fn read(
        host: &mut dyn HostContext,
        plane: Plane,
        buf: &mut Vec<f32>,
    ) -> Result<(), PluginError> {
        host.read_plane_f32(plane, buf)
    }
    #[inline(always)]
    fn wide(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)]
    fn narrow(self) -> f32 {
        self
    }
}

impl Value for f64 {
    fn read(
        host: &mut dyn HostContext,
        plane: Plane,
        buf: &mut Vec<f64>,
    ) -> Result<(), PluginError> {
        host.read_plane_f64(plane, buf)
    }
    #[inline(always)]
    fn wide(self) -> f64 {
        self
    }
    #[inline(always)]
    fn narrow(self) -> f32 {
        self as f32
    }
}

/// Per-pixel sums in `f64`, gathered through `f32` while that is exact.
///
/// An `f32` running sum stops being exact once it passes 2^24 — a thousand
/// 16-bit planes of about 40 000 get there after about 410, and from then on
/// every odd sample is rounded — so the sums are kept in `f64`, and the
/// result is rounded once, at the end, to its type.
///
/// An `f64` accumulator is twice the bytes of an `f32` one: every pass over
/// it moves twice as much, and it stops fitting in the cache beside the
/// plane at half the plane size. Adding each plane straight into `f64` made
/// Mean 48% slower on 16-bit planes of 2048 x 2048. A stack of 8- or 16-bit
/// integers does not need to pay that: its samples are whole numbers no
/// larger than 65 535, so up to 2^24 / 65 535 = 256 of them add up in `f32`
/// without a single rounding, and that partial sum then goes into the `f64`
/// total once per run. Every partial sum is exact and so is every total
/// below 2^53, so the result is the one adding each sample straight into
/// `f64` gives, at the cost of an `f32` sum; a stack no deeper than one run
/// never makes the `f64` total at all.
///
/// A float stack, whose samples have fractions, does add each one into
/// `f64`, and pays for the wider accumulator. Against the `f32` running sum
/// this replaced, Mean of float planes was 27% slower at 512 x 512, 50% at
/// 1024 x 1024 and 55% at 1448 x 1448 and 2048 x 1024, sizes whose `f32`
/// sum stayed in the cache; 7-9% slower from 2048 x 1536 to 2048 x 2048,
/// where [`group_len`] adds planes in groups; and 39% at 4096 x 4096, whose
/// planes are too big to group. That is the price, for now, of float sums
/// that do not drift. So does a stack of 32-bit integers, whose samples are
/// past what a run of even two can add in `f32` exactly; its planes are read
/// as `f64` ([`Value`]).
///
/// Which of the two a stack is comes from the type the host reports for
/// frame 0 ([`ImageInfo::pixel_type`]), so the runs are only as exact as
/// that report: samples with fractions in a stack reported as `U16` would
/// have their sums rounded to `f32` within each run. The host reports half
/// floats as `F32`. It does take a stack whose later frames have another
/// sample format than frame 0's, half floats after 16-bit integers say, and
/// reports frame 0's, so the runs trust frame 0's format: the sums of such
/// a stack can round within a run.
struct Sums {
    /// The sums of the runs closed so far. With runs it is empty until the
    /// first one closes, so a stack no deeper than one run never has it.
    total: Vec<f64>,
    /// The partial sums of the current run; empty when there are no runs.
    run: Vec<f32>,
    /// Planes a run may hold: 1 when there are no runs.
    run_len: usize,
    /// Planes the current run holds.
    in_run: usize,
}

impl Sums {
    fn new(n_px: usize, pixel_type: PixelType) -> Self {
        // The largest magnitude a sample of an integer type can have when it
        // is read as `f32`; none for floats. A frame whose sign differs from
        // the first frame's is read as it is stored, so a 16-bit stack
        // reported as signed can still hold 65 535.
        let largest: Option<u32> = match pixel_type {
            PixelType::U8 => Some(255),
            PixelType::U16 | PixelType::I16 => Some(65_535),
            // A 32-bit integer is past what a run of even two can add in
            // `f32` exactly, so it is summed as a float is, straight into
            // the `f64` total.
            PixelType::F32 | PixelType::U32 | PixelType::I32 | PixelType::F64 => None,
        };
        let run_len = largest.map_or(1, |m| ((1u32 << 24) / m) as usize);
        let runs = run_len > 1;
        Sums {
            total: vec![0.0; if runs { 0 } else { n_px }],
            run: vec![0.0; if runs { n_px } else { 0 }],
            run_len,
            in_run: 0,
        }
    }

    /// Add `planes`, in order, closing a run whenever it is full.
    fn add<S: Value>(&mut self, planes: &[Vec<S>]) {
        if self.run_len == 1 {
            fold(&mut self.total, planes, |s, v| *s += v.wide());
            return;
        }
        let mut rest = planes;
        while !rest.is_empty() {
            let (now, later) = rest.split_at(rest.len().min(self.run_len - self.in_run));
            fold(&mut self.run, now, |s, v| *s += v.narrow());
            self.in_run += now.len();
            if self.in_run == self.run_len {
                self.close_run();
            }
            rest = later;
        }
    }

    /// Move the run's partial sums into the total.
    fn close_run(&mut self) {
        if self.total.is_empty() {
            // The first run to close: its sums are the total so far.
            self.total = self.run.iter().map(|&r| f64::from(r)).collect();
            self.run.fill(0.0);
        } else {
            for (s, r) in self.total.iter_mut().zip(&mut self.run) {
                *s += f64::from(*r);
                *r = 0.0;
            }
        }
        self.in_run = 0;
    }

    /// Every pixel's sum through `out`, as `pixel_type`, `F32` or `F64`.
    /// With runs, which only a stack of `f32` results keeps, the output
    /// takes the run's buffer, and the run still open is added in on the
    /// way; without, an `F64` output takes the total's.
    fn finish(self, out: impl Fn(f64) -> f64, pixel_type: PixelType) -> PlaneData {
        if self.run_len == 1 {
            return match pixel_type {
                PixelType::F64 => {
                    let mut total = self.total;
                    total.iter_mut().for_each(|s| *s = out(*s));
                    PlaneData::F64(total)
                }
                _ => PlaneData::F32(self.total.iter().map(|&s| out(s) as f32).collect()),
            };
        }
        let mut run = self.run;
        if self.total.is_empty() {
            run.iter_mut().for_each(|r| *r = out(f64::from(*r)) as f32);
        } else {
            for (r, &s) in run.iter_mut().zip(&self.total) {
                *r = out(s + f64::from(*r)) as f32;
            }
        }
        PlaneData::F32(run)
    }
}

/// Sum or Mean, of planes read as `S`.
struct Summed<S> {
    sums: Sums,
    mean: bool,
    /// The result's type: [`Method::result_type`].
    pixel_type: PixelType,
    read_as: std::marker::PhantomData<fn() -> S>,
}

impl<S> Summed<S> {
    fn new(method: Method, n_px: usize, source: PixelType) -> Self {
        Summed {
            sums: Sums::new(n_px, source),
            mean: method == Method::Mean,
            pixel_type: method.result_type(source),
            read_as: std::marker::PhantomData,
        }
    }
}

impl<S: Value> Gather for Summed<S> {
    type Sample = S;

    fn read(host: &mut dyn HostContext, plane: Plane, buf: &mut Vec<S>) -> Result<(), PluginError> {
        S::read(host, plane, buf)
    }

    fn add(&mut self, planes: &[Vec<S>]) {
        self.sums.add(planes);
    }

    fn finish(self, depth: usize) -> PlaneData {
        if self.mean {
            // Divided rather than multiplied by a reciprocal, which is not
            // exact: a mean that is a short binary fraction comes out as one.
            let d = depth.max(1) as f64;
            self.sums.finish(|s| s / d, self.pixel_type)
        } else {
            self.sums.finish(|s| s, self.pixel_type)
        }
    }
}

// ----------------------------------------------------------- the passes

/// How many planes are read before they are added in, together, for planes
/// of `plane_bytes` each.
///
/// Adding a plane is a pass over the whole accumulator, which is as wide as
/// a plane: the lane's own samples for Max and Min, an `f32` run or an
/// `f64` total for Sum and Mean of planes read as `f32` or `f64`. Up to
/// [`CACHED_PLANE`] that pass costs little: the accumulator and the one
/// plane being added fit in the processor's last-level cache together and
/// stay there from one plane to the next, so the pass reads nothing from
/// memory but the plane's own samples. Reading a group first only pushes the
/// group's planes out of the cache: eight `f32` planes of 1024 x 1024 take
/// 32 MiB, and Max and Mean took half as long again as one plane at a time;
/// at 1448 x 1448 and 2048 x 1024 a group still made Max and 16-bit Mean
/// 10-25% slower, and float Mean at most a few percent faster. One plane at
/// a time, Max and 16-bit Mean take what the `f32` loop this replaced took,
/// medians from 1.3% faster to 2.3% slower, at every size measured from
/// 512 x 512 to 4096 x 4096 that is not grouped.
///
/// Past it, the accumulator and the plane come from memory on every pass.
/// Adding a group of planes in one pass, a cache-sized block of the
/// accumulator at a time, divides the accumulator's share of that traffic by
/// the group's length. That pays most where the accumulator is widest, the
/// `f64` sums of a float stack: on float planes of 2048 x 2048, against the
/// `f32` loop this replaced, Mean went from 41% slower one plane at a time
/// to 7% slower in groups of four, and Max from level to 9-11% faster. On
/// 16-bit planes read as `f32` it changes little: Mean 4-5% faster, Max
/// level. Max and Min read a 16-bit plane as 16 bits, so its 2048 x 2048
/// planes are 8 MiB and are added one at a time, which measured fastest:
/// 200 of them took 258 ms one at a time and 280-300 ms in groups of two to
/// eight; at 4096 x 2048, 16 MiB a plane, groups of two to eight took
/// 260-270 ms per 100 planes and one at a time 300-330 ms. The group's
/// planes take at most [`GROUP_BYTES`] together, at most
/// eight and never less than one: a plane larger than that is read and added
/// alone, rather than doubling the memory the projection holds.
///
/// The result does not depend on it: every pixel still takes the planes one
/// after another, in order, so the group's length only decides when the work
/// is done, not what it adds up to.
fn group_len(plane_bytes: usize, depth: usize) -> usize {
    /// Past this the accumulator's traffic is already a small part of a pass.
    const MAX_GROUP: usize = 8;
    let plane = plane_bytes.max(1);
    if plane <= CACHED_PLANE {
        return 1;
    }
    (GROUP_BYTES / plane).clamp(1, MAX_GROUP).min(depth.max(1))
}

/// The largest plane that is added one at a time: 8 MiB, 2048 x 1024 `f32`
/// pixels or 2048 x 2048 16-bit ones. An accumulator and one plane of this
/// size take 16 MiB, the last-level cache of the processor this was
/// measured on, an i9-9900: groups of `f32` planes were slower than single
/// planes at this size and faster from 2048 x 1536 up. A processor with a
/// smaller cache would gain from groups a little sooner and one with a
/// larger cache later; see [`group_len`].
const CACHED_PLANE: usize = 8 << 20;

/// What a group's planes may take together; see [`group_len`].
const GROUP_BYTES: usize = 64 << 20;

/// Pixels of the accumulator added to at a time: 32 KiB of `f64`, which stays
/// in the processor's first- or second-level cache while every plane of a
/// group is added to it.
const BLOCK: usize = 4096;

/// Add `planes` into `acc` with `op`, a block of `acc` at a time, each block
/// taking the planes in order.
#[inline(always)]
fn fold<A, S: Copy>(acc: &mut [A], planes: &[Vec<S>], op: impl Fn(&mut A, S)) {
    for (b, block) in acc.chunks_mut(BLOCK).enumerate() {
        let start = b * BLOCK;
        for plane in planes {
            let src = plane.get(start..).unwrap_or_default();
            for (a, &v) in block.iter_mut().zip(src) {
                op(a, v);
            }
        }
    }
}

/// The axes worth offering, in dialog order.
///
/// Never empty: a stack that is a single plane still gets a selector, showing
/// the axis it would have projected, and [`ZProject::run`] refuses it with a
/// reason. An empty dropdown would be a control with nothing in it at all,
/// which reads as broken rather than as inapplicable.
fn axes(info: &ImageInfo) -> Vec<Axis> {
    let found: Vec<Axis> = [Axis::Z, Axis::T]
        .into_iter()
        .filter(|a| a.depth(info) > 1)
        .collect();
    if found.is_empty() {
        vec![Axis::Z]
    } else {
        found
    }
}

/// One projection, as the dialog chose it and clamped to the stack.
struct Projection {
    axis: Axis,
    method: Method,
    /// The planes along `axis` that are flattened, counted from 0, both
    /// ends included.
    first: usize,
    last: usize,
    channels: usize,
    /// 1 for Z; for T, every slice of the stack.
    out_slices: usize,
    /// The timepoint a Z projection flattens.
    t: usize,
}

impl Projection {
    /// Bytes one plane takes as the projection reads it: a sample of the
    /// stack's own type for Max and Min, an `f32` or an `f64` for Sum and
    /// Mean ([`Value`]).
    fn sample_bytes(&self, source: PixelType) -> usize {
        match (self.method, source) {
            (Method::Max | Method::Min, _) => source.bytes(),
            (_, PixelType::U32 | PixelType::I32 | PixelType::F64) => 8,
            _ => 4,
        }
    }

    /// Every output plane, as [`planes`](Self::planes) makes them, gathered
    /// as the method and the stack's type `source` ask: the one match that
    /// picks the kernel, made once per run. `None` when the run was
    /// cancelled.
    fn project(
        &self,
        host: &mut dyn HostContext,
        source: PixelType,
        group: usize,
    ) -> Result<Option<Vec<PlaneData>>, PluginError> {
        let n_px = host.image().plane_len();
        let method = self.method;
        match method {
            Method::Max | Method::Min => match source {
                PixelType::U8 => self.planes(host, group, || Extremes::<U8>::new(method, n_px)),
                PixelType::U16 => self.planes(host, group, || Extremes::<U16>::new(method, n_px)),
                PixelType::I16 => self.planes(host, group, || Extremes::<I16>::new(method, n_px)),
                PixelType::U32 => self.planes(host, group, || Extremes::<U32>::new(method, n_px)),
                PixelType::I32 => self.planes(host, group, || Extremes::<I32>::new(method, n_px)),
                PixelType::F32 => self.planes(host, group, || Extremes::<F32>::new(method, n_px)),
                PixelType::F64 => self.planes(host, group, || Extremes::<F64>::new(method, n_px)),
            },
            Method::Sum | Method::Mean => match source {
                PixelType::U32 | PixelType::I32 | PixelType::F64 => {
                    self.planes(host, group, || Summed::<f64>::new(method, n_px, source))
                }
                _ => self.planes(host, group, || Summed::<f32>::new(method, n_px, source)),
            },
        }
    }

    /// Every output plane, channel fastest and then Z, the order the
    /// contract asks for, each gathered in a [`Gather`] made by `start`,
    /// reading `group` planes at a time (see [`group_len`]). `None` when the
    /// run was cancelled.
    fn planes<G: Gather>(
        &self,
        host: &mut dyn HostContext,
        group: usize,
        start: impl Fn() -> G,
    ) -> Result<Option<Vec<PlaneData>>, PluginError> {
        let depth = self.last - self.first + 1;
        let mut planes = Vec::with_capacity(self.channels * self.out_slices);
        let mut group: Vec<Vec<G::Sample>> = vec![Vec::new(); group.clamp(1, depth)];
        let total = (self.out_slices * self.channels * depth).max(1);
        let mut done = 0usize;

        for z in 0..self.out_slices {
            for c in 0..self.channels {
                let mut acc = start();
                let mut k = self.first;
                while k <= self.last {
                    // The last group is short when the group does not divide
                    // the depth: only its first `n` buffers are this group's.
                    let n = group.len().min(self.last + 1 - k);
                    for (i, buf) in group[..n].iter_mut().enumerate() {
                        if !host.progress(done as f32 / total as f32) {
                            return Ok(None);
                        }
                        let plane = match self.axis {
                            Axis::Z => Plane::new(c, k + i, self.t),
                            Axis::T => Plane::new(c, z, k + i),
                        };
                        G::read(host, plane, buf)?;
                        done += 1;
                    }
                    acc.add(&group[..n]);
                    k += n;
                }
                planes.push(acc.finish(depth));
            }
        }
        Ok(Some(planes))
    }
}

/// Flatten an axis with a per-pixel statistic — ImageJ's Z Project.
#[derive(Default)]
pub struct ZProject;

impl Plugin for ZProject {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("dev.fasttiff.zproject", "Z Project…")
            .menu_path("Stack")
            .version(env!("CARGO_PKG_VERSION"))
            .author("FastTIFF")
            .description("Flatten a stack's Z or T axis to one plane per channel.")
    }

    fn params(&self, host: &dyn HostContext) -> Vec<ParamDecl> {
        let info = host.image();
        let axes = axes(&info);
        // The range has to cover whichever axis is picked, and which one that
        // is cannot be known until the dialog is answered — the declarations
        // are made once, before it opens. So it spans the longest axis on
        // offer, and `run` clamps to the one actually chosen.
        let longest = axes
            .iter()
            .map(|a| a.depth(&info))
            .max()
            .unwrap_or(1)
            .max(1) as i64;
        vec![
            ParamDecl::new(
                "axis",
                "Axis",
                ParamKind::Choice {
                    default: 0,
                    options: axes.iter().map(|a| a.label().to_string()).collect(),
                },
            )
            .help("Which axis to flatten. A stack with only one of them has no choice to make."),
            ParamDecl::new(
                "method",
                "Projection",
                ParamKind::Choice {
                    default: 0,
                    options: Method::ALL.iter().map(|m| m.label().to_string()).collect(),
                },
            ),
            ParamDecl::new(
                "first",
                "First",
                ParamKind::Int {
                    default: 1,
                    min: 1,
                    max: longest,
                },
            )
            .help("Counted along the axis above, from 1."),
            ParamDecl::new(
                "last",
                "Last",
                ParamKind::Int {
                    default: longest,
                    min: 1,
                    max: longest,
                },
            ),
            ParamDecl::new(
                "all_channels",
                "All channels",
                ParamKind::Bool { default: true },
            ),
        ]
    }

    fn run(&mut self, host: &mut dyn HostContext, params: &Params) -> Result<Outcome, PluginError> {
        let info = host.image();
        let offered = axes(&info);
        let axis = offered
            .get(params.choice("axis", 0))
            .copied()
            .unwrap_or(Axis::Z);
        let available = axis.depth(&info);
        if available <= 1 {
            return Err(PluginError::unsupported(format!(
                "this stack is one plane deep along {} — there is nothing to project",
                axis.label()
            )));
        }
        let n_px = info.plane_len();
        let t = host.view().frame_index.min(info.frames.saturating_sub(1));

        // The dialog is 1-based, as ImageJ's is; convert once, here.
        let first = (params.int("first", 1).max(1) as usize) - 1;
        let last = (params.int("last", available as i64).max(1) as usize) - 1;
        let (first, last) = if first <= last {
            (first, last)
        } else {
            (last, first)
        };
        // Clamped to the axis actually chosen, which the declared range could
        // not be: it had to cover the longer of the two.
        let first = first.min(available - 1);
        let last = last.min(available - 1);
        let depth = last - first + 1;

        // Past the end is Sum, as it always was; `clamp_to` keeps it from
        // happening.
        let method = Method::ALL
            .get(params.choice("method", 0))
            .copied()
            .unwrap_or(Method::Sum);
        let channels = if params.bool("all_channels", true) {
            info.channels.max(1)
        } else {
            1
        };

        // Projecting Z flattens the slices of the timepoint on screen: one
        // plane per channel. Projecting T flattens the timepoints *at every
        // slice*, because the view says which timepoint is showing but not
        // which slice — there is no current one to pick, and picking the first
        // would quietly throw the rest of a 4D stack away. A timelapse, which
        // is the ordinary case, has one slice and so gets one plane either way.
        let out_slices = match axis {
            Axis::Z => 1,
            Axis::T => info.slices.max(1),
        };

        let projection = Projection {
            axis,
            method,
            first,
            last,
            channels,
            out_slices,
            t,
        };
        let source = info.pixel_type;
        let plane_bytes = n_px.saturating_mul(projection.sample_bytes(source));
        let Some(planes) = projection.project(host, source, group_len(plane_bytes, depth))? else {
            return Ok(Outcome::Cancelled);
        };

        Ok(Outcome::NewDocument(Box::new(ImageResult {
            width: info.width,
            height: info.height,
            channels,
            slices: out_slices,
            frames: 1,
            pixel_type: method.result_type(source),
            planes,
            channel_colors: Vec::new(),
            metadata: None,
            name: format!(
                "{}-{}{}",
                host.stack_info().stem(),
                axis.tag(),
                method.tag()
            ),
        })))
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
