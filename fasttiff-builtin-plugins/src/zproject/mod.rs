//! Z Project: flatten one of a stack's axes with a per-pixel statistic.

use fasttiff_plugin_api::{
    HostContext, HostContextExt, ImageInfo, ImageResult, Outcome, ParamDecl, ParamKind, Params,
    PixelType, Plane, PlaneData, Plugin, PluginError, PluginInfo,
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
}

/// What one output plane keeps per pixel while the axis is walked.
///
/// Max and Min keep the samples' own `f32`: the extreme of a set is one of its
/// members, so a wider type would hold nothing more. Sum and Mean add, and an
/// `f32` running sum stops being exact once it passes 2^24 — a thousand
/// 16-bit planes of about 40 000 get there after about 410, and from then on
/// every odd sample is rounded — so they add in `f64` ([`Sums`]). The result
/// is still `f32`: rounding the sum once, at the end, is what the result type
/// costs; rounding it at every plane was drift.
enum Running {
    Max(Vec<f32>),
    Min(Vec<f32>),
    Sum(Sums),
    Mean(Sums),
}

/// Per-pixel sums in `f64`, gathered through `f32` while that is exact.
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
/// that do not drift.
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
    fn add(&mut self, planes: &[Vec<f32>]) {
        if self.run_len == 1 {
            fold(&mut self.total, planes, |s, v| *s += f64::from(v));
            return;
        }
        let mut rest = planes;
        while !rest.is_empty() {
            let (now, later) = rest.split_at(rest.len().min(self.run_len - self.in_run));
            fold(&mut self.run, now, |s, v| *s += v);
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

    /// Every pixel's sum, through `out`. With runs, the output takes the
    /// run's buffer, and the run still open is added in on the way.
    fn finish(self, out: impl Fn(f64) -> f32) -> Vec<f32> {
        if self.run_len == 1 {
            return self.total.iter().map(|&s| out(s)).collect();
        }
        let mut run = self.run;
        if self.total.is_empty() {
            run.iter_mut().for_each(|r| *r = out(f64::from(*r)));
        } else {
            for (r, &s) in run.iter_mut().zip(&self.total) {
                *r = out(s + f64::from(*r));
            }
        }
        run
    }
}

/// How many planes are read before they are added in, together.
///
/// Adding a plane is a pass over the whole accumulator. Up to
/// [`CACHED_PLANE`] that pass costs little: an `f32` accumulator and the one
/// plane being added fit in the processor's last-level cache together and
/// stay there from one plane to the next, so the pass reads nothing from
/// memory but the plane's own samples. Reading a group first only pushes the
/// group's planes out of the cache: eight planes of 1024 x 1024 take 32 MiB,
/// and Max and Mean took half as long again as one plane at a time; at
/// 1448 x 1448 and 2048 x 1024 a group still made Max and 16-bit Mean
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
/// 16-bit planes it changes little: Mean 4-5% faster, Max level. The group's
/// planes take at most [`GROUP_BYTES`] together, at most eight and never
/// less than one: a plane larger than that is read and added alone, as it
/// was before, rather than doubling the memory the projection holds.
///
/// The result does not depend on it: every pixel still takes the planes one
/// after another, in order, so the group's length only decides when the work
/// is done, not what it adds up to.
fn group_len(n_px: usize, depth: usize) -> usize {
    /// Past this the accumulator's traffic is already a small part of a pass.
    const MAX_GROUP: usize = 8;
    let plane = n_px.max(1).saturating_mul(std::mem::size_of::<f32>());
    if plane <= CACHED_PLANE {
        return 1;
    }
    (GROUP_BYTES / plane).clamp(1, MAX_GROUP).min(depth.max(1))
}

/// The largest `f32` plane that is added one at a time: 8 MiB, 2048 x 1024
/// pixels. An `f32` accumulator and one plane of this size take 16 MiB, the
/// last-level cache of the processor this was measured on, an i9-9900:
/// groups were slower than single planes at this size and faster from
/// 2048 x 1536 up. A processor with a smaller cache would gain from groups a
/// little sooner and one with a larger cache later; see [`group_len`].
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
fn fold<A>(acc: &mut [A], planes: &[Vec<f32>], op: impl Fn(&mut A, f32)) {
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

impl Running {
    fn new(method: Method, n_px: usize, pixel_type: PixelType) -> Self {
        match method {
            Method::Max => Running::Max(vec![f32::NEG_INFINITY; n_px]),
            Method::Min => Running::Min(vec![f32::INFINITY; n_px]),
            Method::Sum => Running::Sum(Sums::new(n_px, pixel_type)),
            Method::Mean => Running::Mean(Sums::new(n_px, pixel_type)),
        }
    }

    /// Add a group of planes, in order. The method is matched here, once per
    /// group, so each arm is a loop of its own with nothing to decide per
    /// sample.
    fn add(&mut self, planes: &[Vec<f32>]) {
        match self {
            Running::Max(acc) => fold(acc, planes, |a, v| *a = a.max(v)),
            Running::Min(acc) => fold(acc, planes, |a, v| *a = a.min(v)),
            Running::Sum(sums) | Running::Mean(sums) => sums.add(planes),
        }
    }

    /// The output plane, after `depth` planes were added.
    fn finish(self, depth: usize) -> Vec<f32> {
        match self {
            Running::Max(acc) | Running::Min(acc) => acc,
            Running::Sum(sums) => sums.finish(|s| s as f32),
            // Divided rather than multiplied by a reciprocal, which is not
            // exact: a mean that is a short binary fraction comes out as one.
            Running::Mean(sums) => {
                let d = depth.max(1) as f64;
                sums.finish(|s| (s / d) as f32)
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
    /// Every output plane, channel fastest and then Z, the order the
    /// contract asks for, reading `group` planes at a time (see
    /// [`group_len`]). `None` when the run was cancelled.
    fn planes(
        &self,
        host: &mut dyn HostContext,
        group: usize,
    ) -> Result<Option<Vec<PlaneData>>, PluginError> {
        let info = host.image();
        let n_px = info.plane_len();
        let depth = self.last - self.first + 1;
        let mut planes = Vec::with_capacity(self.channels * self.out_slices);
        let mut group: Vec<Vec<f32>> = vec![Vec::new(); group.clamp(1, depth)];
        let total = (self.out_slices * self.channels * depth).max(1);
        let mut done = 0usize;

        for z in 0..self.out_slices {
            for c in 0..self.channels {
                let mut acc = Running::new(self.method, n_px, info.pixel_type);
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
                        host.read_plane_f32(plane, buf)?;
                        done += 1;
                    }
                    acc.add(&group[..n]);
                    k += n;
                }
                planes.push(PlaneData::F32(acc.finish(depth)));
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
        let Some(planes) = projection.planes(host, group_len(n_px, depth))? else {
            return Ok(Outcome::Cancelled);
        };

        Ok(Outcome::NewDocument(Box::new(ImageResult {
            width: info.width,
            height: info.height,
            channels,
            slices: out_slices,
            frames: 1,
            pixel_type: PixelType::F32,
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
