//! Statistics of the samples inside a region: the numbers ImageJ's *Measure*
//! reports, computed once, here, for every plugin and the host alike.
//!
//! It is in the contract for the reason the geometry is: a plot of a region's
//! mean, a table of measurements and the host's own readout must not each sum
//! the pixels their own way and disagree in the fourth digit. [`RegionStats`]
//! is the one accumulator, fed the samples a [`RowSpans`] covers in the
//! stack's own type, and [`RegionStats::summary`] turns what it gathered into
//! calibrated values under ImageJ's definitions and names.
//!
//! # Exact where the type allows it
//!
//! Samples are summed in the type they come in, not through `f32`. Integer
//! samples are summed exactly, in 128-bit integers, for a region of any size,
//! and the mean is that sum rounded to `f64` once and divided once — so a
//! region of 32-bit samples near 2^31 has the mean right to the last bit,
//! where through `f32` each sample would already be up to 128 off before it
//! was added. For 8- to 32-bit samples the sum of squares is exact too, and so
//! is the numerator of the variance, `n * sum(x^2) - sum(x)^2`, which in
//! floating point would cancel to noise for samples that large and close
//! together. 64-bit integers have exact sums, and so exact means, but their
//! squares, up to 2^128 each, are summed in `f64`: the spread of 64-bit
//! samples far larger than their differences cancels as a float's does (a
//! thousand samples alternating 2^62 and 2^62 + 1 have a standard deviation
//! of 0 here). Floats are added one by one in `f64`. The order is fixed — runs
//! in row-major order, each from left to right — so a result does not depend
//! on how many threads produced the samples or in what order they arrived.
//!
//! # What is left out
//!
//! A float sample that is not a finite number — a NaN marking no data, or an
//! infinity — is not measured: it counts toward no statistic, not the area and
//! not the centroid either, which is what ImageJ does with one.

use crate::meta::StackInfo;
use crate::spans::RowSpans;
use crate::table::{Column, ColumnData, Table};

mod sealed {
    /// What one run of samples added up to, before it is folded into the
    /// totals.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Moments<T> {
        /// Samples measured.
        pub n: u64,
        /// The sum and the sum of squares where they are kept exactly, in
        /// integers: the sums of integer samples, and the squares of those up
        /// to 32 bits.
        pub int_sum: i128,
        pub int_sum_sq: i128,
        /// The rest, in `f64`: float samples' sums, and 64-bit integers'
        /// squares.
        pub sum: f64,
        pub sum_sq: f64,
        pub min: Option<T>,
        pub max: Option<T>,
    }

    impl<T> Default for Moments<T> {
        fn default() -> Self {
            Moments {
                n: 0,
                int_sum: 0,
                int_sum_sq: 0,
                sum: 0.0,
                sum_sq: 0.0,
                min: None,
                max: None,
            }
        }
    }

    pub trait Sealed: Copy + PartialOrd {
        /// Whether `int_sum_sq` holds every square, exactly.
        const EXACT_SQUARES: bool;

        /// Folds the run `span`, whose first sample is in column `x0`, into
        /// `m`. Returns how many samples it left out and the sum of their
        /// columns, which the centroid must not count.
        fn add_span(span: &[Self], x0: u32, m: &mut Moments<Self>) -> (u64, u128);
    }
}

use sealed::Moments;

/// A sample type [`RegionStats`] measures: every unsigned and signed integer
/// from 8 to 64 bits, `f32` and `f64`.
///
/// Sealed — the list is the set of sample types a stack can have, and the
/// accumulation for each is chosen to be exact where that type allows.
pub trait Sample:
    sealed::Sealed + Copy + PartialOrd + core::fmt::Debug + Send + Sync + 'static
{
    /// The value as an `f64`: exact for every type of 32 bits or fewer, and
    /// rounded for 64-bit integers past 2^53.
    fn to_f64(self) -> f64;
}

/// Samples in a run summed in `i64` before they reach the 128-bit totals: few
/// enough that no partial sum of 32-bit samples, or of the squares of 16-bit
/// ones, can overflow, whatever the samples.
const RUN: usize = 1 << 24;

fn fold_min_max<T: Copy + PartialOrd>(m: &mut Moments<T>, lo: T, hi: T) {
    if m.min.is_none_or(|v| lo < v) {
        m.min = Some(lo);
    }
    if m.max.is_none_or(|v| hi > v) {
        m.max = Some(hi);
    }
}

/// Integers whose squares fit an `i64` run sum.
macro_rules! narrow_ints {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {
            const EXACT_SQUARES: bool = true;

            fn add_span(span: &[Self], _x0: u32, m: &mut Moments<Self>) -> (u64, u128) {
                for run in span.chunks(RUN) {
                    let (mut s, mut s2) = (0i64, 0i64);
                    let (mut lo, mut hi) = (run[0], run[0]);
                    for &v in run {
                        let w = v as i64;
                        s += w;
                        s2 += w * w;
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    m.n += run.len() as u64;
                    m.int_sum += s as i128;
                    m.int_sum_sq += s2 as i128;
                    fold_min_max(m, lo, hi);
                }
                (0, 0)
            }
        }
        impl Sample for $t {
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    )*};
}
narrow_ints!(u8, i8, u16, i16);

/// 32-bit integers: an exact `i64` sum, and squares summed in `i128`.
macro_rules! wide_ints {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {
            const EXACT_SQUARES: bool = true;

            fn add_span(span: &[Self], _x0: u32, m: &mut Moments<Self>) -> (u64, u128) {
                for run in span.chunks(RUN) {
                    let (mut s, mut s2) = (0i64, 0i128);
                    let (mut lo, mut hi) = (run[0], run[0]);
                    for &v in run {
                        let w = v as i64;
                        s += w;
                        s2 += w as i128 * w as i128;
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    m.n += run.len() as u64;
                    m.int_sum += s as i128;
                    m.int_sum_sq += s2;
                    fold_min_max(m, lo, hi);
                }
                (0, 0)
            }
        }
        impl Sample for $t {
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    )*};
}
wide_ints!(u32, i32);

/// 64-bit integers: an exact `i128` sum; squares, which pass 2^127 with two
/// samples, in `f64`.
macro_rules! long_ints {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {
            const EXACT_SQUARES: bool = false;

            fn add_span(span: &[Self], _x0: u32, m: &mut Moments<Self>) -> (u64, u128) {
                for run in span.chunks(RUN) {
                    let mut s = 0i128;
                    let mut s2 = 0f64;
                    let (mut lo, mut hi) = (run[0], run[0]);
                    for &v in run {
                        s += v as i128;
                        let w = v as f64;
                        s2 += w * w;
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    m.n += run.len() as u64;
                    m.int_sum += s;
                    m.sum_sq += s2;
                    fold_min_max(m, lo, hi);
                }
                (0, 0)
            }
        }
        impl Sample for $t {
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    )*};
}
long_ints!(u64, i64);

/// Floats: one at a time in `f64`, leaving out what is not a finite number.
macro_rules! floats {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {
            const EXACT_SQUARES: bool = false;

            fn add_span(span: &[Self], x0: u32, m: &mut Moments<Self>) -> (u64, u128) {
                let (mut n, mut sum, mut sum_sq) = (0u64, m.sum, m.sum_sq);
                let (mut lo, mut hi) = (<$t>::INFINITY, <$t>::NEG_INFINITY);
                let (mut skipped, mut skipped_x) = (0u64, 0u128);
                for (i, &v) in span.iter().enumerate() {
                    if v.is_finite() {
                        let w = v as f64;
                        sum += w;
                        sum_sq += w * w;
                        n += 1;
                        if v < lo {
                            lo = v;
                        }
                        if v > hi {
                            hi = v;
                        }
                    } else {
                        skipped += 1;
                        skipped_x += x0 as u128 + i as u128;
                    }
                }
                m.sum = sum;
                m.sum_sq = sum_sq;
                if n > 0 {
                    m.n += n;
                    fold_min_max(m, lo, hi);
                }
                (skipped, skipped_x)
            }
        }
        impl Sample for $t {
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    )*};
}
floats!(f32, f64);

/// How raw samples and pixels become physical values: the stack's linear value
/// calibration and its pixel size.
#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    /// A raw sample `r` means `offset + scale * r`.
    pub offset: f64,
    pub scale: f64,
    /// The size of a pixel, across and down, in [`unit`](Self::unit)s.
    pub pixel_width: f64,
    pub pixel_height: f64,
    /// What the pixel size is in, e.g. `"micron"`; empty for pixels.
    pub unit: String,
}

impl Default for Calibration {
    /// Raw values and pixels.
    fn default() -> Self {
        Calibration {
            offset: 0.0,
            scale: 1.0,
            pixel_width: 1.0,
            pixel_height: 1.0,
            unit: String::new(),
        }
    }
}

impl Calibration {
    /// The calibration a stack's file states.
    ///
    /// A pixel size the file states along one axis only is taken for both, as
    /// ImageJ takes it; one that is not a positive finite number is not a size.
    /// A value calibration with a zero or non-finite term is ignored, since it
    /// could not have come from a real instrument.
    pub fn of(info: &StackInfo) -> Calibration {
        let size = |v: Option<f64>| v.filter(|v| v.is_finite() && *v > 0.0);
        let (sx, sy) = (size(info.spacing.x), size(info.spacing.y));
        let (pw, ph) = (sx.or(sy), sy.or(sx));
        let (offset, scale) = info
            .calibration
            .filter(|(c0, c1)| c0.is_finite() && c1.is_finite() && *c1 != 0.0)
            .unwrap_or((0.0, 1.0));
        Calibration {
            offset,
            scale,
            pixel_width: pw.unwrap_or(1.0),
            pixel_height: ph.unwrap_or(1.0),
            unit: if pw.is_some() {
                info.unit.clone().unwrap_or_default()
            } else {
                String::new()
            },
        }
    }

    /// What raw sample `raw` means.
    pub fn value(&self, raw: f64) -> f64 {
        self.offset + self.scale * raw
    }
}

/// The statistics of the samples in a region, gathered run by run.
///
/// Feed it with [`add_plane`](Self::add_plane) (a whole plane),
/// [`add_box`](Self::add_box) (a box around the region, as a region read
/// delivers it) or [`add_span`](Self::add_span) (one run at a time), then ask
/// for the [`summary`](Self::summary). One per region and plane: it holds no
/// buffer, so making a fresh one per plane allocates nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegionStats<T: Sample> {
    m: Moments<T>,
    sum_x: u128,
    sum_y: u128,
}

impl<T: Sample> Default for RegionStats<T> {
    fn default() -> Self {
        RegionStats {
            m: Moments::default(),
            sum_x: 0,
            sum_y: 0,
        }
    }
}

impl<T: Sample> RegionStats<T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds one run: `samples[i]` is pixel `(x0 + i, y)`.
    pub fn add_span(&mut self, samples: &[T], x0: u32, y: u32) {
        if samples.is_empty() {
            return;
        }
        let (skipped, skipped_x) = T::add_span(samples, x0, &mut self.m);
        let len = samples.len() as u128;
        // x0 + (x0 + 1) + ... + (x0 + len - 1), of which one of the two
        // factors is even.
        let columns = (2 * x0 as u128 + len - 1) * len / 2;
        self.sum_x += columns - skipped_x;
        self.sum_y += y as u128 * (len - skipped as u128);
    }

    /// Adds the pixels `spans` covers, from a whole plane: row-major,
    /// `spans.width()` samples a row and `spans.height()` rows.
    ///
    /// # Panics
    ///
    /// If `plane` is not that long.
    pub fn add_plane(&mut self, plane: &[T], spans: &RowSpans) {
        let width = spans.width() as usize;
        assert_eq!(
            plane.len(),
            width * spans.height() as usize,
            "a plane for these spans is {}x{} samples",
            spans.width(),
            spans.height()
        );
        for s in spans.spans() {
            let at = s.y as usize * width + s.x0 as usize;
            self.add_span(&plane[at..at + s.len() as usize], s.x0, s.y);
        }
    }

    /// Adds the pixels `spans` covers, from the samples of a box of the image
    /// alone, row-major: what a region read of that box returns.
    ///
    /// The box is `(x, y, width, height)`, its top-left pixel and its extent
    /// in the image the spans were laid on, and may be any box holding every
    /// span: the spans' own tight [`bounds`](RowSpans::bounds), which is the
    /// least to read, or a region's [`Bounds::clip`](crate::Bounds::clip)ped
    /// box, which for a polyline or a thin ellipse is larger.
    ///
    /// # Panics
    ///
    /// If `samples` is not the box's width times its height long, or a span
    /// is outside the box.
    pub fn add_box(
        &mut self,
        samples: &[T],
        (bx, by, bw, bh): (u32, u32, u32, u32),
        spans: &RowSpans,
    ) {
        assert_eq!(
            samples.len(),
            bw as usize * bh as usize,
            "a {bw}x{bh} box is {} samples",
            bw as usize * bh as usize
        );
        if let Some((sx, sy, sw, sh)) = spans.bounds() {
            let inside = sx >= bx
                && sy >= by
                && sx as u64 + sw as u64 <= bx as u64 + bw as u64
                && sy as u64 + sh as u64 <= by as u64 + bh as u64;
            assert!(
                inside,
                "the spans reach {sw}x{sh} pixels from ({sx}, {sy}), outside the \
                 {bw}x{bh} box at ({bx}, {by})"
            );
        }
        for s in spans.spans() {
            let at = (s.y - by) as usize * bw as usize + (s.x0 - bx) as usize;
            self.add_span(&samples[at..at + s.len() as usize], s.x0, s.y);
        }
    }

    /// Adds what `other` gathered to this.
    ///
    /// Integer sums are exact either way; a float sum is then a sum of two
    /// sums, which can differ in its last bits from adding the samples one by
    /// one. Merge parts in a fixed order and the result is the same however
    /// the parts were scheduled.
    pub fn merge(&mut self, other: &RegionStats<T>) {
        self.m.n += other.m.n;
        self.m.int_sum += other.m.int_sum;
        self.m.int_sum_sq += other.m.int_sum_sq;
        self.m.sum += other.m.sum;
        self.m.sum_sq += other.m.sum_sq;
        if let (Some(lo), Some(hi)) = (other.m.min, other.m.max) {
            fold_min_max(&mut self.m, lo, hi);
        }
        self.sum_x += other.sum_x;
        self.sum_y += other.sum_y;
    }

    /// Samples measured.
    pub fn count(&self) -> u64 {
        self.m.n
    }

    /// The sum of the raw samples: ImageJ's *RawIntDen*. For integer samples
    /// the exact sum, rounded once.
    pub fn raw_sum(&self) -> f64 {
        // One of the two is zero for every sample type.
        self.m.int_sum as f64 + self.m.sum
    }

    /// The mean raw sample; NaN when nothing was measured.
    pub fn raw_mean(&self) -> f64 {
        if self.m.n == 0 {
            f64::NAN
        } else {
            self.raw_sum() / self.m.n as f64
        }
    }

    /// `n * sum(x^2) - sum(x)^2`, which is `n * (n - 1)` times the variance:
    /// in integers when the sums are exact and it fits — for any region of
    /// samples up to 16 bits, and any of up to about 3 billion samples of 32 —
    /// and in `f64` otherwise.
    fn spread_numerator(&self) -> f64 {
        let m = &self.m;
        if T::EXACT_SQUARES {
            let exact = (m.n as i128)
                .checked_mul(m.int_sum_sq)
                .zip(m.int_sum.checked_mul(m.int_sum))
                .and_then(|(a, b)| a.checked_sub(b));
            if let Some(v) = exact {
                return v as f64;
            }
        }
        let (nf, sum) = (m.n as f64, self.raw_sum());
        nf * (m.int_sum_sq as f64 + m.sum_sq) - sum * sum
    }

    /// The smallest sample measured, in the samples' own type.
    pub fn min(&self) -> Option<T> {
        self.m.min
    }

    /// The largest sample measured, in the samples' own type.
    pub fn max(&self) -> Option<T> {
        self.m.max
    }

    /// The measurements, calibrated by `cal`, under ImageJ's definitions.
    ///
    /// With nothing measured the area and *RawIntDen* are 0 and every other
    /// value is NaN: a region of no samples has no mean.
    pub fn summary(&self, cal: &Calibration) -> Summary {
        let n = self.m.n;
        let (Some(lo), Some(hi)) = (self.m.min, self.m.max) else {
            return Summary {
                count: 0,
                area: 0.0,
                mean: f64::NAN,
                std_dev: f64::NAN,
                min: f64::NAN,
                max: f64::NAN,
                x: f64::NAN,
                y: f64::NAN,
                int_den: f64::NAN,
                raw_int_den: 0.0,
            };
        };
        let nf = n as f64;
        let sum = self.raw_sum();
        // ImageJ's `ImageStatistics.calculateStdDev`, n - 1 in the
        // denominator.
        let spread = self.spread_numerator() / nf;
        let sd = if spread > 0.0 {
            (spread / (nf - 1.0)).sqrt()
        } else {
            0.0
        };
        let (a, b) = (cal.value(lo.to_f64()), cal.value(hi.to_f64()));
        let area = nf * cal.pixel_width * cal.pixel_height;
        let mean = cal.value(sum / nf);
        Summary {
            count: n,
            area,
            mean,
            std_dev: sd * cal.scale.abs(),
            min: a.min(b),
            max: a.max(b),
            x: (self.sum_x as f64 / nf + 0.5) * cal.pixel_width,
            y: (self.sum_y as f64 / nf + 0.5) * cal.pixel_height,
            int_den: area * mean,
            raw_int_den: sum,
        }
    }
}

/// One of the measurements, named by its heading in ImageJ's Results table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Measurement {
    /// Pixels measured, times the area of one.
    Area,
    /// The mean calibrated value.
    Mean,
    /// The sample standard deviation of the calibrated values (n - 1).
    StdDev,
    Min,
    Max,
    /// The centroid: the mean of the measured pixels' centres, in the pixel
    /// size's unit.
    X,
    Y,
    /// Integrated density: `Area * Mean`.
    IntDen,
    /// The sum of the raw samples, before any value calibration.
    ///
    /// ImageJ's for an uncalibrated image, and for an 8-bit one with a value
    /// calibration. For a 16-bit image with one, ImageJ 1.54p reports the sum
    /// of the calibrated values under this heading instead; this is the raw
    /// sum on every image, which is what the name says.
    RawIntDen,
}

impl Measurement {
    /// What a measurement table holds unless asked for less: ImageJ's
    /// *Area*, *Mean value*, *Standard deviation*, *Min & max*, *Centroid*
    /// and *Integrated density*, in the order its Results table puts them.
    pub const DEFAULT: [Measurement; 9] = [
        Measurement::Area,
        Measurement::Mean,
        Measurement::StdDev,
        Measurement::Min,
        Measurement::Max,
        Measurement::X,
        Measurement::Y,
        Measurement::IntDen,
        Measurement::RawIntDen,
    ];

    /// ImageJ's column heading, so a table read beside one of ImageJ's lines
    /// up column for column.
    pub fn heading(self) -> &'static str {
        match self {
            Measurement::Area => "Area",
            Measurement::Mean => "Mean",
            Measurement::StdDev => "StdDev",
            Measurement::Min => "Min",
            Measurement::Max => "Max",
            Measurement::X => "X",
            Measurement::Y => "Y",
            Measurement::IntDen => "IntDen",
            Measurement::RawIntDen => "RawIntDen",
        }
    }

    /// The unit this measurement is in under `cal`; empty where it is a raw
    /// or calibrated sample value, or a count of pixels.
    pub fn unit(self, cal: &Calibration) -> String {
        match self {
            _ if cal.unit.is_empty() => String::new(),
            Measurement::Area => format!("{}^2", cal.unit),
            Measurement::X | Measurement::Y => cal.unit.clone(),
            _ => String::new(),
        }
    }
}

/// What [`RegionStats::summary`] works out: every [`Measurement`], calibrated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    /// Samples measured.
    pub count: u64,
    pub area: f64,
    pub mean: f64,
    pub std_dev: f64,
    pub min: f64,
    pub max: f64,
    pub x: f64,
    pub y: f64,
    pub int_den: f64,
    pub raw_int_den: f64,
}

impl Summary {
    pub fn get(&self, m: Measurement) -> f64 {
        match m {
            Measurement::Area => self.area,
            Measurement::Mean => self.mean,
            Measurement::StdDev => self.std_dev,
            Measurement::Min => self.min,
            Measurement::Max => self.max,
            Measurement::X => self.x,
            Measurement::Y => self.y,
            Measurement::IntDen => self.int_den,
            Measurement::RawIntDen => self.raw_int_den,
        }
    }
}

impl Table {
    /// A table of `rows`, one column per measurement in `set` under its ImageJ
    /// heading, with the units `cal` gives them.
    pub fn of_measurements(
        title: impl Into<String>,
        set: &[Measurement],
        cal: &Calibration,
        rows: &[Summary],
    ) -> Table {
        Table {
            title: title.into(),
            columns: set
                .iter()
                .map(|&m| Column {
                    name: m.heading().to_string(),
                    unit: m.unit(cal),
                    data: ColumnData::F64(rows.iter().map(|r| r.get(m)).collect()),
                })
                .collect(),
        }
    }
}

#[cfg(test)]
#[path = "measure_tests.rs"]
mod tests;
