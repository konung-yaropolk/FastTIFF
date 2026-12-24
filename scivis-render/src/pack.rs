//! A volume laid out the way the GPU will hold it, built on the CPU.
//!
//! Everything a 3D upload needs that costs time in proportion to the volume
//! is done here, by whoever builds the volume (a background thread, in the
//! FastTIFF viewer), so the upload itself is a plain copy:
//!
//! * **Channels packed into shared textures.** Up to four channels share one
//!   RGBA texture (a fifth and sixth go in a second), so one texture read
//!   returns every channel at a point instead of one read per channel. Texels
//!   are stored in the backend's [`TexelFormat`], already converted.
//! * **A mip chain**, each level half the last per axis. A level holds the
//!   **maximum** of the texels it covers, not their mean: the levels are read by
//!   the maximum-intensity projection when a voxel is smaller than a pixel, and
//!   averaging would dim exactly the thin bright structures (a dendrite, a
//!   bead) a MIP is for.
//! * **Per-block maxima** ([`BrickMaxima`]): the largest value of each channel
//!   in each `BRICK`-voxel cube, from which the renderer works out which parts
//!   of the volume can contribute nothing under the current contrast window
//!   ([`occupancy`]) and lets rays jump over them.
//!
//! Values are in **texture units** throughout: normalized `0..=1` for integer
//! sources (`raw/255`, `raw/65535`), the raw value for float sources, which is
//! what the shaders' per-channel window is expressed in.
//!
//! Every loop over a volume's texels is compiled once per format, through the
//! format's [`Texel`] type, a row at a time, rather than matching on the
//! format at each component; half floats are converted a row at a time by
//! the CPU's own conversion instructions where it has them. A builder that
//! writes level 0 a slice at a time can fold the brick maxima as it goes
//! ([`BrickMaxima::fold_row`], [`PackedVolume::finish_with`]) and save a
//! pass over the whole volume. One with no thread to spare, which must not
//! hold its caller for as long as a level takes, builds the mip chain a slab
//! of slices at a time instead ([`PackedVolume::mip_step`]), to the same
//! bytes.

use crate::{VolumeKind, VolumeRender, MAX_CHANNELS};

/// Side of the cubes [`BrickMaxima`] summarises, in level-0 voxels.
pub const BRICK: u32 = 16;

/// Mip levels a volume gets at most, level 0 included. Three halvings is as
/// far as a level can be read while the renderer's one-brick margin still
/// covers what its sample spans (see [`occupancy`]).
pub const MAX_LEVELS: u32 = 4;

/// Channels one packed texture holds.
const PER_TEXTURE: usize = 4;

// Both backends bind two packed textures (`vol_a`, `vol_b` in their volume
// shaders), so that is as many channels as a volume can have.
const _: () = assert!(
    MAX_CHANNELS <= 2 * PER_TEXTURE,
    "MAX_CHANNELS is more than the volume's two packed textures hold"
);

/// How one stored component is encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexelFormat {
    /// `round(v * 255)` in a byte.
    Unorm8,
    /// `round(v * 65535)` in a native-endian `u16`.
    Unorm16,
    /// An IEEE half float, native-endian.
    Float16,
    /// An `f32`, native-endian.
    Float32,
}

impl TexelFormat {
    /// Bytes one component takes.
    pub fn bytes(self) -> usize {
        match self {
            TexelFormat::Unorm8 => 1,
            TexelFormat::Unorm16 | TexelFormat::Float16 => 2,
            TexelFormat::Float32 => 4,
        }
    }

    /// Whether this format stores values normalized to `0..=1`, which is only
    /// right for integer sources.
    pub fn is_unorm(self) -> bool {
        matches!(self, TexelFormat::Unorm8 | TexelFormat::Unorm16)
    }

    /// Store `v` (texture units) into `dst`, which is [`bytes`](Self::bytes)
    /// long. One value; a loop over many wants [`encode_row`](Self::encode_row)
    /// or the format's [`Texel`] type.
    #[inline]
    pub fn encode(self, v: f32, dst: &mut [u8]) {
        with_texel!(self, T => T::encode(v, dst))
    }

    /// The lowest finite value this format stores, in texture units: what a
    /// mip texel holds where everything below it is NaN or minus infinity.
    /// Finite, so filtering never multiplies it into a NaN, and below any
    /// window, so it shows as nothing — as the NaN it stands for does.
    pub fn lowest(self) -> f32 {
        with_texel!(self, T => T::LOWEST)
    }

    /// Read back what [`encode`](Self::encode) stored.
    #[inline]
    pub fn decode(self, src: &[u8]) -> f32 {
        with_texel!(self, T => T::decode(src))
    }

    /// [`Texel::encode_row`] for this format, one `match` a row: `values`
    /// into component `k` of the `texel`-byte texels of `row`.
    #[inline]
    pub fn encode_row(self, values: &[f32], row: &mut [u8], texel: usize, k: usize) {
        with_texel!(self, T => T::encode_row(values, row, texel, k))
    }

    /// [`Texel::decode_row`] for this format, one `match` a row: component
    /// `k` of the `texel`-byte texels of `row` into `out`.
    #[inline]
    pub fn decode_row(self, row: &[u8], texel: usize, k: usize, out: &mut [f32]) {
        with_texel!(self, T => T::decode_row(row, texel, k, out))
    }

    /// [`Texel::encode_row_read_back`] for this format, one `match` a row:
    /// [`encode_row`](Self::encode_row), leaving in `values` what each now
    /// reads back as.
    #[inline]
    pub fn encode_row_read_back(self, values: &mut [f32], row: &mut [u8], texel: usize, k: usize) {
        with_texel!(self, T => T::encode_row_read_back(values, row, texel, k))
    }
}

/// `$body` with `$T` the [`Texel`] type of the [`TexelFormat`] `$format`:
/// one `match`, and `$body` compiled once per format, its encoding inlined.
macro_rules! with_texel {
    ($format:expr, $T:ident => $body:expr) => {
        match $format {
            TexelFormat::Unorm8 => {
                type $T = Unorm8;
                $body
            }
            TexelFormat::Unorm16 => {
                type $T = Unorm16;
                $body
            }
            TexelFormat::Float16 => {
                type $T = Float16;
                $body
            }
            TexelFormat::Float32 => {
                type $T = Float32;
                $body
            }
        }
    };
}
use with_texel;

mod sealed {
    pub trait Sealed {}
}

/// A [`TexelFormat`] as a type, so that a loop over a volume's components is
/// compiled once per format, with the format's encoding inlined into it,
/// rather than matching on the format at every component.
///
/// Sealed: the formats are the ones both backends upload, and
/// [`TexelFormat`] names them all.
pub trait Texel: sealed::Sealed {
    /// The format this type is.
    const FORMAT: TexelFormat;
    /// Bytes one component takes: [`TexelFormat::bytes`].
    const BYTES: usize;
    /// [`TexelFormat::lowest`].
    const LOWEST: f32;

    /// Store `v` (texture units) into `dst`, which is at least
    /// [`BYTES`](Self::BYTES) long.
    fn encode(v: f32, dst: &mut [u8]);

    /// Read back what [`encode`](Self::encode) stored.
    fn decode(src: &[u8]) -> f32;

    /// Store `values` into component `k` of the texels of `row`, `texel`
    /// bytes each: value `i` at `row[i * texel + k * BYTES..]`, as many as
    /// `row` has texels. Exactly what [`encode`](Self::encode) stores for
    /// each; the other components are left as they are.
    #[inline]
    fn encode_row(values: &[f32], row: &mut [u8], texel: usize, k: usize) {
        each_component_mut(row, (texel, k, Self::BYTES), values.iter(), |d, &v| {
            Self::encode(v, d)
        });
    }

    /// Read component `k` of the texels of `row`, `texel` bytes each, into
    /// `out`, as many as both have. Exactly what [`decode`](Self::decode)
    /// reads.
    #[inline]
    fn decode_row(row: &[u8], texel: usize, k: usize, out: &mut [f32]) {
        each_component(row, (texel, k, Self::BYTES), out.iter_mut(), |s, o| {
            *o = Self::decode(s)
        });
    }

    /// [`encode_row`](Self::encode_row), leaving in `values` what each value
    /// now reads back as — what [`decode_row`](Self::decode_row) would read
    /// from `row` — without reading `row` again: the values the GPU will
    /// hold, for whoever needs them as they are stored (the brick maxima).
    #[inline]
    fn encode_row_read_back(values: &mut [f32], row: &mut [u8], texel: usize, k: usize) {
        each_component_mut(row, (texel, k, Self::BYTES), values.iter_mut(), |d, v| {
            Self::encode(*v, d);
            *v = Self::decode(d);
        });
    }
}

/// `f` on the `bytes` bytes of component `k` of each `texel`-byte texel of
/// `row`, with the matching item of `items`, as many as both have.
///
/// For the one, two and four components a [`VolumeLayout`] gives a texture,
/// the loop is compiled for its stride as a constant (`bytes` is one, too,
/// wherever this is inlined into a [`Texel`]'s), which leaves the compiler
/// free to vectorize what `f` does rather than work out where each
/// component is. Any other `texel`, a multiple of `bytes` or not, takes the
/// loop that works the stride out.
#[inline(always)]
fn each_component_mut<I: Iterator>(
    row: &mut [u8],
    (texel, k, bytes): (usize, usize, usize),
    items: I,
    mut f: impl FnMut(&mut [u8], I::Item),
) {
    #[inline(always)]
    fn run<const C: usize, I: Iterator>(
        row: &mut [u8],
        (k, bytes): (usize, usize),
        items: I,
        f: &mut impl FnMut(&mut [u8], I::Item),
    ) {
        for (t, item) in row.chunks_exact_mut(C * bytes).zip(items) {
            f(&mut t[k * bytes..(k + 1) * bytes], item);
        }
    }
    match texel {
        t if t == bytes => run::<1, I>(row, (k, bytes), items, &mut f),
        t if t == 2 * bytes => run::<2, I>(row, (k, bytes), items, &mut f),
        t if t == 4 * bytes => run::<4, I>(row, (k, bytes), items, &mut f),
        _ => {
            for (t, item) in row.chunks_exact_mut(texel).zip(items) {
                f(&mut t[k * bytes..(k + 1) * bytes], item);
            }
        }
    }
}

/// [`each_component_mut`], reading.
#[inline(always)]
fn each_component<I: Iterator>(
    row: &[u8],
    (texel, k, bytes): (usize, usize, usize),
    items: I,
    mut f: impl FnMut(&[u8], I::Item),
) {
    #[inline(always)]
    fn run<const C: usize, I: Iterator>(
        row: &[u8],
        (k, bytes): (usize, usize),
        items: I,
        f: &mut impl FnMut(&[u8], I::Item),
    ) {
        for (t, item) in row.chunks_exact(C * bytes).zip(items) {
            f(&t[k * bytes..(k + 1) * bytes], item);
        }
    }
    match texel {
        t if t == bytes => run::<1, I>(row, (k, bytes), items, &mut f),
        t if t == 2 * bytes => run::<2, I>(row, (k, bytes), items, &mut f),
        t if t == 4 * bytes => run::<4, I>(row, (k, bytes), items, &mut f),
        _ => {
            for (t, item) in row.chunks_exact(texel).zip(items) {
                f(&t[k * bytes..(k + 1) * bytes], item);
            }
        }
    }
}

/// [`TexelFormat::Unorm8`].
pub enum Unorm8 {}
/// [`TexelFormat::Unorm16`].
pub enum Unorm16 {}
/// [`TexelFormat::Float16`].
pub enum Float16 {}
/// [`TexelFormat::Float32`].
pub enum Float32 {}

impl sealed::Sealed for Unorm8 {}
impl sealed::Sealed for Unorm16 {}
impl sealed::Sealed for Float16 {}
impl sealed::Sealed for Float32 {}

/// `v` in `0..=1` as an integer of `0..=scale`, rounded half away from zero
/// (as [`f32::round`]). NaN stores as 0.
///
/// Not `(v.clamp(0.0, 1.0) * scale).round()`, which is the same number: on
/// x86-64's baseline (no SSE4.1 `roundps`) `round` is a call into libm for
/// each value, and keeps the loops around it from being vectorized. For
/// `0 <= x < 2^24` the truncation and the fraction it leaves are exact, so
/// the fraction decides the rounding as `round` does.
#[inline(always)]
fn unorm(v: f32, scale: f32) -> u32 {
    let x = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) } * scale;
    let whole = x as i32;
    (whole + (x - whole as f32 >= 0.5) as i32) as u32
}

impl Texel for Unorm8 {
    const FORMAT: TexelFormat = TexelFormat::Unorm8;
    const BYTES: usize = 1;
    const LOWEST: f32 = 0.0;

    #[inline(always)]
    fn encode(v: f32, dst: &mut [u8]) {
        dst[0] = unorm(v, 255.0) as u8;
    }

    #[inline(always)]
    fn decode(src: &[u8]) -> f32 {
        src[0] as f32 / 255.0
    }
}

impl Texel for Unorm16 {
    const FORMAT: TexelFormat = TexelFormat::Unorm16;
    const BYTES: usize = 2;
    const LOWEST: f32 = 0.0;

    #[inline(always)]
    fn encode(v: f32, dst: &mut [u8]) {
        dst[..2].copy_from_slice(&(unorm(v, 65535.0) as u16).to_ne_bytes());
    }

    #[inline(always)]
    fn decode(src: &[u8]) -> f32 {
        u16::from_ne_bytes([src[0], src[1]]) as f32 / 65535.0
    }
}

/// Values a half-float row is converted in at a time, on the stack.
const HALF_CHUNK: usize = 256;

impl Texel for Float16 {
    const FORMAT: TexelFormat = TexelFormat::Float16;
    const BYTES: usize = 2;
    const LOWEST: f32 = half::f16::MIN.to_f32_const();

    #[inline]
    fn encode(v: f32, dst: &mut [u8]) {
        dst[..2].copy_from_slice(&half::f16::from_f32(v).to_bits().to_ne_bytes());
    }

    #[inline]
    fn decode(src: &[u8]) -> f32 {
        half::f16::from_bits(u16::from_ne_bytes([src[0], src[1]])).to_f32()
    }

    /// A chunk at a time through `half`'s slice conversion, which uses the
    /// CPU's own half-float conversion (F16C on x86-64, found at run time)
    /// eight values to an instruction, rather than a call per value. The
    /// same rounding, so the same bits.
    fn encode_row(values: &[f32], row: &mut [u8], texel: usize, k: usize) {
        use half::slice::HalfFloatSliceExt;
        let mut halves = [half::f16::ZERO; HALF_CHUNK];
        for (values, row) in values
            .chunks(HALF_CHUNK)
            .zip(row.chunks_mut(HALF_CHUNK * texel))
        {
            let n = values.len().min(row.len() / texel);
            let halves = &mut halves[..n];
            halves.convert_from_f32_slice(&values[..n]);
            each_component_mut(row, (texel, k, 2), halves.iter(), |d, h| {
                d.copy_from_slice(&h.to_bits().to_ne_bytes())
            });
        }
    }

    /// As [`encode_row`](Self::encode_row), the other way.
    fn decode_row(row: &[u8], texel: usize, k: usize, out: &mut [f32]) {
        use half::slice::HalfFloatSliceExt;
        let mut halves = [half::f16::ZERO; HALF_CHUNK];
        for (out, row) in out
            .chunks_mut(HALF_CHUNK)
            .zip(row.chunks(HALF_CHUNK * texel))
        {
            let n = out.len().min(row.len() / texel);
            let halves = &mut halves[..n];
            each_component(row, (texel, k, 2), halves.iter_mut(), |s, h| {
                *h = half::f16::from_bits(u16::from_ne_bytes([s[0], s[1]]))
            });
            halves.convert_to_f32_slice(&mut out[..n]);
        }
    }

    /// Both conversions a chunk at a time, the stored halves read back
    /// without reading the row again.
    fn encode_row_read_back(values: &mut [f32], row: &mut [u8], texel: usize, k: usize) {
        use half::slice::HalfFloatSliceExt;
        let mut halves = [half::f16::ZERO; HALF_CHUNK];
        for (values, row) in values
            .chunks_mut(HALF_CHUNK)
            .zip(row.chunks_mut(HALF_CHUNK * texel))
        {
            let n = values.len().min(row.len() / texel);
            let halves = &mut halves[..n];
            halves.convert_from_f32_slice(&values[..n]);
            each_component_mut(row, (texel, k, 2), halves.iter(), |d, h| {
                d.copy_from_slice(&h.to_bits().to_ne_bytes())
            });
            halves.convert_to_f32_slice(&mut values[..n]);
        }
    }
}

impl Texel for Float32 {
    const FORMAT: TexelFormat = TexelFormat::Float32;
    const BYTES: usize = 4;
    const LOWEST: f32 = f32::MIN;

    #[inline(always)]
    fn encode(v: f32, dst: &mut [u8]) {
        dst[..4].copy_from_slice(&v.to_ne_bytes());
    }

    #[inline(always)]
    fn decode(src: &[u8]) -> f32 {
        f32::from_ne_bytes([src[0], src[1], src[2], src[3]])
    }
}

/// The kind every channel of a volume is stored as: wide float if any channel
/// is, else float if any is, else 16-bit if any is, else 8-bit. A stack's
/// channels share a sample type in practice; this only decides the rare
/// mixed case, conservatively.
pub fn common_kind(kinds: &[VolumeKind]) -> VolumeKind {
    if kinds.contains(&VolumeKind::F32Wide) {
        VolumeKind::F32Wide
    } else if kinds.contains(&VolumeKind::F32) {
        VolumeKind::F32
    } else if kinds.contains(&VolumeKind::U16) {
        VolumeKind::U16
    } else {
        VolumeKind::U8
    }
}

/// One packed texture: which channels it holds and how many components it has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureLayout {
    /// The first channel it holds; the others follow in component order.
    pub first_channel: usize,
    /// Channels it holds (1..=4).
    pub channels: usize,
    /// Components per texel: 1, 2 or 4. Three channels take an RGBA texture
    /// with the fourth component unused, as GPUs have no three-component
    /// sampled formats.
    pub components: usize,
}

/// Where every channel of a volume lives, and how big it all is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolumeLayout {
    pub dims: (u32, u32, u32),
    pub channels: usize,
    pub format: TexelFormat,
    /// One or two textures.
    pub textures: Vec<TextureLayout>,
    /// Mip levels, level 0 included.
    pub levels: u32,
}

impl VolumeLayout {
    /// The layout for `channels` channels (clamped to `1..=MAX_CHANNELS`) of
    /// `dims` voxels stored as `format`.
    pub fn new(dims: (u32, u32, u32), channels: usize, format: TexelFormat) -> VolumeLayout {
        let channels = channels.clamp(1, MAX_CHANNELS);
        let mut textures = Vec::new();
        let mut first = 0;
        while first < channels {
            let n = (channels - first).min(PER_TEXTURE);
            textures.push(TextureLayout {
                first_channel: first,
                channels: n,
                components: match n {
                    1 => 1,
                    2 => 2,
                    _ => 4,
                },
            });
            first += n;
        }
        let dims = (dims.0.max(1), dims.1.max(1), dims.2.max(1));
        VolumeLayout {
            dims,
            channels,
            format,
            textures,
            levels: mip_levels(dims),
        }
    }

    /// The size of level `level`: each axis halved per level, rounded down, at
    /// least 1 — the rule GPUs use for mip chains.
    pub fn level_dims(&self, level: u32) -> (u32, u32, u32) {
        level_dims(self.dims, level)
    }

    /// Bytes of one texel of texture `t`.
    pub fn texel_bytes(&self, t: usize) -> usize {
        self.textures[t].components * self.format.bytes()
    }

    /// Bytes of level `level` of texture `t`.
    pub fn level_bytes(&self, t: usize, level: u32) -> usize {
        let (w, h, d) = self.level_dims(level);
        w as usize * h as usize * d as usize * self.texel_bytes(t)
    }

    /// Bytes of one z-slice of level 0 of texture `t`.
    pub fn slice_bytes(&self, t: usize) -> usize {
        self.dims.0 as usize * self.dims.1 as usize * self.texel_bytes(t)
    }

    /// Every byte the GPU holds for texture `t` of this volume, every level
    /// of it: `0` for one the volume does not use, where a placeholder
    /// stands. What a renderer leases for it ([`crate::budget`]).
    pub fn texture_bytes(&self, t: usize) -> u64 {
        if t >= self.textures.len() {
            return 0;
        }
        (0..self.levels)
            .map(|l| self.level_bytes(t, l) as u64)
            .sum()
    }

    /// Every byte the GPU will hold for this volume, every level of every
    /// texture.
    pub fn total_bytes(&self) -> usize {
        (0..self.textures.len())
            .map(|t| {
                (0..self.levels)
                    .map(|l| self.level_bytes(t, l))
                    .sum::<usize>()
            })
            .sum()
    }

    /// Which texture channel `c` is in, and which component of it.
    pub fn place(&self, c: usize) -> (usize, usize) {
        (c / PER_TEXTURE, c % PER_TEXTURE)
    }
}

/// How many mip levels a volume of `dims` gets.
pub fn mip_levels(dims: (u32, u32, u32)) -> u32 {
    let largest = dims.0.max(dims.1).max(dims.2).max(1);
    (32 - largest.leading_zeros()).min(MAX_LEVELS)
}

/// Bytes the GPU holds per level-0 voxel for `channels` channels in `format`,
/// mip chain included (it adds at most an eighth, then a sixty-fourth, ...),
/// for a budget to divide by.
pub fn bytes_per_voxel(channels: usize, format: TexelFormat) -> f64 {
    let layout = VolumeLayout::new((1, 1, 1), channels, format);
    let components: usize = layout.textures.iter().map(|t| t.components).sum();
    // 1 + 1/8 + 1/64 + 1/512: the most three halvings can add.
    components as f64 * format.bytes() as f64 * (1.0 + 1.0 / 8.0 + 1.0 / 64.0 + 1.0 / 512.0)
}

fn level_dims(dims: (u32, u32, u32), level: u32) -> (u32, u32, u32) {
    (
        (dims.0 >> level).max(1),
        (dims.1 >> level).max(1),
        (dims.2 >> level).max(1),
    )
}

/// The largest value of each channel in each [`BRICK`]-voxel cube of level 0.
#[derive(Clone, Debug, PartialEq)]
pub struct BrickMaxima {
    /// Bricks per axis.
    pub dims: (u32, u32, u32),
    /// Per channel, `dims.0 * dims.1 * dims.2` maxima, x fastest. A brick
    /// whose samples are all NaN holds negative infinity. In a finished
    /// volume ([`PackedVolume::finish`], [`finish_with`]) a brick whose
    /// largest sample is a zero holds `+0.0`, whichever zeros it has.
    ///
    /// [`finish_with`]: PackedVolume::finish_with
    pub max: Vec<Vec<f32>>,
}

impl BrickMaxima {
    /// Bricks per axis for a level-0 volume of `dims`.
    pub fn grid(dims: (u32, u32, u32)) -> (u32, u32, u32) {
        (
            dims.0.div_ceil(BRICK).max(1),
            dims.1.div_ceil(BRICK).max(1),
            dims.2.div_ceil(BRICK).max(1),
        )
    }

    /// The maxima of `channels` channels of a level-0 volume of `dims`
    /// before anything is folded in: negative infinity in every brick, which
    /// is also what a brick of nothing but NaN keeps.
    pub fn empty(dims: (u32, u32, u32), channels: usize) -> BrickMaxima {
        let grid = Self::grid(dims);
        let cells = grid.0 as usize * grid.1 as usize * grid.2 as usize;
        BrickMaxima {
            dims: grid,
            max: vec![vec![f32::NEG_INFINITY; cells]; channels],
        }
    }

    /// Fold in row `y` of z-slice `z` of channel `c`: `values` from `x = 0`,
    /// in texture units as stored, that is decoded from the texels. A
    /// builder writing level 0 a slice at a time folds each row it writes,
    /// while the row is at hand, instead of reading the whole volume back
    /// after ([`PackedVolume::finish_with`]). NaN never wins.
    #[inline]
    pub fn fold_row(&mut self, c: usize, y: u32, z: u32, values: &[f32]) {
        let (bx, by, _) = self.dims;
        let at = ((z / BRICK) as usize * by as usize + (y / BRICK) as usize) * bx as usize;
        let row = &mut self.max[c][at..at + bx as usize];
        for (slot, brick) in row.iter_mut().zip(values.chunks(BRICK as usize)) {
            for &v in brick {
                if v > *slot {
                    *slot = v;
                }
            }
        }
    }

    /// Fold in `other`, the maxima of another part of the same volume.
    ///
    /// Folding and merging keep the first of equal values, so a brick whose
    /// largest samples are `0.0` and `-0.0` keeps whichever came first: the
    /// same number, but not the same bits, from one order of rows and grids
    /// to the next. [`PackedVolume::finish_with`] settles it.
    pub fn merge(&mut self, other: &BrickMaxima) {
        debug_assert_eq!(self.dims, other.dims);
        for (a, b) in self.max.iter_mut().zip(&other.max) {
            for (a, &b) in a.iter_mut().zip(b) {
                if b > *a {
                    *a = b;
                }
            }
        }
    }

    /// Every zero maximum as `+0.0`, so that the maxima are the same bits
    /// whatever order their rows were folded in and their grids merged.
    fn positive_zeros(mut self) -> BrickMaxima {
        for m in self.max.iter_mut().flatten() {
            if *m == 0.0 {
                *m = 0.0;
            }
        }
        self
    }
}

/// A volume ready to upload: every level of every texture, plus its brick
/// maxima.
#[derive(Clone, Debug)]
pub struct PackedVolume {
    pub layout: VolumeLayout,
    /// Per texture, per level (level 0 first), the texels, x fastest, then y,
    /// then z, components interleaved.
    pub levels: Vec<Vec<Vec<u8>>>,
    pub bricks: BrickMaxima,
}

impl PackedVolume {
    /// A volume of `layout` with level 0 zeroed and nothing else yet: fill
    /// level 0 (see [`level0_mut`](Self::level0_mut)), then call
    /// [`finish`](Self::finish).
    pub fn new(layout: VolumeLayout) -> PackedVolume {
        let levels = (0..layout.textures.len())
            .map(|t| vec![vec![0u8; layout.level_bytes(t, 0)]])
            .collect();
        let bricks = BrickMaxima {
            dims: BrickMaxima::grid(layout.dims),
            max: Vec::new(),
        };
        PackedVolume {
            layout,
            levels,
            bricks,
        }
    }

    /// Level 0 of every texture, to fill. Texture `t`'s z-slice `z` is the
    /// `layout.slice_bytes(t)`-byte chunk at `z`, so a builder can hand
    /// disjoint slices to parallel workers with `chunks_mut`.
    pub fn level0_mut(&mut self) -> Vec<&mut [u8]> {
        self.levels
            .iter_mut()
            .map(|l| l[0].as_mut_slice())
            .collect()
    }

    /// Pack channels given one buffer each — `kind` samples, native-endian,
    /// `dims` voxels, x fastest — and finish. The straightforward way in, for
    /// a caller that already has whole channels (tests, small volumes); a
    /// builder writing slices in parallel fills [`level0_mut`] instead.
    ///
    /// [`level0_mut`]: Self::level0_mut
    pub fn from_channels(
        dims: (u32, u32, u32),
        channels: &[(VolumeKind, &[u8])],
        format: TexelFormat,
    ) -> PackedVolume {
        let layout = VolumeLayout::new(dims, channels.len(), format);
        let mut packed = PackedVolume::new(layout.clone());
        let width = layout.dims.0 as usize;
        let rows = layout.dims.1 as usize * layout.dims.2 as usize;
        let mut values = vec![0.0f32; width];
        for (c, (kind, bytes)) in channels.iter().enumerate().take(layout.channels) {
            let (t, k) = layout.place(c);
            let texel = layout.texel_bytes(t);
            let line = width * texel;
            let dst = &mut packed.levels[t][0];
            for r in 0..rows {
                for (x, v) in values.iter_mut().enumerate() {
                    *v = read_sample(*kind, bytes, r * width + x);
                }
                format.encode_row(&values, &mut dst[r * line..(r + 1) * line], texel, k);
            }
        }
        packed.finish();
        packed
    }

    /// Whether every buffer is the size the layout says — every level of
    /// every texture, and the brick maxima of every channel — which is what
    /// an upload hands the GPU. Fails for a volume that was never
    /// [`finish`](Self::finish)ed, or whose fields were changed after.
    pub fn check(&self) -> Result<(), String> {
        let layout = &self.layout;
        // The textures are what the backends upload them as only in the
        // packing `VolumeLayout::new` chooses: three components, say, would
        // be read as four.
        let packing = VolumeLayout::new(layout.dims, layout.channels, layout.format);
        if (packing.dims, packing.channels, &packing.textures)
            != (layout.dims, layout.channels, &layout.textures)
        {
            return Err("the layout is not one VolumeLayout::new makes".into());
        }
        if layout.levels == 0 || layout.levels > mip_levels(layout.dims) {
            return Err(format!(
                "{} mip levels for a volume that has {}",
                layout.levels,
                mip_levels(layout.dims)
            ));
        }
        if self.levels.len() != layout.textures.len() {
            return Err(format!(
                "levels for {} textures, where the layout has {}",
                self.levels.len(),
                layout.textures.len()
            ));
        }
        for (t, levels) in self.levels.iter().enumerate() {
            if levels.len() != layout.levels as usize {
                return Err(format!(
                    "texture {t} has {} of its {} levels: finish() builds the rest",
                    levels.len(),
                    layout.levels
                ));
            }
            for (level, data) in levels.iter().enumerate() {
                let want = layout.level_bytes(t, level as u32);
                if data.len() != want {
                    return Err(format!(
                        "level {level} of texture {t} is {} bytes, where its size takes {want}",
                        data.len()
                    ));
                }
            }
        }
        let grid = BrickMaxima::grid(layout.dims);
        let bricks = grid.0 as usize * grid.1 as usize * grid.2 as usize;
        if self.bricks.dims != grid
            || self.bricks.max.len() != layout.channels
            || self.bricks.max.iter().any(|m| m.len() != bricks)
        {
            return Err("the brick maxima do not match the volume: finish() builds them".into());
        }
        Ok(())
    }

    /// Build the mip chain and the brick maxima from level 0.
    pub fn finish(&mut self) {
        self.build_mips();
        self.bricks = with_texel!(self.layout.format, T => {
            brick_maxima::<T>(&self.layout, &self.levels)
        })
        .positive_zeros();
    }

    /// Build the mip chain from level 0, and take `bricks` as its brick
    /// maxima: for a builder that folded them as it wrote level 0
    /// ([`BrickMaxima::fold_row`]), which saves [`finish`](Self::finish)'s
    /// pass over the whole volume to find them. Its zero maxima are stored
    /// as `+0.0`, as `finish` stores them, so a builder whose threads fold
    /// rows in whatever order they get them still ends with the same bits.
    pub fn finish_with(&mut self, bricks: BrickMaxima) {
        self.build_mips();
        self.set_bricks(bricks);
    }

    /// Take `bricks` as the brick maxima, as [`finish_with`](Self::finish_with)
    /// does, without building the mip chain: for a builder that builds it a
    /// slab at a time after ([`mip_step`](Self::mip_step)).
    pub fn set_bricks(&mut self, bricks: BrickMaxima) {
        debug_assert_eq!(bricks.dims, BrickMaxima::grid(self.layout.dims));
        self.bricks = bricks.positive_zeros();
    }

    /// The whole mip chain: every level of every texture, each a step of
    /// its own, and so built across threads, a level at a time.
    fn build_mips(&mut self) {
        let mut at = MipCursor::default();
        while !at.done(&self.layout) {
            self.mip_step(&mut at, None);
        }
    }

    /// Build the next slab of the mip chain from `at`, and move `at` past
    /// it; how many components of the level above the slab read, `0` when
    /// the chain was already complete. A slab is z-slices of one level of one
    /// texture, made from the level above it, which earlier steps built: as
    /// many slices as read no more than `components` components of that
    /// level, and at least one ([`MipCursor::next_reads`] says what that one
    /// reads), or with `None` the rest of the level.
    ///
    /// The chain is the same bytes however it is cut into slabs, so a caller
    /// that cannot spend the time a whole level takes in one go — a builder
    /// on a browser's only thread — spreads it across calls, and
    /// [`finish`](Self::finish) is these steps a level at a time. A slab is
    /// built across threads with the `rayon` feature. Level 0 must be
    /// complete before the first step.
    pub fn mip_step(&mut self, at: &mut MipCursor, components: Option<u64>) -> u64 {
        let PackedVolume { layout, levels, .. } = self;
        if at.settle(layout) {
            return 0;
        }
        let (t, level) = (at.texture, at.level);
        let tex_components = layout.textures[t].components;
        let src_dims = layout.level_dims(level - 1);
        let dst_dims = layout.level_dims(level);
        let levels = &mut levels[t];
        let level_bytes = layout.level_bytes(t, level);
        if at.z == 0 {
            // The level starts here: whatever an earlier finish left of it,
            // or of the levels below it, is replaced. Built whole, it is
            // zeroed by the allocator, which natively costs nothing until a
            // page is written; built a slab at a time, it is reserved and
            // grown a slab at a time below, as the slabs are written. In a
            // browser memory the allocator has used before is cleared before
            // it is handed over zeroed: a level 1 of 64 MiB, zeroed at once,
            // took the step that started it from 20 ms to 33.
            levels.truncate(level as usize);
            levels.push(match components {
                None => vec![0u8; level_bytes],
                Some(_) => Vec::with_capacity(level_bytes),
            });
        }
        let slice_bytes = level_bytes / dst_dims.2 as usize;
        let left = dst_dims.2 - at.z;
        let per_slice = slice_reads(src_dims, tex_components);
        let slices = match components {
            None => left,
            Some(n) => (n / per_slice).clamp(1, left as u64) as u32,
        };
        let (above, this) = levels.split_at_mut(level as usize);
        let src = &above[level as usize - 1];
        let from = at.z as usize * slice_bytes;
        let to = from + slices as usize * slice_bytes;
        let dst = &mut this[0];
        if dst.len() < to {
            dst.resize(to, 0);
        }
        let out = &mut dst[from..to];
        with_texel!(layout.format, T => {
            max_reduce_into::<T>(src, src_dims, dst_dims, tex_components, at.z, out)
        });
        at.z += slices;
        slices as u64 * per_slice
    }
}

/// What a slice of a mip level reads of the level above it, `src_dims`
/// large, whose texels have `components` components: two of its slices,
/// every component of every texel. (The last slice of a level made from an
/// odd number reads three; a cost, not a count, needs no more.)
fn slice_reads(src_dims: (u32, u32, u32), components: usize) -> u64 {
    2 * src_dims.0 as u64 * src_dims.1 as u64 * components as u64
}

/// Where a mip chain built a slab at a time has got to
/// ([`PackedVolume::mip_step`]): the texture, the level of it being built,
/// and the first of that level's z-slices still to build. The default is
/// the start: the first slice of level 1 of the first texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MipCursor {
    texture: usize,
    level: u32,
    z: u32,
}

impl Default for MipCursor {
    fn default() -> Self {
        MipCursor {
            texture: 0,
            level: 1,
            z: 0,
        }
    }
}

impl MipCursor {
    /// Whether the mip chain of a volume of `layout` is complete up to here:
    /// every level of every texture built.
    pub fn done(&self, layout: &VolumeLayout) -> bool {
        self.next_reads(layout) == 0
    }

    /// How many components of the level above the next slice of the mip
    /// chain of a volume of `layout` reads: the least a
    /// [`mip_step`](PackedVolume::mip_step) from here reads. `0` when the
    /// chain is complete.
    pub fn next_reads(&self, layout: &VolumeLayout) -> u64 {
        let mut at = *self;
        if at.settle(layout) {
            return 0;
        }
        let components = layout.textures[at.texture].components;
        slice_reads(layout.level_dims(at.level - 1), components)
    }

    /// Move past a level all of whose slices are built, and past a texture
    /// all of whose levels are; whether that leaves nothing to build.
    fn settle(&mut self, layout: &VolumeLayout) -> bool {
        loop {
            if self.texture >= layout.textures.len() {
                return true;
            }
            if self.level < layout.levels {
                if self.z < layout.level_dims(self.level).2 {
                    return false;
                }
                self.level += 1;
                self.z = 0;
            } else {
                self.texture += 1;
                self.level = 1;
                self.z = 0;
            }
        }
    }
}

/// Where an upload of a volume a share at a time has got to
/// ([`UploadCursor::slabs`]): the texture, the level of it being written, and
/// the first of that level's z-slices still to write. The default is the
/// start: the first slice of level 0 of the first texture.
///
/// Pure arithmetic over a [`VolumeLayout`], so the backends cut an upload the
/// same way, and a host's test double counts it as they do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadCursor {
    texture: usize,
    level: u32,
    z: u32,
}

/// Whole z-slices `z..z + depth` of level `level` of texture `texture`: the
/// bytes `bytes` of `PackedVolume::levels[texture][level]`, which one write
/// hands the GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slab {
    pub texture: usize,
    pub level: u32,
    pub z: u32,
    pub depth: u32,
    pub bytes: std::ops::Range<usize>,
}

impl UploadCursor {
    /// Whether every level of every texture of a volume of `layout` is
    /// written up to here.
    pub fn done(&self, layout: &VolumeLayout) -> bool {
        let mut at = *self;
        at.settle(layout)
    }

    /// The writes of one share of the upload of a volume of `layout`, from
    /// here, moving past each as it is yielded: whole z-slices, in the order
    /// the volume is laid out (every level of the first texture, level 0
    /// first, then the second texture's), none more than `slab` bytes, and
    /// no more than `budget` bytes in all. Except that the first is at least
    /// one slice, whatever that costs, and so is every write past `slab`: a
    /// share always makes progress, and a slice is never split.
    ///
    /// `slab` bounds what one write stages before the backend submits it;
    /// `budget` what one share of the upload, one frame's, writes. With
    /// `u64::MAX` for a budget, the share is the rest of the volume.
    pub fn slabs<'a>(&'a mut self, layout: &'a VolumeLayout, budget: u64, slab: u64) -> Slabs<'a> {
        Slabs {
            at: self,
            layout,
            left: budget,
            slab,
            first: true,
        }
    }

    /// Move past a level all of whose slices are written, and past a texture
    /// all of whose levels are; whether that leaves nothing to write.
    fn settle(&mut self, layout: &VolumeLayout) -> bool {
        loop {
            if self.texture >= layout.textures.len() {
                return true;
            }
            if self.level < layout.levels {
                if self.z < layout.level_dims(self.level).2 {
                    return false;
                }
                self.level += 1;
                self.z = 0;
            } else {
                self.texture += 1;
                self.level = 0;
                self.z = 0;
            }
        }
    }
}

/// One share of an upload, a slab at a time: see [`UploadCursor::slabs`].
pub struct Slabs<'a> {
    at: &'a mut UploadCursor,
    layout: &'a VolumeLayout,
    /// What is left of the share's budget, in bytes.
    left: u64,
    slab: u64,
    /// Nothing has been yielded yet.
    first: bool,
}

impl Iterator for Slabs<'_> {
    type Item = Slab;

    fn next(&mut self) -> Option<Slab> {
        if self.at.settle(self.layout) {
            return None;
        }
        let UploadCursor { texture, level, z } = *self.at;
        let (w, h, d) = self.layout.level_dims(level);
        let slice = w as u64 * h as u64 * self.layout.texel_bytes(texture) as u64;
        let fit = self.left / slice;
        if fit == 0 && !self.first {
            return None;
        }
        let depth = (self.slab / slice).min(fit).clamp(1, (d - z) as u64) as u32;
        self.first = false;
        self.left = self.left.saturating_sub(depth as u64 * slice);
        self.at.z += depth;
        let start = z as usize * slice as usize;
        Some(Slab {
            texture,
            level,
            z,
            depth,
            bytes: start..start + depth as usize * slice as usize,
        })
    }
}

/// Sample `i` of a `kind` buffer, in texture units.
#[inline]
pub fn read_sample(kind: VolumeKind, bytes: &[u8], i: usize) -> f32 {
    match kind {
        VolumeKind::U8 => bytes[i] as f32 / 255.0,
        VolumeKind::U16 => u16::from_ne_bytes([bytes[2 * i], bytes[2 * i + 1]]) as f32 / 65535.0,
        VolumeKind::F32 | VolumeKind::F32Wide => f32::from_ne_bytes([
            bytes[4 * i],
            bytes[4 * i + 1],
            bytes[4 * i + 2],
            bytes[4 * i + 3],
        ]),
    }
}

/// The source texels a destination index covers along one axis: its two
/// texels, and on an odd-sized axis the last destination also takes the
/// leftover, so the maximum misses nothing.
#[inline]
fn cover(i: u32, dst: u32, src: u32) -> std::ops::Range<u32> {
    let lo = (2 * i).min(src - 1);
    let mut hi = (2 * i + 2).min(src);
    if i + 1 == dst {
        hi = src;
    }
    lo..hi.max(lo + 1)
}

/// Z-slices `first..` of the next mip level down, into `out`, whole slices
/// of the level from `first` on: each texel the maximum of the ones it
/// covers, component by component. NaN never wins; a texel over nothing but
/// NaN and minus infinity holds [`TexelFormat::lowest`].
///
/// Each slice is worked out from the level above alone, so a level built a
/// slab of slices at a time ([`PackedVolume::mip_step`]) is the same bytes
/// as one built whole, whatever the slabs.
///
/// A row at a time: each source row the output row covers is decoded once,
/// all its components, then folded into the output row's maxima, which are
/// encoded together. Each output component still compares the components it
/// covers in the order it always did — source z, then y, then x — so even a
/// tie between `0.0` and `-0.0` keeps the same one.
fn max_reduce_into<T: Texel>(
    src: &[u8],
    src_dims: (u32, u32, u32),
    dst_dims: (u32, u32, u32),
    components: usize,
    first: u32,
    out: &mut [u8],
) {
    let (sw, sh, sd) = src_dims;
    let (dw, dh, dd) = dst_dims;
    let src_line = sw as usize * components * T::BYTES;
    let dst_line = dw as usize * components * T::BYTES;
    let slab = dst_line * dh as usize;
    // `row` is one source row decoded, `best` the output row's maxima: kept
    // from one output slice to the next a thread builds.
    let fill = |(row, best): &mut (Vec<f32>, Vec<f32>), z: u32, dst: &mut [u8]| {
        row.resize(sw as usize * components, 0.0);
        best.resize(dw as usize * components, 0.0);
        let zs = cover(z, dd, sd);
        for (y, dst) in dst.chunks_exact_mut(dst_line).enumerate() {
            let ys = cover(y as u32, dh, sh);
            best.fill(f32::NEG_INFINITY);
            for sz in zs.clone() {
                for sy in ys.clone() {
                    let at = (sz as usize * sh as usize + sy as usize) * src_line;
                    // The components of a texel are consecutive, so a row of
                    // texels is a row of components one `BYTES` apart.
                    T::decode_row(&src[at..at + src_line], T::BYTES, 0, row);
                    match components {
                        1 => fold_row_pairs::<1>(best, row),
                        2 => fold_row_pairs::<2>(best, row),
                        4 => fold_row_pairs::<4>(best, row),
                        _ => fold_row_covers(best, row, components, (dw, sw)),
                    }
                }
            }
            for b in best.iter_mut() {
                if *b == f32::NEG_INFINITY {
                    *b = T::LOWEST;
                }
            }
            T::encode_row(best, dst, T::BYTES, 0);
        }
    };
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(slab)
            .enumerate()
            .for_each_init(Default::default, |scratch, (z, dst)| {
                fill(scratch, first + z as u32, dst)
            });
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut scratch = Default::default();
        for (z, dst) in out.chunks_mut(slab).enumerate() {
            fill(&mut scratch, first + z as u32, dst);
        }
    }
}

/// Fold a decoded source row into `best`, the maxima of the output row it
/// belongs to, `C` components a texel: along x each output texel covers
/// source texels `2x` and `2x + 1`, in that order, and on an odd-sized row
/// the last one also the texel left over — [`cover`]'s rule, for the sizes
/// [`level_dims`] gives (`dw = max(sw / 2, 1)`), written so that the
/// compiler can keep it in vector registers.
#[inline]
fn fold_row_pairs<const C: usize>(best: &mut [f32], row: &[f32]) {
    for (best, pair) in best
        .as_chunks_mut::<C>()
        .0
        .iter_mut()
        .zip(row.chunks_exact(2 * C))
    {
        for k in 0..C {
            let mut m = best[k];
            if pair[k] > m {
                m = pair[k];
            }
            if pair[C + k] > m {
                m = pair[C + k];
            }
            best[k] = m;
        }
    }
    let sw = row.len() / C;
    if sw % 2 == 1 {
        let (last, odd) = (best.len() - C, (sw - 1) * C);
        for k in 0..C {
            if row[odd + k] > best[last + k] {
                best[last + k] = row[odd + k];
            }
        }
    }
}

/// [`fold_row_pairs`] for any number of components, through [`cover`].
fn fold_row_covers(best: &mut [f32], row: &[f32], components: usize, (dw, sw): (u32, u32)) {
    for (x, best) in best.chunks_exact_mut(components).enumerate() {
        for sx in cover(x as u32, dw, sw) {
            let texel = &row[sx as usize * components..][..components];
            for (b, &v) in best.iter_mut().zip(texel) {
                if v > *b {
                    *b = v;
                }
            }
        }
    }
}

/// The largest value of every channel in every brick of level 0: each row
/// decoded and folded in ([`BrickMaxima::fold_row`]), as a builder that
/// folds them while it writes level 0 does.
fn brick_maxima<T: Texel>(layout: &VolumeLayout, levels: &[Vec<Vec<u8>>]) -> BrickMaxima {
    let (w, h, d) = layout.dims;
    let empty = || BrickMaxima::empty(layout.dims, layout.channels);
    // Fold one z-slice of level 0 into a grid of maxima. Each thread keeps a
    // whole (small) grid of its own and the grids are merged at the end, so the
    // work splits by slice however few brick layers there are.
    let slice = |(mut grid, mut row): (BrickMaxima, Vec<f32>), z: u32| {
        row.resize(w as usize, 0.0);
        for y in 0..h {
            for c in 0..layout.channels {
                let (t, k) = layout.place(c);
                let texel = layout.texel_bytes(t);
                let line = w as usize * texel;
                let at = (z as usize * h as usize + y as usize) * line;
                T::decode_row(&levels[t][0][at..at + line], texel, k, &mut row);
                grid.fold_row(c, y, z, &row);
            }
        }
        (grid, row)
    };
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        (0..d)
            .into_par_iter()
            .fold(|| (empty(), Vec::new()), slice)
            .map(|(grid, _)| grid)
            .reduce(empty, |mut a, b| {
                a.merge(&b);
                a
            })
    }
    #[cfg(not(feature = "rayon"))]
    {
        (0..d).fold((empty(), Vec::new()), slice).0
    }
}

/// What decides whether a part of the volume can be seen: the per-channel
/// contrast windows (in texture units, as `(min, max)` pairs), which channels
/// are on, the compositing mode and the isosurface threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Visibility {
    pub num_channels: usize,
    pub windows: [f32; MAX_CHANNELS * 2],
    pub enabled: [bool; MAX_CHANNELS],
    pub render: VolumeRender,
    pub iso: f32,
}

impl Visibility {
    /// What `params` makes visible.
    pub fn of(params: &crate::VolumeParams) -> Visibility {
        let mut enabled = [false; MAX_CHANNELS];
        for (e, &v) in enabled.iter_mut().zip(&params.enabled) {
            *e = v > 0.5;
        }
        Visibility {
            num_channels: params.num_channels.clamp(0, MAX_CHANNELS as i32) as usize,
            windows: params.windows,
            enabled,
            render: params.render_mode,
            iso: params.iso,
        }
    }
}

/// Which bricks can contribute to the picture under `vis`: one byte per brick
/// of `bricks`, 255 where a ray must sample, 0 where it may skip.
///
/// A brick contributes when some enabled channel's maximum in it would come
/// through that channel's window above zero — for the maximum projection and
/// the volume rendering, where a windowed zero adds nothing — or would reach
/// the threshold, for the isosurface. Every other brick holds only samples the
/// shaders would turn into nothing, so skipping them changes no pixel.
///
/// Then **grown by one brick** in every direction: a sample near a brick's
/// face is filtered from voxels across it, and a mip level spans several, so a
/// ray may only skip a brick whose whole neighbourhood is empty. One brick
/// ([`BRICK`] voxels) covers trilinear and tricubic filtering at every level
/// up to [`MAX_LEVELS`].
pub fn occupancy(bricks: &BrickMaxima, vis: &Visibility) -> Vec<u8> {
    let (bx, by, bz) = bricks.dims;
    let n = bx as usize * by as usize * bz as usize;
    let surface = vis.render == VolumeRender::Surface;
    // A threshold at or below zero is met by every sample, windowed to zero or
    // not: nothing can be skipped.
    if surface && vis.iso <= 0.0 {
        return vec![255; n];
    }
    let windows: Vec<(usize, f32, f32)> = (0..vis.num_channels.min(bricks.max.len()))
        .filter(|&c| vis.enabled[c])
        .map(|c| {
            let lo = vis.windows[2 * c];
            let hi = vis.windows[2 * c + 1];
            // The shaders' own windowing: (v - lo) / max(hi - lo, 1e-6).
            (c, lo, (hi - lo).max(1e-6))
        })
        .collect();
    // Filtering (trilinear, the B-spline, the max-reduced levels) only ever
    // blends, so no sample in a brick's neighbourhood exceeds its maximum, and
    // windowing is monotonic: the maximum decides. For the projection and the
    // volume rendering the test is a sign, exact in floating point; the
    // threshold comparison is the shaders' expression with a margin for a GPU
    // dividing a few units in the last place differently.
    let mut seed = vec![0u8; n];
    for (i, s) in seed.iter_mut().enumerate() {
        let hot = windows.iter().any(|&(c, lo, span)| {
            let m = bricks.max[c][i];
            if surface {
                (m - lo) / span + 1e-5 >= vis.iso
            } else {
                m > lo
            }
        });
        if hot {
            *s = 255;
        }
    }
    dilate(&seed, bricks.dims)
}

/// Every cell within one cell (26 neighbours) of a set one, set.
fn dilate(src: &[u8], (bx, by, bz): (u32, u32, u32)) -> Vec<u8> {
    let (bx, by, bz) = (bx as i64, by as i64, bz as i64);
    let at = |x: i64, y: i64, z: i64| ((z * by + y) * bx + x) as usize;
    let mut out = vec![0u8; src.len()];
    for z in 0..bz {
        for y in 0..by {
            for x in 0..bx {
                if src[at(x, y, z)] == 0 {
                    continue;
                }
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                            if (0..bx).contains(&nx)
                                && (0..by).contains(&ny)
                                && (0..bz).contains(&nz)
                            {
                                out[at(nx, ny, nz)] = 255;
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
#[path = "pack_tests.rs"]
mod tests;
