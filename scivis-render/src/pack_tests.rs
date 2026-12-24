use super::*;

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

/// Every voxel of channel `c` at level `level`, decoded.
fn channel(p: &PackedVolume, c: usize, level: u32) -> Vec<f32> {
    let (t, k) = p.layout.place(c);
    let texel = p.layout.texel_bytes(t);
    let fb = p.layout.format.bytes();
    let (w, h, d) = p.layout.level_dims(level);
    let data = &p.levels[t][level as usize];
    (0..(w * h * d) as usize)
        .map(|i| p.layout.format.decode(&data[i * texel + k * fb..]))
        .collect()
}

#[test]
fn channels_are_packed_four_to_a_texture() {
    let comps = |n: usize| -> Vec<(usize, usize, usize)> {
        VolumeLayout::new((4, 4, 4), n, TexelFormat::Unorm16)
            .textures
            .iter()
            .map(|t| (t.first_channel, t.channels, t.components))
            .collect()
    };
    assert_eq!(comps(1), [(0, 1, 1)]);
    assert_eq!(comps(2), [(0, 2, 2)]);
    assert_eq!(comps(3), [(0, 3, 4)], "no three-component formats");
    assert_eq!(comps(4), [(0, 4, 4)]);
    assert_eq!(comps(5), [(0, 4, 4), (4, 1, 1)]);
    assert_eq!(comps(6), [(0, 4, 4), (4, 2, 2)]);
    assert_eq!(comps(9), comps(6), "clamped to MAX_CHANNELS");
}

#[test]
fn encodings_round_trip() {
    let mut buf = [0u8; 4];
    for f in [
        TexelFormat::Unorm8,
        TexelFormat::Unorm16,
        TexelFormat::Float16,
        TexelFormat::Float32,
    ] {
        // Values each format holds exactly.
        let exact: &[f32] = match f {
            TexelFormat::Unorm8 => &[0.0, 51.0 / 255.0, 1.0],
            TexelFormat::Unorm16 => &[0.0, 12345.0 / 65535.0, 1.0],
            _ => &[0.0, 0.25, 0.5, 1.0],
        };
        for &v in exact {
            f.encode(v, &mut buf);
            assert_eq!(f.decode(&buf), v, "{f:?} {v}");
        }
    }
    // Normalized formats clamp; NaN stores as zero.
    TexelFormat::Unorm16.encode(2.0, &mut buf);
    assert_eq!(TexelFormat::Unorm16.decode(&buf), 1.0);
    TexelFormat::Unorm8.encode(f32::NAN, &mut buf);
    assert_eq!(TexelFormat::Unorm8.decode(&buf), 0.0);
    // Floats keep their range.
    TexelFormat::Float32.encode(-1234.5, &mut buf);
    assert_eq!(TexelFormat::Float32.decode(&buf), -1234.5);
}

/// Every 16-bit sample survives the trip through normalized units exactly.
#[test]
fn sixteen_bit_samples_are_stored_exactly() {
    let samples: Vec<u16> = (0..=65535u32).step_by(7).map(|v| v as u16).collect();
    let n = samples.len() as u32;
    let bytes = u16_bytes(&samples);
    let p = PackedVolume::from_channels(
        (n, 1, 1),
        &[(VolumeKind::U16, &bytes)],
        TexelFormat::Unorm16,
    );
    let level0 = &p.levels[0][0];
    let back: Vec<u16> = level0
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_ne_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(back, samples);
}

#[test]
fn two_channels_interleave_in_one_texture() {
    let a = u16_bytes(&[0, 1000, 2000, 3000]);
    let b = u16_bytes(&[65535, 4, 5, 6]);
    let p = PackedVolume::from_channels(
        (2, 2, 1),
        &[(VolumeKind::U16, &a), (VolumeKind::U16, &b)],
        TexelFormat::Unorm16,
    );
    assert_eq!(p.levels.len(), 1);
    let raw: Vec<u16> = p.levels[0][0]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_ne_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(raw, [0, 65535, 1000, 4, 2000, 5, 3000, 6]);
}

#[test]
fn levels_halve_down_to_one_and_stop_at_the_cap() {
    let l = VolumeLayout::new((1366, 1366, 69), 2, TexelFormat::Unorm16);
    assert_eq!(l.levels, MAX_LEVELS);
    assert_eq!(l.level_dims(1), (683, 683, 34));
    assert_eq!(l.level_dims(3), (170, 170, 8));
    assert_eq!(
        VolumeLayout::new((1, 1, 1), 1, TexelFormat::Unorm8).levels,
        1
    );
    assert_eq!(
        VolumeLayout::new((2, 1, 1), 1, TexelFormat::Unorm8).levels,
        2
    );
    assert_eq!(
        VolumeLayout::new((5, 3, 1), 1, TexelFormat::Unorm8).levels,
        3
    );
    // The budget's per-voxel figure covers what the layout allocates.
    let per = bytes_per_voxel(2, TexelFormat::Unorm16);
    let voxels = 1366.0 * 1366.0 * 69.0;
    assert!(l.total_bytes() as f64 <= per * voxels);
    assert!(l.total_bytes() as f64 > 4.0 * voxels);
}

/// A level keeps the brightest texel it covers, including the odd one left
/// over on an odd-sized axis, all the way down.
#[test]
fn every_level_keeps_the_brightest_voxel() {
    let (w, h, d) = (7u32, 5u32, 3u32);
    for spot in [(0, 0, 0), (6, 4, 2), (6, 0, 1), (3, 2, 0)] {
        let mut v = vec![0.1f32; (w * h * d) as usize];
        v[((spot.2 * h + spot.1) * w + spot.0) as usize] = 0.9;
        let bytes = f32_bytes(&v);
        let p = PackedVolume::from_channels(
            (w, h, d),
            &[(VolumeKind::F32, &bytes)],
            TexelFormat::Float32,
        );
        for level in 0..p.layout.levels {
            let c = channel(&p, 0, level);
            let top = c.iter().cloned().fold(f32::MIN, f32::max);
            assert_eq!(top, 0.9, "spot {spot:?}, level {level}");
            assert!(c.iter().all(|&x| x == 0.1 || x == 0.9));
        }
    }
}

#[test]
fn bricks_hold_each_channels_maximum() {
    // 40 x 20 x 3: bricks of 16 make a 3 x 2 x 1 grid.
    let (w, h, d) = (40u32, 20u32, 3u32);
    let n = (w * h * d) as usize;
    let mut a = vec![0u16; n];
    let mut b = vec![100u16; n];
    // Channel 0: one bright voxel in brick (2, 1, 0).
    a[((2 * h + 18) * w + 35) as usize] = 50_000;
    // Channel 1: one in brick (0, 0, 0).
    b[((h + 3) * w + 2) as usize] = 9_000;
    let p = PackedVolume::from_channels(
        (w, h, d),
        &[
            (VolumeKind::U16, &u16_bytes(&a)),
            (VolumeKind::U16, &u16_bytes(&b)),
        ],
        TexelFormat::Unorm16,
    );
    assert_eq!(p.bricks.dims, (3, 2, 1));
    let unit = |v: u16| v as f32 / 65535.0;
    assert_eq!(p.bricks.max[0][3 + 2], unit(50_000));
    assert_eq!(p.bricks.max[0][0], 0.0);
    assert_eq!(p.bricks.max[1][0], unit(9_000));
    assert_eq!(p.bricks.max[1][1], unit(100));
}

#[test]
fn an_all_nan_brick_is_never_the_maximum() {
    let v = vec![f32::NAN; 8];
    let p = PackedVolume::from_channels(
        (2, 2, 2),
        &[(VolumeKind::F32, &f32_bytes(&v))],
        TexelFormat::Float32,
    );
    assert_eq!(p.bricks.max[0][0], f32::NEG_INFINITY);
}

/// A coarse level over nothing but NaN is as dark as the NaN below it, under
/// any window: 0.0 would show as a fifth of the way up a window from -0.5.
/// And finite, so filtering it with a neighbour cannot make a NaN.
#[test]
fn a_level_over_nothing_but_nan_holds_the_lowest_value() {
    let v = vec![f32::NAN; 8];
    for (format, lowest) in [
        (TexelFormat::Float16, -65504.0),
        (TexelFormat::Float32, f32::MIN),
    ] {
        let p =
            PackedVolume::from_channels((2, 2, 2), &[(VolumeKind::F32, &f32_bytes(&v))], format);
        assert_eq!(channel(&p, 0, 1), vec![lowest], "{format:?}");
        assert_eq!(format.lowest(), lowest);
    }
    // Integer data has no NaN, and its floor is zero as before.
    assert_eq!(TexelFormat::Unorm16.lowest(), 0.0);
}

#[test]
fn only_a_finished_volume_of_the_sizes_its_layout_says_passes() {
    let layout = VolumeLayout::new((20, 9, 5), 5, TexelFormat::Unorm16);
    let mut p = PackedVolume::new(layout);
    assert!(p.check().is_err(), "no mip chain and no bricks yet");
    p.finish();
    assert_eq!(p.check(), Ok(()));

    let mut short = p.clone();
    short.levels[1][2].pop();
    assert!(short.check().is_err(), "a level a byte short");

    let mut bricks = p.clone();
    bricks.bricks.max.pop();
    assert!(bricks.check().is_err(), "a channel without brick maxima");

    let mut levels = p.clone();
    levels.layout.levels += 1;
    assert!(levels.check().is_err(), "more levels than the size has");

    // Three components with buffers to match: the GPU would read four.
    let mut three = VolumeLayout::new((8, 8, 8), 3, TexelFormat::Unorm8);
    three.textures[0].components = 3;
    let mut odd = PackedVolume::new(three);
    odd.finish();
    assert!(
        odd.check().is_err(),
        "a packing VolumeLayout::new does not make"
    );
}

fn vis(render: VolumeRender, windows: &[(f32, f32)], enabled: &[bool]) -> Visibility {
    let mut w = [0.0; MAX_CHANNELS * 2];
    let mut e = [false; MAX_CHANNELS];
    for (c, &(lo, hi)) in windows.iter().enumerate() {
        w[2 * c] = lo;
        w[2 * c + 1] = hi;
        e[c] = enabled[c];
    }
    Visibility {
        num_channels: windows.len(),
        windows: w,
        enabled: e,
        render,
        iso: 0.5,
    }
}

/// A 5 x 1 x 1 brick grid with one value per brick, for the occupancy tests.
fn row(values: &[f32]) -> BrickMaxima {
    BrickMaxima {
        dims: (values.len() as u32, 1, 1),
        max: vec![values.to_vec()],
    }
}

#[test]
fn a_brick_below_the_window_is_skipped_and_its_neighbours_kept() {
    // Only brick 2 rises above the window's bottom (0.3).
    let b = row(&[0.1, 0.2, 0.31, 0.3, 0.0]);
    let occ = occupancy(&b, &vis(VolumeRender::Mip, &[(0.3, 0.8)], &[true]));
    // Brick 2, grown by one each side.
    assert_eq!(occ, [0, 255, 255, 255, 0]);
    // Alpha compositing adds nothing for a windowed zero either.
    let occ = occupancy(&b, &vis(VolumeRender::Alpha, &[(0.3, 0.8)], &[true]));
    assert_eq!(occ, [0, 255, 255, 255, 0]);
}

#[test]
fn the_isosurface_skips_what_cannot_reach_its_threshold() {
    // Window 0.2..0.6, threshold halfway: windowed 0.5 at raw 0.4.
    let b = row(&[0.39, 0.1, 0.1, 0.4, 0.1]);
    let occ = occupancy(&b, &vis(VolumeRender::Surface, &[(0.2, 0.6)], &[true]));
    assert_eq!(occ, [0, 0, 255, 255, 255]);
    // A threshold of zero is met everywhere.
    let mut v = vis(VolumeRender::Surface, &[(0.2, 0.6)], &[true]);
    v.iso = 0.0;
    assert_eq!(occupancy(&b, &v), [255; 5]);
}

#[test]
fn a_channel_that_is_off_shows_nothing() {
    let b = BrickMaxima {
        dims: (3, 1, 1),
        max: vec![vec![0.0, 0.0, 0.0], vec![0.0, 0.0, 0.9]],
    };
    let both = vis(VolumeRender::Mip, &[(0.1, 1.0), (0.1, 1.0)], &[true, true]);
    assert_eq!(occupancy(&b, &both), [0, 255, 255]);
    let first_only = vis(VolumeRender::Mip, &[(0.1, 1.0), (0.1, 1.0)], &[true, false]);
    assert_eq!(occupancy(&b, &first_only), [0, 0, 0]);
}

#[test]
fn growth_reaches_every_neighbour_in_three_dimensions() {
    let mut max = vec![0.0f32; 27];
    max[13] = 1.0; // the centre of a 3 x 3 x 3 grid
    let b = BrickMaxima {
        dims: (3, 3, 3),
        max: vec![max],
    };
    let occ = occupancy(&b, &vis(VolumeRender::Mip, &[(0.5, 1.0)], &[true]));
    assert!(occ.iter().all(|&o| o == 255));
}

/// The packing as it was before its loops were made generic over the texel
/// format, a `match` per component per voxel: the oracle the generic loops
/// are held to, bit for bit.
mod reference {
    use super::*;

    fn unorm(v: f32, scale: f32) -> f32 {
        if v.is_nan() {
            return 0.0;
        }
        (v.clamp(0.0, 1.0) * scale).round()
    }

    pub fn encode(format: TexelFormat, v: f32, dst: &mut [u8]) {
        match format {
            TexelFormat::Unorm8 => dst[0] = unorm(v, 255.0) as u8,
            TexelFormat::Unorm16 => {
                dst[..2].copy_from_slice(&(unorm(v, 65535.0) as u16).to_ne_bytes())
            }
            TexelFormat::Float16 => {
                dst[..2].copy_from_slice(&half::f16::from_f32(v).to_bits().to_ne_bytes())
            }
            TexelFormat::Float32 => dst[..4].copy_from_slice(&v.to_ne_bytes()),
        }
    }

    pub fn decode(format: TexelFormat, src: &[u8]) -> f32 {
        match format {
            TexelFormat::Unorm8 => src[0] as f32 / 255.0,
            TexelFormat::Unorm16 => u16::from_ne_bytes([src[0], src[1]]) as f32 / 65535.0,
            TexelFormat::Float16 => {
                half::f16::from_bits(u16::from_ne_bytes([src[0], src[1]])).to_f32()
            }
            TexelFormat::Float32 => f32::from_ne_bytes([src[0], src[1], src[2], src[3]]),
        }
    }

    fn max_reduce(
        src: &[u8],
        (sw, sh, sd): (u32, u32, u32),
        (dw, dh, dd): (u32, u32, u32),
        components: usize,
        format: TexelFormat,
    ) -> Vec<u8> {
        let fb = format.bytes();
        let texel = components * fb;
        let mut out = vec![0u8; dw as usize * dh as usize * dd as usize * texel];
        for z in 0..dd {
            let zs = cover(z, dd, sd);
            for y in 0..dh {
                let ys = cover(y, dh, sh);
                for x in 0..dw {
                    let xs = cover(x, dw, sw);
                    for k in 0..components {
                        let mut best = f32::NEG_INFINITY;
                        for sz in zs.clone() {
                            for sy in ys.clone() {
                                let row = (sz as usize * sh as usize + sy as usize) * sw as usize;
                                for sx in xs.clone() {
                                    let at = (row + sx as usize) * texel + k * fb;
                                    let v = decode(format, &src[at..at + fb]);
                                    if v > best {
                                        best = v;
                                    }
                                }
                            }
                        }
                        if best == f32::NEG_INFINITY {
                            best = format.lowest();
                        }
                        let at =
                            (((z * dh + y) as usize) * dw as usize + x as usize) * texel + k * fb;
                        encode(format, best, &mut out[at..at + fb]);
                    }
                }
            }
        }
        out
    }

    fn brick_maxima(layout: &VolumeLayout, levels: &[Vec<Vec<u8>>]) -> BrickMaxima {
        let grid = BrickMaxima::grid(layout.dims);
        let (w, h, d) = layout.dims;
        let (bx, by, bz) = grid;
        let fb = layout.format.bytes();
        let cells = bx as usize * by as usize * bz as usize;
        let mut max = vec![vec![f32::NEG_INFINITY; cells]; layout.channels];
        for z in 0..d {
            let layer = (z / BRICK) as usize * bx as usize * by as usize;
            for y in 0..h {
                let row = layer + (y / BRICK) as usize * bx as usize;
                let base = (z as usize * h as usize + y as usize) * w as usize;
                for (c, max_c) in max.iter_mut().enumerate() {
                    let (t, k) = layout.place(c);
                    let texel = layout.texel_bytes(t);
                    for x in 0..w {
                        let at = (base + x as usize) * texel + k * fb;
                        let v = decode(layout.format, &levels[t][0][at..at + fb]);
                        let slot = &mut max_c[row + (x / BRICK) as usize];
                        if v > *slot {
                            *slot = v;
                        }
                    }
                }
            }
        }
        BrickMaxima { dims: grid, max }
    }

    /// `PackedVolume::from_channels`, as it was.
    pub fn pack(
        dims: (u32, u32, u32),
        channels: &[(VolumeKind, &[u8])],
        format: TexelFormat,
    ) -> PackedVolume {
        let layout = VolumeLayout::new(dims, channels.len(), format);
        let mut levels: Vec<Vec<Vec<u8>>> = (0..layout.textures.len())
            .map(|t| vec![vec![0u8; layout.level_bytes(t, 0)]])
            .collect();
        let voxels = dims.0 as usize * dims.1 as usize * dims.2 as usize;
        let fb = format.bytes();
        for (c, (kind, bytes)) in channels.iter().enumerate().take(layout.channels) {
            let (t, k) = layout.place(c);
            let texel = layout.texel_bytes(t);
            for i in 0..voxels {
                let at = i * texel + k * fb;
                encode(
                    format,
                    read_sample(*kind, bytes, i),
                    &mut levels[t][0][at..at + fb],
                );
            }
        }
        for (t, tex) in layout.textures.iter().enumerate() {
            for level in 1..layout.levels {
                let next = max_reduce(
                    &levels[t][level as usize - 1],
                    layout.level_dims(level - 1),
                    layout.level_dims(level),
                    tex.components,
                    format,
                );
                levels[t].push(next);
            }
        }
        let bricks = brick_maxima(&layout, &levels);
        PackedVolume {
            layout,
            levels,
            bricks,
        }
    }
}

/// A small fast generator for test volumes.
struct XorShift(u32);

impl XorShift {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
}

/// A channel of `voxels` random samples of `kind`, native-endian. Float ones
/// are mostly in `-0.5..1.5`, with NaN, both infinities, both zeros, values
/// past the half-float range and half-float subnormals mixed in, and with
/// `nan_from` set, nothing but NaN from that voxel on.
fn random_channel(
    kind: VolumeKind,
    voxels: usize,
    rng: &mut XorShift,
    nan_from: Option<usize>,
) -> Vec<u8> {
    match kind {
        VolumeKind::U8 => (0..voxels).map(|_| rng.next() as u8).collect(),
        VolumeKind::U16 => (0..voxels)
            .flat_map(|_| (rng.next() as u16).to_ne_bytes())
            .collect(),
        VolumeKind::F32 | VolumeKind::F32Wide => (0..voxels)
            .flat_map(|i| {
                let r = rng.next();
                let v = if nan_from.is_some_and(|from| i >= from) {
                    f32::NAN
                } else {
                    match r % 64 {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => f32::NEG_INFINITY,
                        3 => 0.0,
                        4 => -0.0,
                        5 => 70_000.0 * (r >> 8) as f32 / (1 << 24) as f32,
                        6 => -70_000.0 * (r >> 8) as f32 / (1 << 24) as f32,
                        7 => 1e-6 * (r >> 8) as f32 / (1 << 24) as f32,
                        _ => (r >> 8) as f32 / (1 << 23) as f32 - 0.5,
                    }
                };
                v.to_ne_bytes()
            })
            .collect(),
    }
}

/// Every byte of every level, and every brick maximum, of `a` and `b` agree.
fn assert_same_volume(a: &PackedVolume, b: &PackedVolume, what: &str) {
    assert_eq!(a.layout, b.layout, "{what}: layout");
    for (t, (la, lb)) in a.levels.iter().zip(&b.levels).enumerate() {
        assert_eq!(la.len(), lb.len(), "{what}: levels of texture {t}");
        for (level, (da, db)) in la.iter().zip(lb).enumerate() {
            if let Some(i) = da.iter().zip(db).position(|(x, y)| x != y) {
                panic!("{what}: texture {t}, level {level} differs first at byte {i}");
            }
            assert_eq!(da.len(), db.len(), "{what}: texture {t}, level {level}");
        }
    }
    assert_eq!(a.bricks, b.bricks, "{what}: brick maxima");
}

/// Packing a volume, its mip chain and its brick maxima give, bit for bit,
/// what they gave when every component of every voxel went through a
/// `match` on the format: for every format, one to six channels (one, two
/// and four components a texture), odd sizes, and float data with NaN, the
/// infinities, both zeros, values a half float cannot hold, and boxes of
/// nothing but NaN.
#[test]
fn packing_is_bit_identical_to_the_per_voxel_packer() {
    let mut rng = XorShift(0x1234_5678);
    let formats = [
        TexelFormat::Unorm8,
        TexelFormat::Unorm16,
        TexelFormat::Float16,
        TexelFormat::Float32,
    ];
    let sizes = [(1, 1, 1), (2, 1, 1), (7, 5, 3), (33, 17, 19), (40, 20, 9)];
    for format in formats {
        for kind in [
            VolumeKind::U8,
            VolumeKind::U16,
            VolumeKind::F32,
            VolumeKind::F32Wide,
        ] {
            for &dims in &sizes {
                for channels in [1usize, 2, 3, 5, 6] {
                    let voxels = (dims.0 * dims.1 * dims.2) as usize;
                    // The last channel's second half NaN, for all-NaN boxes.
                    let data: Vec<Vec<u8>> = (0..channels)
                        .map(|c| {
                            let nan_from = (c + 1 == channels).then_some(voxels / 2);
                            random_channel(kind, voxels, &mut rng, nan_from)
                        })
                        .collect();
                    let input: Vec<(VolumeKind, &[u8])> =
                        data.iter().map(|d| (kind, d.as_slice())).collect();
                    let got = PackedVolume::from_channels(dims, &input, format);
                    let want = reference::pack(dims, &input, format);
                    assert_same_volume(
                        &got,
                        &want,
                        &format!("{format:?}, {kind:?}, {dims:?}, {channels} channels"),
                    );
                }
            }
        }
    }
}

/// Mixed channels are stored as the widest of their kinds, a wide float
/// widest of all.
#[test]
fn the_common_kind_is_the_widest() {
    use VolumeKind::*;
    for (kinds, want) in [
        (&[U8, U8][..], U8),
        (&[U8, U16], U16),
        (&[U16, F32, U8], F32),
        (&[F32, F32Wide, U16], F32Wide),
        (&[F32Wide, U8], F32Wide),
    ] {
        assert_eq!(common_kind(kinds), want, "{kinds:?}");
    }
}

/// The values every encoding is checked on: every half float there is, a
/// sweep through every kind of `f32` (a pattern in every 8191, NaNs and
/// subnormals among them), the special values, and for the normalized
/// formats each code's rounding midpoint with its nearest neighbours, which
/// is where a rounding shortcut would show.
fn texel_inputs<T: Texel>() -> Vec<f32> {
    let mut v: Vec<f32> = (0..=u16::MAX)
        .map(|b| half::f16::from_bits(b).to_f32())
        .collect();
    v.extend((0..=u32::MAX).step_by(8191).map(f32::from_bits));
    v.extend([
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7f80_0001),
        f32::from_bits(0xffc0_1234),
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::MIN,
        f32::MAX,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::EPSILON,
        65504.0,
        65520.0,
        -65520.0,
    ]);
    let scale = match T::FORMAT {
        TexelFormat::Unorm8 => 255u32,
        TexelFormat::Unorm16 => 65535,
        _ => 0,
    };
    for code in 0..=scale {
        for at in [
            code as f32 / scale as f32,
            (code as f32 + 0.5) / scale as f32,
        ] {
            let bits = at.to_bits();
            v.extend((bits.saturating_sub(3)..=bits + 3).map(f32::from_bits));
        }
    }
    v
}

/// One format's [`Texel`] type, value by value and a row at a time, alone in
/// its texels and as one component of two or four (the strides the row loops
/// are compiled for), of three, and of texels whose size is no multiple of a
/// component's, stores and reads back exactly what the per-voxel `match` did,
/// and touches no other byte; a row stored and read back in one go leaves the
/// values it reads back.
fn texel_agrees_with_the_reference<T: Texel>() {
    let f = T::FORMAT;
    let b = T::BYTES;
    assert_eq!(b, f.bytes());
    assert_eq!(T::LOWEST.to_bits(), f.lowest().to_bits());
    let inputs = texel_inputs::<T>();
    for &v in &inputs {
        let (mut got, mut via_format, mut want) = ([0u8; 4], [0u8; 4], [0u8; 4]);
        T::encode(v, &mut got);
        f.encode(v, &mut via_format);
        reference::encode(f, v, &mut want);
        assert_eq!(got, want, "{f:?}: {v:e} ({:#010x})", v.to_bits());
        assert_eq!(via_format, want, "{f:?} through TexelFormat: {v:e}");
        let back = T::decode(&got);
        assert_eq!(back.to_bits(), reference::decode(f, &want).to_bits());
        assert_eq!(f.decode(&got).to_bits(), back.to_bits());
    }
    for (texel, k) in [
        (b, 0),
        (4 * b, 0),
        (4 * b, 3),
        (2 * b, 1),
        (3 * b, 2),
        (b + 1, 0),
    ] {
        let n = inputs.len();
        let mut want = vec![0xA5u8; n * texel];
        for (i, &v) in inputs.iter().enumerate() {
            reference::encode(f, v, &mut want[i * texel + k * b..]);
        }
        let mut got = vec![0xA5u8; n * texel];
        T::encode_row(&inputs, &mut got, texel, k);
        assert!(
            got == want,
            "{f:?} encode_row, component {k} of {texel}-byte texels"
        );
        let mut via_format = vec![0xA5u8; n * texel];
        f.encode_row(&inputs, &mut via_format, texel, k);
        assert!(via_format == want, "{f:?} TexelFormat::encode_row");
        let mut out = vec![0.0f32; n];
        T::decode_row(&got, texel, k, &mut out);
        let mut via_format = vec![0.0f32; n];
        f.decode_row(&got, texel, k, &mut via_format);
        let mut read_back = inputs.clone();
        let mut stored = vec![0xA5u8; n * texel];
        T::encode_row_read_back(&mut read_back, &mut stored, texel, k);
        assert!(stored == want, "{f:?} encode_row_read_back stores");
        let mut via_format_back = inputs.clone();
        let mut via_format_stored = vec![0xA5u8; n * texel];
        f.encode_row_read_back(&mut via_format_back, &mut via_format_stored, texel, k);
        assert!(via_format_stored == want);
        for i in 0..n {
            let at = i * texel + k * b;
            let want = reference::decode(f, &got[at..at + b]).to_bits();
            assert_eq!(out[i].to_bits(), want, "{f:?} decode_row, texel {i}");
            assert_eq!(via_format[i].to_bits(), want);
            assert_eq!(read_back[i].to_bits(), want, "{f:?} read back, texel {i}");
            assert_eq!(via_format_back[i].to_bits(), want);
        }
    }
    // Every stored pattern of a 16-bit format reads back as it did.
    if b == 2 {
        let all: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_ne_bytes).collect();
        let mut out = vec![0.0f32; 1 << 16];
        T::decode_row(&all, 2, 0, &mut out);
        for (i, o) in out.iter().enumerate() {
            let want = reference::decode(f, &all[2 * i..]).to_bits();
            assert_eq!(o.to_bits(), want, "{f:?} decodes {i:#06x}");
        }
    }
}

/// Each format's generic encoding and decoding, the ones the volume build's
/// loops are compiled with, is the per-voxel `match` it replaced, bit for
/// bit: over every half float, a dense sweep of `f32` with NaN and the
/// infinities, and every rounding midpoint of the normalized formats.
#[test]
fn every_texel_type_encodes_and_decodes_as_its_format_did() {
    texel_agrees_with_the_reference::<Unorm8>();
    texel_agrees_with_the_reference::<Unorm16>();
    texel_agrees_with_the_reference::<Float16>();
    texel_agrees_with_the_reference::<Float32>();
}

/// Brick maxima folded a row at a time, in any order and split across any
/// number of partial grids merged after, are the ones the finished volume's
/// level 0 has: odd sizes, and boxes of nothing but NaN, which keep negative
/// infinity.
#[test]
fn folded_brick_maxima_are_the_finished_volumes() {
    let mut rng = XorShift(0xC0FF_EE11);
    for format in [
        TexelFormat::Unorm16,
        TexelFormat::Float16,
        TexelFormat::Float32,
    ] {
        for dims in [(17, 33, 18), (40, 3, 35), (1, 1, 1)] {
            let channels = 3;
            let voxels = (dims.0 * dims.1 * dims.2) as usize;
            let data: Vec<Vec<u8>> = (0..channels)
                .map(|c| {
                    let nan_from = (c == 2).then_some(voxels / 3);
                    random_channel(VolumeKind::F32, voxels, &mut rng, nan_from)
                })
                .collect();
            let input: Vec<(VolumeKind, &[u8])> = data
                .iter()
                .map(|d| (VolumeKind::F32, d.as_slice()))
                .collect();
            let finished = PackedVolume::from_channels(dims, &input, format);
            let layout = &finished.layout;
            let (w, h, d) = dims;
            // Three partial grids, the slices dealt out among them backwards.
            let mut parts = vec![BrickMaxima::empty(dims, channels); 3];
            let mut row = vec![0.0f32; w as usize];
            for z in (0..d).rev() {
                for y in 0..h {
                    for c in 0..channels {
                        let (t, k) = layout.place(c);
                        let texel = layout.texel_bytes(t);
                        let at = ((z * h + y) * w) as usize * texel;
                        format.decode_row(&finished.levels[t][0][at..], texel, k, &mut row);
                        parts[(z % 3) as usize].fold_row(c, y, z, &row);
                    }
                }
            }
            let mut folded = parts.pop().unwrap();
            for part in &parts {
                folded.merge(part);
            }
            assert_eq!(folded, finished.bricks, "{format:?} {dims:?}");
            // A normalized format stores NaN as 0; a float one keeps it.
            if !format.is_unorm() && voxels > 4096 {
                assert!(
                    finished.bricks.max[2].contains(&f32::NEG_INFINITY),
                    "{format:?} {dims:?}: a brick of nothing but NaN"
                );
            }
            let mut with = PackedVolume::new(layout.clone());
            with.levels
                .iter_mut()
                .zip(&finished.levels)
                .for_each(|(a, b)| a[0] = b[0].clone());
            with.finish_with(folded);
            assert_same_volume(
                &with,
                &finished,
                &format!("finish_with {format:?} {dims:?}"),
            );
        }
    }
}

/// A brick whose largest samples are zeros holds +0.0 when the volume is
/// finished, whichever zero its samples meet first and whichever order its
/// rows are folded in: the maxima are the same bits from one build to the
/// next, however a builder's threads share the slices out.
#[test]
fn a_zero_maximum_is_always_positive_zero() {
    // 20 x 2 x 2: bricks of 16 make a 2 x 1 x 1 grid. Brick 0 meets -0.0
    // first, brick 1 meets 0.0 first; both hold nothing larger.
    let (w, h, d) = (20u32, 2u32, 2u32);
    let mut v = vec![-1.0f32; (w * h * d) as usize];
    for (i, x) in v.iter_mut().enumerate() {
        let (x_at, first) = (i as u32 % w, i < w as usize);
        if x_at % 4 == 1 {
            *x = if (x_at < 16) == first { -0.0 } else { 0.0 };
        }
    }
    for format in [TexelFormat::Float16, TexelFormat::Float32] {
        let p =
            PackedVolume::from_channels((w, h, d), &[(VolumeKind::F32, &f32_bytes(&v))], format);
        let bits: Vec<u32> = p.bricks.max[0].iter().map(|m| m.to_bits()).collect();
        assert_eq!(bits, [0, 0], "{format:?}: finish");
        // Folded forwards into one grid and backwards into another: each
        // keeps the zero it met first, and finish_with settles both.
        let mut row = vec![0.0f32; w as usize];
        for backwards in [false, true] {
            let mut grid = BrickMaxima::empty((w, h, d), 1);
            let mut fold = |z: u32, y: u32| {
                let at = ((z * h + y) * w) as usize * format.bytes();
                format.decode_row(&p.levels[0][0][at..], format.bytes(), 0, &mut row);
                grid.fold_row(0, y, z, &row);
            };
            for i in 0..h * d {
                let i = if backwards { h * d - 1 - i } else { i };
                fold(i / h, i % h);
            }
            assert!(grid.max[0]
                .iter()
                .any(|m| m.to_bits() == (-0.0f32).to_bits()));
            let mut with = PackedVolume::new(p.layout.clone());
            with.levels[0][0] = p.levels[0][0].clone();
            with.finish_with(grid);
            let bits: Vec<u32> = with.bricks.max[0].iter().map(|m| m.to_bits()).collect();
            assert_eq!(
                bits,
                [0, 0],
                "{format:?}: finish_with, backwards {backwards}"
            );
        }
    }
}

/// A mip chain built a slab at a time is the one `finish` builds, to the
/// byte, however small the slabs: one slice a step, a few, or a step that
/// takes the rest of a level after some slices were built — for every
/// format, one, two and four components a texture, two textures, odd sizes,
/// a volume one slice deep and one of a single voxel, which has no mip chain
/// to build. Each step builds at least one slice, reads no more than it was
/// given unless that one slice needs more (and then reads what the cursor
/// said it would), and none goes past what the cursor says is done.
#[test]
fn a_mip_chain_built_a_slab_at_a_time_is_the_whole_ones() {
    let mut rng = XorShift(0x5EED_0001);
    for format in [
        TexelFormat::Unorm8,
        TexelFormat::Unorm16,
        TexelFormat::Float16,
        TexelFormat::Float32,
    ] {
        for dims in [(33, 17, 19), (40, 20, 1), (9, 2, 30), (1, 1, 1)] {
            for channels in [1usize, 2, 3, 6] {
                let voxels = (dims.0 * dims.1 * dims.2) as usize;
                let data: Vec<Vec<u8>> = (0..channels)
                    .map(|_| random_channel(VolumeKind::F32, voxels, &mut rng, None))
                    .collect();
                let input: Vec<(VolumeKind, &[u8])> = data
                    .iter()
                    .map(|d| (VolumeKind::F32, d.as_slice()))
                    .collect();
                let whole = PackedVolume::from_channels(dims, &input, format);
                let layout = &whole.layout;
                // What a slice of level 1 reads of level 0, a component a
                // texel.
                let (w1, h1, _) = layout.level_dims(0);
                let per_slice = 2 * w1 as u64 * h1 as u64;
                for (what, budget, rest_after) in [
                    ("a slice a step", Some(1), None),
                    ("three slices a step", Some(3 * 4 * per_slice), None),
                    ("the rest after two steps", Some(1), Some(2)),
                ] {
                    let mut stepped = PackedVolume::new(layout.clone());
                    for (a, b) in stepped.levels.iter_mut().zip(&whole.levels) {
                        a[0] = b[0].clone();
                    }
                    stepped.set_bricks(whole.bricks.clone());
                    let mut at = MipCursor::default();
                    let mut steps = 0;
                    while !at.done(layout) {
                        let budget = if rest_after.is_some_and(|n| steps >= n) {
                            None
                        } else {
                            budget
                        };
                        let before = at;
                        let least = at.next_reads(layout);
                        let read = stepped.mip_step(&mut at, budget);
                        assert_ne!(at, before, "{what}: a step builds something");
                        assert!(
                            read >= least && read.is_multiple_of(least),
                            "{what}: whole slices"
                        );
                        if let Some(n) = budget {
                            assert!(read <= n.max(least), "{what}: {read} read for {n}");
                        }
                        steps += 1;
                    }
                    assert_eq!(stepped.mip_step(&mut at, budget), 0, "nothing left");
                    assert_eq!(at.next_reads(layout), 0);
                    stepped.check().expect("complete");
                    assert_same_volume(
                        &stepped,
                        &whole,
                        &format!("{what}: {format:?}, {dims:?}, {channels} channels"),
                    );
                    let levels = layout.levels as usize - 1;
                    if levels == 0 {
                        assert_eq!(steps, 0, "a single voxel has no mip chain");
                    } else if budget == Some(1) && rest_after.is_none() {
                        let slices: u32 = (1..layout.levels).map(|l| layout.level_dims(l).2).sum();
                        assert_eq!(steps, slices as usize * layout.textures.len(), "{what}");
                    }
                }
            }
        }
    }
}

/// Every share of an upload of `layout` at `budget` bytes a share, slabs of
/// at most `slab`, until it is done.
fn shares(layout: &VolumeLayout, budget: u64, slab: u64) -> Vec<Vec<Slab>> {
    let mut cursor = UploadCursor::default();
    let mut shares = Vec::new();
    while !cursor.done(layout) {
        shares.push(cursor.slabs(layout, budget, slab).collect::<Vec<_>>());
        assert!(shares.len() < 100_000, "never done");
    }
    shares
}

/// A new volume of 256 MB (1024 x 1024 x 112 16-bit samples, and its three
/// coarser levels: 255.9 MB) handed over 64 MB a frame is up in four, in
/// writes of 32 MB at most.
#[test]
fn a_256_mb_volume_is_four_shares_of_64_mb() {
    let layout = VolumeLayout::new((1024, 1024, 112), 1, TexelFormat::Unorm16);
    assert_eq!(layout.levels, 4);
    assert!(layout.total_bytes() <= 256 << 20 && layout.total_bytes() > 255 << 20);
    let shares = shares(&layout, 64 << 20, 32 << 20);
    assert_eq!(shares.len(), 4);
    for share in &shares {
        let bytes: usize = share.iter().map(|s| s.bytes.len()).sum();
        assert!(bytes <= 64 << 20, "{bytes}");
        assert!(share.iter().all(|s| s.bytes.len() <= 32 << 20));
    }
}

/// However it is cut, an upload writes every slice of every level of every
/// texture once, in the order the volume is laid out, each write within the
/// slab and the share within its budget, unless a single slice is more.
#[test]
fn an_upload_in_shares_writes_every_slice_once_in_order() {
    let layouts = [
        VolumeLayout::new((40, 36, 32), 6, TexelFormat::Unorm8),
        VolumeLayout::new((17, 9, 5), 3, TexelFormat::Float32),
        VolumeLayout::new((64, 64, 1), 1, TexelFormat::Unorm16),
    ];
    for layout in &layouts {
        let slice = |s: &Slab| {
            let (w, h, _) = layout.level_dims(s.level);
            w as usize * h as usize * layout.texel_bytes(s.texture)
        };
        for (budget, slab) in [(1, 1), (5000, 3000), (12_345, u64::MAX), (u64::MAX, 4096)] {
            let shares = shares(layout, budget, slab);
            let mut next = (0, 0, 0);
            for share in &shares {
                let bytes: usize = share.iter().map(|s| s.bytes.len()).sum();
                assert!(!share.is_empty());
                assert!(
                    bytes as u64 <= budget || share.len() == 1,
                    "{bytes} of {budget}"
                );
                for s in share {
                    assert!(s.bytes.len() as u64 <= slab || s.depth == 1);
                    assert_eq!(s.bytes.len(), s.depth as usize * slice(s));
                    assert_eq!(s.bytes.start, s.z as usize * slice(s));
                    assert_eq!((s.texture, s.level, s.z), next, "{layout:?}");
                    next = (s.texture, s.level, s.z + s.depth);
                    if next.2 == layout.level_dims(s.level).2 {
                        next = if s.level + 1 < layout.levels {
                            (s.texture, s.level + 1, 0)
                        } else {
                            (s.texture + 1, 0, 0)
                        };
                    }
                }
            }
            assert_eq!(next, (layout.textures.len(), 0, 0), "all of it");
            let written: usize = shares.iter().flatten().map(|s| s.bytes.len()).sum();
            assert_eq!(written, layout.total_bytes());
        }
    }
}

/// All of it in one share, given no budget: the whole upload a backend makes
/// in one call.
#[test]
fn an_upload_with_no_budget_is_one_share() {
    let layout = VolumeLayout::new((40, 36, 32), 6, TexelFormat::Unorm8);
    assert_eq!(shares(&layout, u64::MAX, 4096).len(), 1);
    assert!(
        UploadCursor::default().slabs(&layout, 0, 1).count() == 1,
        "a slice at least"
    );
}
