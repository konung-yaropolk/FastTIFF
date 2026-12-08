//! The viewer's decode on fast-tiff-lib's [`Frame`], checked against the
//! decode it replaced, sample for sample.
//!
//! That decode — `decode_channel`, `decode_jobs_borrowed` and its owned, row,
//! region and stepped siblings in `prefetch.rs`, and the auto-contrast scans in
//! `channels.rs`, as they were at 3492148 — ran here beside the new one until
//! the library's old readers, which it called, went in item 25e. What stays of
//! it is [`DIGESTS`]: per file (every fixture, fuzz seed and fuzz regression,
//! and a synthetic matrix of depths, sample counts, interleavings, strip
//! layouts and codecs), a digest of what it gave for every job list a view can
//! send — each texture format, one plane or a batch of an RGB frame's planes in
//! any order, several IFDs at once, a plane past the last — whole and cropped
//! to rows, to a region and to sampled strips: equal samples in the same
//! texture format, the same coverage, and an error where it failed. The new
//! decode is held to those, through [`decode_jobs`] into fresh buffers and
//! again into buffers left dirty, of every type and the wrong length, by
//! earlier reads, which must agree. [`CONTRASTS`] does the same for the
//! auto-contrast scans: the plane chosen, the range and the map.
//!
//! [`BORROWS`] holds which answers the new decode hands over as the file's own
//! bytes, taken when every one the old decode borrowed was checked to be among
//! them: a copy where there was a borrow is a regression of its own, which the
//! samples alone would not show.
//!
//! Two differences were by design, and the digests hold the answer derived
//! from the old one rather than the old one:
//!
//! - An 8-bit channel of a frame of several samples not shown as RGB (a
//!   grey-and-alpha frame, say) was the whole frame's bytes, every sample of
//!   every pixel, uploaded into a texture one sample per pixel — the first
//!   third of the picture, three times over, for a three-sample frame. Every
//!   other depth showed the first sample, and so does 8-bit now: the old
//!   answer's first sample of each pixel.
//! - A plane past the last is an error, as it already was for the planes of
//!   an RGB frame read together; a channel read on its own was clamped to the
//!   last plane, and so showed another channel's pixels as its own.
//!
//! The case lists must not change: a digest is only as good as the code it
//! was taken from.

use crate::prefetch::{decode_jobs, ChannelBufs, ChannelJob, Decoded, ReadScratch, Samples};
use fast_tiff_lib::{
    Compression, Coverage, Crop, SampleType, TiffStack, TiffWriter, WriterOptions,
};
use scivis_render::ChannelKind;
use std::path::{Path, PathBuf};

// ------------------------------------------------------------------ files

fn lib_dir(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../fast-tiff-lib")
        .join(sub)
}

/// Every file in `dir` that opens, by name.
fn files_in(dir: &Path) -> Vec<(String, TiffStack)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "tif" || x == "tiff"))
        .collect();
    paths.sort();
    paths
        .into_iter()
        .filter_map(|p| {
            let name = format!(
                "{}/{}",
                dir.file_name()?.to_string_lossy(),
                p.file_name()?.to_string_lossy()
            );
            let stack = TiffStack::from_bytes(std::fs::read(&p).ok()?).ok()?;
            Some((name, stack))
        })
        .collect()
}

/// A two-frame stack written by this crate's writer.
fn written(
    st: SampleType,
    spp: u16,
    planar: bool,
    compression: Compression,
    predictor: bool,
    rows_per_strip: u32,
) -> TiffStack {
    let (w, h) = (13u32, 10u32);
    let opts = WriterOptions::new(w, h, st)
        .samples_per_pixel(spp)
        .planar(planar)
        .compression(compression)
        .predictor(predictor)
        .rows_per_strip(rows_per_strip);
    let mut wr = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    let n = (w * h) as usize * spp as usize * st.bytes();
    for f in 0..2u8 {
        // Every byte varies, so a sample read from the wrong place, the
        // wrong plane or in the wrong order shows.
        let bytes: Vec<u8> = (0..n)
            .map(|i| (i as u8).wrapping_mul(37).wrapping_add(f * 101) ^ (i >> 8) as u8)
            .map(|b| if st == SampleType::F32 { b & 0x3f } else { b })
            .collect();
        wr.write_frame_bytes(&bytes).unwrap();
    }
    TiffStack::from_bytes(wr.finish().unwrap().into_inner()).unwrap()
}

/// The synthetic matrix: depths and signs, one sample or several (chunky and
/// planar), one strip or several, uncompressed, LZW, and LZW with the
/// predictor.
fn synthetic() -> Vec<(String, TiffStack)> {
    let mut out = Vec::new();
    let types = [
        SampleType::U8,
        SampleType::U16,
        SampleType::I16,
        SampleType::U32,
        SampleType::F32,
    ];
    let layouts: [(u16, bool); 5] = [(1, false), (2, false), (3, false), (3, true), (4, true)];
    let codecs = [
        (Compression::None, false),
        (Compression::Lzw, false),
        (Compression::Lzw, true),
    ];
    for st in types {
        for (spp, planar) in layouts {
            for (compression, predictor) in codecs {
                for rps in [10, 3] {
                    let name = format!(
                        "synthetic/{st:?} spp{spp}{} {compression:?}{} rps{rps}",
                        if planar { " planar" } else { "" },
                        if predictor { "+pred" } else { "" }
                    );
                    out.push((name, written(st, spp, planar, compression, predictor, rps)));
                }
            }
        }
    }
    out
}

fn every_file() -> Vec<(String, TiffStack)> {
    let mut all = files_in(&lib_dir("tests/fixtures"));
    all.extend(files_in(&lib_dir("tests/fuzz-regressions")));
    all.extend(files_in(&lib_dir("fuzz/seeds")));
    all.extend(synthetic());
    all
}

// ------------------------------------------------------------------ cases

fn job(
    tiff: &TiffStack,
    channel: usize,
    ifd: usize,
    plane: usize,
    kind: ChannelKind,
    rgb: bool,
) -> ChannelJob {
    let (width, height) = tiff.frames.first().map_or((0, 0), |f| (f.width, f.height));
    ChannelJob {
        channel,
        ifd_idx: ifd,
        plane,
        kind,
        rgb,
        width,
        height,
    }
}

/// Every job list a view could send for `tiff`, and a few it could not
/// (a plane past the last, an IFD past the end), in a fixed order.
fn job_lists(tiff: &TiffStack) -> Vec<Vec<ChannelJob>> {
    use ChannelKind::{Float, Int16, Int8};
    let mut lists = Vec::new();
    // The first two IFDs: a stack's frames share a layout, and the job lists
    // over several IFDs below reach the second.
    let ifds = tiff.frames.len().min(2);
    for ifd in 0..ifds {
        let spp = (tiff.frames[ifd].samples_per_pixel as usize).max(1);
        for kind in [Int8, Int16, Float] {
            for rgb in [false, true] {
                for plane in 0..=spp.min(4) {
                    lists.push(vec![job(tiff, plane, ifd, plane, kind, rgb)]);
                }
            }
        }
        for kind in [Int8, Int16] {
            let all: Vec<usize> = (0..spp.min(6)).collect();
            let mut sets: Vec<Vec<usize>> = vec![all.clone()];
            if spp >= 3 {
                sets.push(vec![0, 2]);
                sets.push(vec![2, 1]);
                sets.push(vec![1, 2]);
            }
            if spp >= 2 {
                sets.push(vec![1, 0]);
                sets.push(vec![spp - 1, 0]);
            }
            sets.push(vec![0, spp]);
            for set in sets {
                lists.push(
                    set.iter()
                        .map(|&p| job(tiff, p, ifd, p, kind, true))
                        .collect(),
                );
                // The same planes on other display channels.
                lists.push(
                    set.iter()
                        .map(|&p| job(tiff, 7 - p.min(7), ifd, p, kind, true))
                        .collect(),
                );
            }
        }
    }
    // Several IFDs, one channel each, as a multi-channel stack sends them.
    if tiff.frames.len() >= 2 {
        for kind in [Int8, Int16, Float] {
            lists.push(vec![
                job(tiff, 0, 0, 0, kind, false),
                job(tiff, 1, 1, 0, kind, false),
            ]);
        }
        lists.push(vec![
            job(tiff, 0, 1, 0, Int16, false),
            job(tiff, 1, 0, 0, Float, false),
            job(tiff, 2, 0, 0, Int8, false),
        ]);
    }
    lists.push(vec![job(tiff, 0, tiff.frames.len(), 0, Int16, false)]);
    lists
}

/// The crops a view asks for: none, a band of rows, a region, and strips
/// sampled at two steps.
fn crops(tiff: &TiffStack) -> Vec<Option<Crop>> {
    let (w, h) = tiff.frames.first().map_or((1, 1), |f| (f.width, f.height));
    vec![
        None,
        Some(Crop::Rows(h / 3..(h / 3 + 2).min(h))),
        Some(Crop::Region {
            cols: w / 4..(w / 2 + 1).min(w),
            rows: 1.min(h)..h.saturating_sub(1).max(1),
        }),
        Some(Crop::Sampled {
            rows: 0..h,
            step: 2,
        }),
        Some(Crop::Sampled {
            rows: 1.min(h)..h,
            step: 3,
        }),
    ]
}

// ------------------------------------------------------------- comparison

/// One channel's samples, as bytes, with their texture format.
#[derive(Clone, PartialEq, Debug)]
enum Got {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<u32>),
}

impl Got {
    fn of(s: Samples<'_>) -> Self {
        match s {
            Samples::U8(v) => Got::U8(v.to_vec()),
            Samples::U16(v) => Got::U16(v.to_vec()),
            Samples::F32(v) => Got::F32(v.iter().map(|x| x.to_bits()).collect()),
        }
    }

    fn bytes(&self) -> (u8, &[u8]) {
        match self {
            Got::U8(v) => (1, v),
            Got::U16(v) => (2, bytemuck::cast_slice(v)),
            Got::F32(v) => (4, bytemuck::cast_slice(v)),
        }
    }
}

/// What a decode came to: an error, or each job's samples, whether each was
/// borrowed from the file, and the coverage numbers a caller indexes against.
#[derive(Debug)]
enum Outcome {
    Failed,
    Read {
        planes: Vec<Got>,
        borrowed: Vec<bool>,
        cover: Vec<u32>,
    },
}

impl Outcome {
    /// Everything but the borrows, which [`BORROWS`] holds.
    fn same(&self, other: &Outcome) -> bool {
        match (self, other) {
            (Outcome::Failed, Outcome::Failed) => true,
            (
                Outcome::Read { planes, cover, .. },
                Outcome::Read {
                    planes: p2,
                    cover: c2,
                    ..
                },
            ) => planes == p2 && cover == c2,
            _ => false,
        }
    }

    fn digest(&self, h: &mut Fnv) {
        match self {
            Outcome::Failed => h.byte(0),
            Outcome::Read { planes, cover, .. } => {
                h.byte(1);
                for &c in cover {
                    h.bytes(&c.to_le_bytes());
                }
                for p in planes {
                    let (tag, bytes) = p.bytes();
                    h.byte(tag);
                    h.bytes(&(bytes.len() as u64).to_le_bytes());
                    h.bytes(bytes);
                }
            }
        }
    }
}

impl Outcome {
    /// Which answers are the file's own bytes, rather than a copy.
    fn digest_borrows(&self, h: &mut Fnv) {
        match self {
            Outcome::Failed => h.byte(0),
            Outcome::Read { borrowed, .. } => {
                h.byte(1);
                for &b in borrowed {
                    h.byte(b as u8);
                }
            }
        }
    }
}

/// 64-bit FNV-1a.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn byte(&mut self, b: u8) {
        self.0 = (self.0 ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    fn bytes(&mut self, bs: &[u8]) {
        for &b in bs {
            self.byte(b);
        }
    }
}

fn rows_cover(r: &std::ops::Range<u32>) -> Vec<u32> {
    vec![r.start, r.end]
}

/// The decode of `jobs` into `bufs`, with `scratch`, cropped as `crop` says,
/// in the old decode's terms.
fn new_decode(
    tiff: &TiffStack,
    jobs: &[ChannelJob],
    crop: &Option<Crop>,
    bufs: &mut ChannelBufs,
    scratch: &mut ReadScratch,
) -> Outcome {
    let Ok(planes) = decode_jobs(tiff, jobs, crop.as_ref(), bufs, scratch) else {
        return Outcome::Failed;
    };
    let cover = match (crop, &planes.coverage) {
        (None, None) => Vec::new(),
        (Some(Crop::Rows(_)), Some(c)) => rows_cover(&c.rows),
        (Some(Crop::Region { .. }), Some(c)) => {
            vec![c.cols.start, c.cols.end, c.rows.start, c.rows.end]
        }
        (
            Some(Crop::Sampled { .. }),
            Some(Coverage {
                first_row,
                rows_per_piece,
                pieces,
                step,
                ..
            }),
        ) => vec![*first_row, *rows_per_piece, *pieces, *step, planes.height],
        (crop, cover) => panic!("a {crop:?} read came back covering {cover:?}"),
    };
    Outcome::Read {
        planes: planes.views(bufs).map(Got::of).collect(),
        borrowed: (0..jobs.len()).map(|i| planes.is_file(i)).collect(),
        cover,
    }
}

/// Fill every channel's buffer with junk of some type and length: what an
/// earlier read of another file, another layout or another crop leaves.
fn dirty(bufs: &mut ChannelBufs, seed: usize) {
    for c in 0..8 {
        let n = 17 + (seed * 7 + c * 13) % 300;
        let junk = match (seed + c) % 3 {
            0 => Decoded::U8(vec![0xA5; n]),
            1 => Decoded::U16(vec![0xA5A5; n]),
            _ => Decoded::F32(vec![f32::from_bits(0x7fc0_dead); n]),
        };
        bufs.put(c, junk);
    }
}

/// Per file, what the old decode gave for every case: see the module docs.
/// Printed by `FASTTIFF_PRINT_DIGESTS=1 cargo test -p fast-tiff-viewer
/// decode_oracle -- --nocapture`.
///
/// The `tff_f16_*` and `tff_f64_*` rows came later, at B1, from B1's tree.
/// The doubles' rows are what the tree before B1 gave too; the half floats'
/// differ from it only where that tree's library refused them — the float
/// texture of each, which reads the file's values, and any read of the
/// 16-bit floating-point-predictor file.
const DIGESTS: &[(&str, u64)] = &[
    ("fixtures/ij_u16_spp1_p6_hyperstack.tif", 0x68707d3deae8a86b),
    ("fixtures/pil_u16_spp1_p1_lzw.tif", 0x88bb5ae56148f9f1),
    ("fixtures/pil_u8_spp1_p1_lzw.tif", 0x66cce5e5f2efb0f3),
    ("fixtures/pil_u8_spp1_p1_pb.tif", 0x66cce5e5f2efb0f3),
    ("fixtures/pil_u8_spp3_p1_zip.tif", 0x5713995c2549ebf0),
    ("fixtures/pil_u8_spp4_p1_cmyk-lzw.tif", 0xe2e797c7e9029951),
    ("fixtures/tff_f16_spp1_p2_none-be.tif", 0x2673a7d7fab9b7ed),
    ("fixtures/tff_f16_spp1_p2_none-le.tif", 0xbc0dd69391f7026d),
    ("fixtures/tff_f16_spp1_p2_zip-pred3.tif", 0xbc0dd69391f7026d),
    (
        "fixtures/tff_f32_spp1_p1_tiled-zip-pred3.tif",
        0xd1127bf582974e41,
    ),
    ("fixtures/tff_f32_spp1_p2_lzw-pred3.tif", 0x8f94881d8ffabb12),
    ("fixtures/tff_f32_spp1_p2_none-le.tif", 0x8f94881d8ffabb12),
    (
        "fixtures/tff_f32_spp1_p2_zip-pred3-be.tif",
        0xd2845ae284f099b8,
    ),
    ("fixtures/tff_f32_spp1_p2_zip-pred3.tif", 0x8f94881d8ffabb12),
    ("fixtures/tff_f64_spp1_p2_none-le.tif", 0x7988e91d17e323a7),
    (
        "fixtures/tff_f64_spp1_p2_zip-pred3-be.tif",
        0x2f4fb379cf93fdd1,
    ),
    ("fixtures/tff_i16_spp1_p2_lzw-pred2.tif", 0x4ca328e94d7471d0),
    ("fixtures/tff_i16_spp1_p2_none-be.tif", 0xeece60d1c021e24c),
    ("fixtures/tff_i16_spp1_p2_none-le.tif", 0x4ca328e94d7471d0),
    ("fixtures/tff_i32_spp1_p2_none-le.tif", 0xfa4aea51c25a00ef),
    ("fixtures/tff_i8_spp1_p2_none-le.tif", 0x52ac9c800e42347d),
    ("fixtures/tff_u16_spp1_p1_tiled.tif", 0x7d7d54e7057a19e0),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-be.tif",
        0xc50e4717294705bb,
    ),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-rps4.tif",
        0xb6c12e11210d6ffd,
    ),
    ("fixtures/tff_u16_spp1_p2_lzw-rps4.tif", 0xb6c12e11210d6ffd),
    ("fixtures/tff_u16_spp1_p2_none-be.tif", 0xc50e4717294705bb),
    ("fixtures/tff_u16_spp1_p2_none-le.tif", 0x68707d3deae8a86b),
    ("fixtures/tff_u16_spp1_p2_pb-rps4.tif", 0xb6c12e11210d6ffd),
    ("fixtures/tff_u16_spp1_p2_zip-pred2.tif", 0x68707d3deae8a86b),
    ("fixtures/tff_u16_spp1_p2_zip-rps4.tif", 0xb6c12e11210d6ffd),
    ("fixtures/tff_u16_spp3_p2_zip-pred2.tif", 0xec6078e1b2cad8f8),
    (
        "fixtures/tff_u16_spp4_p1_cmyk-zip-pred2.tif",
        0xedd20e8e6f3a6217,
    ),
    ("fixtures/tff_u16_spp4_p1_cmyk.tif", 0xedd20e8e6f3a6217),
    ("fixtures/tff_u32_spp1_p2_none-le.tif", 0x7554a8c7cdcc608d),
    ("fixtures/tff_u32_spp1_p2_zip-pred2.tif", 0x7554a8c7cdcc608d),
    ("fixtures/tff_u8_spp1_p2_none-le.tif", 0xcb9f6d0f8d1ad2aa),
    ("fixtures/tff_u8_spp1_p2_zip-pred2.tif", 0xcb9f6d0f8d1ad2aa),
    (
        "fixtures/tff_u8_spp3_p1_tiled-lzw-pred2.tif",
        0x96aed77af220fc29,
    ),
    ("fixtures/tff_u8_spp3_p2_lzw-pred2.tif", 0x5f77ea311bc00d50),
    ("fixtures/tff_u8_spp3_p2_none.tif", 0x5f77ea311bc00d50),
    ("fixtures/tff_u8_spp4_p1_cmyk-lzw.tif", 0xe2e797c7e9029951),
    ("fixtures/tff_u8_spp4_p1_cmyk.tif", 0xe2e797c7e9029951),
    (
        "fixtures/tff_u8_spp4_p2_cmyk-planar.tif",
        0x6550a691cefeecad,
    ),
    ("fixtures/tld_u16_spp1_p1_grid-lzw.tif", 0x78a9e2688535a025),
    ("fixtures/tld_u16_spp1_p1_grid.tif", 0x78a9e2688535a025),
    (
        "fixtures/tld_u8_spp3_p1_grid-planar.tif",
        0x195f3f4db6974836,
    ),
    ("fixtures/tld_u8_spp3_p1_grid-pred2.tif", 0x39de3cb850c6f306),
    (
        "fuzz-regressions/overflow-crop-rows-height-u32max.tif",
        0xff0377e1732b483f,
    ),
    (
        "fuzz-regressions/overflow-strip-band-h4g-rps2g.tif",
        0xff0377e1732b483f,
    ),
    (
        "fuzz-regressions/overflow-tiled-crop-h4g-tile2g.tif",
        0xff0377e1732b483f,
    ),
    (
        "fuzz-regressions/overflow-w2g-h2g-spp4.tif",
        0xaeaa33db06881a27,
    ),
    ("fuzz-regressions/slow-tall-tile.tif", 0xb0524d62fe0f1e45),
    ("fuzz-regressions/slow-tile-grid.tif", 0x9d983d98a33e25bf),
    ("seeds/bigtiff.tif", 0x74122662855bc4f1),
    ("seeds/cmyk16_lzw.tif", 0x3486f37e0a990479),
    ("seeds/cmyk_chunky.tif", 0x8202adf5209d13d5),
    ("seeds/cmyk_planar.tif", 0x678f4eecb5f4d771),
    ("seeds/float32.tif", 0x298d90e061040315),
    ("seeds/float32_zlib_pred.tif", 0x298d90e061040315),
    ("seeds/gray16.tif", 0x74122662855bc4f1),
    ("seeds/gray16_be.tif", 0x538f2431b6fd9e21),
    ("seeds/gray16_lzw.tif", 0x74122662855bc4f1),
    ("seeds/gray16_packbits.tif", 0x74122662855bc4f1),
    ("seeds/gray16_strips.tif", 0xaff5f69df32cb4df),
    ("seeds/gray16_zlib.tif", 0x74122662855bc4f1),
    ("seeds/gray16_zlib_pred.tif", 0x74122662855bc4f1),
    ("seeds/gray8.tif", 0xdde0bde661dd2f7c),
    ("seeds/imagej_hyperstack.tif", 0xb605965cdee8596c),
    ("seeds/imagej_lut.tif", 0x74122662855bc4f1),
    ("seeds/ome.tif", 0xb605965cdee8596c),
    ("seeds/palette4.tif", 0x3305f08ac2f3e3fc),
    ("seeds/palette8.tif", 0xdde0bde661dd2f7c),
    ("seeds/regression-oom-huge-width.tif", 0xff0377e1732b483f),
    ("seeds/rgb_chunky.tif", 0x814b063952bb4664),
    ("seeds/rgb_planar.tif", 0x814b063952bb4664),
    ("seeds/stack3.tif", 0x2b53aa428c0ab230),
    ("seeds/tiled16.tif", 0xe2c429d8896375d0),
    ("seeds/tiled16_lzw.tif", 0xe2c429d8896375d0),
    ("seeds/tiled_planar.tif", 0xa0637fef2c711b5c),
    ("seeds/tiled_rgb_pred.tif", 0x4398e62bbb0a66dc),
    ("synthetic/U8 spp1 None rps10", 0xa51220b1a6a2a502),
    ("synthetic/U8 spp1 None rps3", 0x547e100af3b77c11),
    ("synthetic/U8 spp1 Lzw rps10", 0xa51220b1a6a2a502),
    ("synthetic/U8 spp1 Lzw rps3", 0x547e100af3b77c11),
    ("synthetic/U8 spp1 Lzw+pred rps10", 0xa51220b1a6a2a502),
    ("synthetic/U8 spp1 Lzw+pred rps3", 0x547e100af3b77c11),
    ("synthetic/U8 spp2 None rps10", 0xab201740d060917d),
    ("synthetic/U8 spp2 None rps3", 0xe496e8a311526e0d),
    ("synthetic/U8 spp2 Lzw rps10", 0xab201740d060917d),
    ("synthetic/U8 spp2 Lzw rps3", 0xe496e8a311526e0d),
    ("synthetic/U8 spp2 Lzw+pred rps10", 0xab201740d060917d),
    ("synthetic/U8 spp2 Lzw+pred rps3", 0xe496e8a311526e0d),
    ("synthetic/U8 spp3 None rps10", 0x2290f4d306d24ceb),
    ("synthetic/U8 spp3 None rps3", 0x41a5ffb161c884fd),
    ("synthetic/U8 spp3 Lzw rps10", 0x2290f4d306d24ceb),
    ("synthetic/U8 spp3 Lzw rps3", 0x41a5ffb161c884fd),
    ("synthetic/U8 spp3 Lzw+pred rps10", 0x2290f4d306d24ceb),
    ("synthetic/U8 spp3 Lzw+pred rps3", 0x41a5ffb161c884fd),
    ("synthetic/U8 spp3 planar None rps10", 0xb0b21ceb14fb69ae),
    ("synthetic/U8 spp3 planar None rps3", 0x5c20a211ff5aca21),
    ("synthetic/U8 spp3 planar Lzw rps10", 0xb0b21ceb14fb69ae),
    ("synthetic/U8 spp3 planar Lzw rps3", 0x5c20a211ff5aca21),
    (
        "synthetic/U8 spp3 planar Lzw+pred rps10",
        0xb0b21ceb14fb69ae,
    ),
    ("synthetic/U8 spp3 planar Lzw+pred rps3", 0x5c20a211ff5aca21),
    ("synthetic/U8 spp4 planar None rps10", 0x4b0c266b37019ec6),
    ("synthetic/U8 spp4 planar None rps3", 0x69be335d43eb79f5),
    ("synthetic/U8 spp4 planar Lzw rps10", 0x4b0c266b37019ec6),
    ("synthetic/U8 spp4 planar Lzw rps3", 0x69be335d43eb79f5),
    (
        "synthetic/U8 spp4 planar Lzw+pred rps10",
        0x4b0c266b37019ec6,
    ),
    ("synthetic/U8 spp4 planar Lzw+pred rps3", 0x69be335d43eb79f5),
    ("synthetic/U16 spp1 None rps10", 0xbe7aae89d7c205cf),
    ("synthetic/U16 spp1 None rps3", 0x4c253e347f144ef7),
    ("synthetic/U16 spp1 Lzw rps10", 0xbe7aae89d7c205cf),
    ("synthetic/U16 spp1 Lzw rps3", 0x4c253e347f144ef7),
    ("synthetic/U16 spp1 Lzw+pred rps10", 0xbe7aae89d7c205cf),
    ("synthetic/U16 spp1 Lzw+pred rps3", 0x4c253e347f144ef7),
    ("synthetic/U16 spp2 None rps10", 0xc94cbd071aca45d8),
    ("synthetic/U16 spp2 None rps3", 0x85ba09ed6782bbb7),
    ("synthetic/U16 spp2 Lzw rps10", 0xc94cbd071aca45d8),
    ("synthetic/U16 spp2 Lzw rps3", 0x85ba09ed6782bbb7),
    ("synthetic/U16 spp2 Lzw+pred rps10", 0xc94cbd071aca45d8),
    ("synthetic/U16 spp2 Lzw+pred rps3", 0x85ba09ed6782bbb7),
    ("synthetic/U16 spp3 None rps10", 0x36ec752a8d19266f),
    ("synthetic/U16 spp3 None rps3", 0x2a6bf2199f0e446e),
    ("synthetic/U16 spp3 Lzw rps10", 0x36ec752a8d19266f),
    ("synthetic/U16 spp3 Lzw rps3", 0x2a6bf2199f0e446e),
    ("synthetic/U16 spp3 Lzw+pred rps10", 0x36ec752a8d19266f),
    ("synthetic/U16 spp3 Lzw+pred rps3", 0x2a6bf2199f0e446e),
    ("synthetic/U16 spp3 planar None rps10", 0x9e980f903d4a00fb),
    ("synthetic/U16 spp3 planar None rps3", 0x3f88c9ac60537d8f),
    ("synthetic/U16 spp3 planar Lzw rps10", 0x9e980f903d4a00fb),
    ("synthetic/U16 spp3 planar Lzw rps3", 0x3f88c9ac60537d8f),
    (
        "synthetic/U16 spp3 planar Lzw+pred rps10",
        0x9e980f903d4a00fb,
    ),
    (
        "synthetic/U16 spp3 planar Lzw+pred rps3",
        0x3f88c9ac60537d8f,
    ),
    ("synthetic/U16 spp4 planar None rps10", 0x9207f42e6a1dda13),
    ("synthetic/U16 spp4 planar None rps3", 0x683e9c72a511ff97),
    ("synthetic/U16 spp4 planar Lzw rps10", 0x9207f42e6a1dda13),
    ("synthetic/U16 spp4 planar Lzw rps3", 0x683e9c72a511ff97),
    (
        "synthetic/U16 spp4 planar Lzw+pred rps10",
        0x9207f42e6a1dda13,
    ),
    (
        "synthetic/U16 spp4 planar Lzw+pred rps3",
        0x683e9c72a511ff97,
    ),
    ("synthetic/I16 spp1 None rps10", 0x71f13345a28a461e),
    ("synthetic/I16 spp1 None rps3", 0x3f7e9c3d5f7be799),
    ("synthetic/I16 spp1 Lzw rps10", 0x71f13345a28a461e),
    ("synthetic/I16 spp1 Lzw rps3", 0x3f7e9c3d5f7be799),
    ("synthetic/I16 spp1 Lzw+pred rps10", 0x71f13345a28a461e),
    ("synthetic/I16 spp1 Lzw+pred rps3", 0x3f7e9c3d5f7be799),
    ("synthetic/I16 spp2 None rps10", 0xcec24225aa32f5cc),
    ("synthetic/I16 spp2 None rps3", 0xbc84564928ba73c9),
    ("synthetic/I16 spp2 Lzw rps10", 0xcec24225aa32f5cc),
    ("synthetic/I16 spp2 Lzw rps3", 0xbc84564928ba73c9),
    ("synthetic/I16 spp2 Lzw+pred rps10", 0xcec24225aa32f5cc),
    ("synthetic/I16 spp2 Lzw+pred rps3", 0xbc84564928ba73c9),
    ("synthetic/I16 spp3 None rps10", 0xd6cf70c6afac94d2),
    ("synthetic/I16 spp3 None rps3", 0x70dc61173050f656),
    ("synthetic/I16 spp3 Lzw rps10", 0xd6cf70c6afac94d2),
    ("synthetic/I16 spp3 Lzw rps3", 0x70dc61173050f656),
    ("synthetic/I16 spp3 Lzw+pred rps10", 0xd6cf70c6afac94d2),
    ("synthetic/I16 spp3 Lzw+pred rps3", 0x70dc61173050f656),
    ("synthetic/I16 spp3 planar None rps10", 0xa356c461480a8072),
    ("synthetic/I16 spp3 planar None rps3", 0xd2b3f8639e227761),
    ("synthetic/I16 spp3 planar Lzw rps10", 0xa356c461480a8072),
    ("synthetic/I16 spp3 planar Lzw rps3", 0xd2b3f8639e227761),
    (
        "synthetic/I16 spp3 planar Lzw+pred rps10",
        0xa356c461480a8072,
    ),
    (
        "synthetic/I16 spp3 planar Lzw+pred rps3",
        0xd2b3f8639e227761,
    ),
    ("synthetic/I16 spp4 planar None rps10", 0xcc4555641df36b96),
    ("synthetic/I16 spp4 planar None rps3", 0x0814d238a5fd5be1),
    ("synthetic/I16 spp4 planar Lzw rps10", 0xcc4555641df36b96),
    ("synthetic/I16 spp4 planar Lzw rps3", 0x0814d238a5fd5be1),
    (
        "synthetic/I16 spp4 planar Lzw+pred rps10",
        0xcc4555641df36b96,
    ),
    (
        "synthetic/I16 spp4 planar Lzw+pred rps3",
        0x0814d238a5fd5be1,
    ),
    ("synthetic/U32 spp1 None rps10", 0xacaa523cae91bc5d),
    ("synthetic/U32 spp1 None rps3", 0xf5e15709828e4bce),
    ("synthetic/U32 spp1 Lzw rps10", 0xacaa523cae91bc5d),
    ("synthetic/U32 spp1 Lzw rps3", 0xf5e15709828e4bce),
    ("synthetic/U32 spp1 Lzw+pred rps10", 0xacaa523cae91bc5d),
    ("synthetic/U32 spp1 Lzw+pred rps3", 0xf5e15709828e4bce),
    ("synthetic/U32 spp2 None rps10", 0x2d60a020a3171bbc),
    ("synthetic/U32 spp2 None rps3", 0x0b78fa62e9963b91),
    ("synthetic/U32 spp2 Lzw rps10", 0x2d60a020a3171bbc),
    ("synthetic/U32 spp2 Lzw rps3", 0x0b78fa62e9963b91),
    ("synthetic/U32 spp2 Lzw+pred rps10", 0x2d60a020a3171bbc),
    ("synthetic/U32 spp2 Lzw+pred rps3", 0x0b78fa62e9963b91),
    ("synthetic/U32 spp3 None rps10", 0xd3b0b71861325d02),
    ("synthetic/U32 spp3 None rps3", 0x17895d318e8fc079),
    ("synthetic/U32 spp3 Lzw rps10", 0xd3b0b71861325d02),
    ("synthetic/U32 spp3 Lzw rps3", 0x17895d318e8fc079),
    ("synthetic/U32 spp3 Lzw+pred rps10", 0xd3b0b71861325d02),
    ("synthetic/U32 spp3 Lzw+pred rps3", 0x17895d318e8fc079),
    ("synthetic/U32 spp3 planar None rps10", 0x2d8ba0f6880d4551),
    ("synthetic/U32 spp3 planar None rps3", 0xc43ba7278e77a0b2),
    ("synthetic/U32 spp3 planar Lzw rps10", 0x2d8ba0f6880d4551),
    ("synthetic/U32 spp3 planar Lzw rps3", 0xc43ba7278e77a0b2),
    (
        "synthetic/U32 spp3 planar Lzw+pred rps10",
        0x2d8ba0f6880d4551,
    ),
    (
        "synthetic/U32 spp3 planar Lzw+pred rps3",
        0xc43ba7278e77a0b2,
    ),
    ("synthetic/U32 spp4 planar None rps10", 0x06ffb78fe8377d14),
    ("synthetic/U32 spp4 planar None rps3", 0x47a8220e2abac582),
    ("synthetic/U32 spp4 planar Lzw rps10", 0x06ffb78fe8377d14),
    ("synthetic/U32 spp4 planar Lzw rps3", 0x47a8220e2abac582),
    (
        "synthetic/U32 spp4 planar Lzw+pred rps10",
        0x06ffb78fe8377d14,
    ),
    (
        "synthetic/U32 spp4 planar Lzw+pred rps3",
        0x47a8220e2abac582,
    ),
    ("synthetic/F32 spp1 None rps10", 0xcd23fe2223b9fd9d),
    ("synthetic/F32 spp1 None rps3", 0x095d2e268c2e26bf),
    ("synthetic/F32 spp1 Lzw rps10", 0xcd23fe2223b9fd9d),
    ("synthetic/F32 spp1 Lzw rps3", 0x095d2e268c2e26bf),
    ("synthetic/F32 spp1 Lzw+pred rps10", 0xcd23fe2223b9fd9d),
    ("synthetic/F32 spp1 Lzw+pred rps3", 0x095d2e268c2e26bf),
    ("synthetic/F32 spp2 None rps10", 0xdd275221b7f53f85),
    ("synthetic/F32 spp2 None rps3", 0xfbc70cd7a7703ce3),
    ("synthetic/F32 spp2 Lzw rps10", 0xdd275221b7f53f85),
    ("synthetic/F32 spp2 Lzw rps3", 0xfbc70cd7a7703ce3),
    ("synthetic/F32 spp2 Lzw+pred rps10", 0xdd275221b7f53f85),
    ("synthetic/F32 spp2 Lzw+pred rps3", 0xfbc70cd7a7703ce3),
    ("synthetic/F32 spp3 None rps10", 0x2f5233b0f65d2a35),
    ("synthetic/F32 spp3 None rps3", 0x4cc737ec0f607af2),
    ("synthetic/F32 spp3 Lzw rps10", 0x2f5233b0f65d2a35),
    ("synthetic/F32 spp3 Lzw rps3", 0x4cc737ec0f607af2),
    ("synthetic/F32 spp3 Lzw+pred rps10", 0x2f5233b0f65d2a35),
    ("synthetic/F32 spp3 Lzw+pred rps3", 0x4cc737ec0f607af2),
    ("synthetic/F32 spp3 planar None rps10", 0xc274929e7c133c69),
    ("synthetic/F32 spp3 planar None rps3", 0x29e36c0d935c0c32),
    ("synthetic/F32 spp3 planar Lzw rps10", 0xc274929e7c133c69),
    ("synthetic/F32 spp3 planar Lzw rps3", 0x29e36c0d935c0c32),
    (
        "synthetic/F32 spp3 planar Lzw+pred rps10",
        0xc274929e7c133c69,
    ),
    (
        "synthetic/F32 spp3 planar Lzw+pred rps3",
        0x29e36c0d935c0c32,
    ),
    ("synthetic/F32 spp4 planar None rps10", 0xa9be0a48f79a3716),
    ("synthetic/F32 spp4 planar None rps3", 0x4bbfe86be5cb7c7d),
    ("synthetic/F32 spp4 planar Lzw rps10", 0xa9be0a48f79a3716),
    ("synthetic/F32 spp4 planar Lzw rps3", 0x4bbfe86be5cb7c7d),
    (
        "synthetic/F32 spp4 planar Lzw+pred rps10",
        0xa9be0a48f79a3716,
    ),
    (
        "synthetic/F32 spp4 planar Lzw+pred rps3",
        0x4bbfe86be5cb7c7d,
    ),
];

/// Every case of one file: the decode into fresh buffers, and into `warm`, a
/// set left dirty by the cases before, which must agree. Returns the digest of
/// the answers, the digest of which of them are the file's own bytes, and how
/// many cases there were.
fn check_file(
    name: &str,
    tiff: &TiffStack,
    warm: &mut (ChannelBufs, ReadScratch),
) -> (u64, u64, usize) {
    let mut h = Fnv::new();
    let mut b = Fnv::new();
    let mut cases = 0;
    for (l, jobs) in job_lists(tiff).iter().enumerate() {
        for crop in crops(tiff) {
            let fresh = new_decode(
                tiff,
                jobs,
                &crop,
                &mut ChannelBufs::default(),
                &mut ReadScratch::default(),
            );
            dirty(&mut warm.0, l * 5 + cases);
            let again = new_decode(tiff, jobs, &crop, &mut warm.0, &mut warm.1);
            if !fresh.same(&again) {
                let jobs: Vec<_> = jobs
                    .iter()
                    .map(|j| (j.channel, j.ifd_idx, j.plane, j.kind, j.rgb))
                    .collect();
                panic!(
                    "{name}: list {l} {jobs:?}, crop {crop:?}, into dirty buffers\n \
                     fresh {fresh:?}\n dirty {again:?}"
                );
            }
            fresh.digest(&mut h);
            fresh.digest_borrows(&mut b);
            cases += 1;
        }
    }
    (h.0, b.0, cases)
}

/// `name`'s entry in `table`, if it has one.
fn stored(table: &[(&str, u64)], name: &str) -> Option<u64> {
    table.iter().find(|(n, _)| *n == name).map(|&(_, d)| d)
}

/// What `FASTTIFF_PRINT_DIGESTS` prints: `rows` as the source of a `const`
/// named `name`.
fn print_table(name: &str, rows: impl Iterator<Item = (String, u64)>) {
    let rows: Vec<String> = rows
        .map(|(file, digest)| format!("    ({file:?}, {digest:#018x}),"))
        .collect();
    println!("const {name}: &[(&str, u64)] = &[\n{}\n];", rows.join("\n"));
}

/// Every stored entry of `table` was checked, not only those of the files
/// that opened: these are the oracle, and a file that stopped opening (which
/// `files_in` passes over) must not quietly take its answer out of the
/// comparison.
fn all_checked(table: &[(&str, u64)], checked: &[String], what: &str) {
    let unchecked: Vec<&str> = table
        .iter()
        .map(|&(name, _)| name)
        .filter(|name| !checked.iter().any(|n| n == name))
        .collect();
    assert!(
        unchecked.is_empty(),
        "stored {what} no file was checked against (missing, or no longer opening): \
         {unchecked:?}"
    );
}

#[test]
fn the_viewer_decode_equals_the_one_it_replaced() {
    let files = every_file();
    assert!(
        files.len() > 100,
        "only {} files: the fixtures are missing",
        files.len()
    );
    // Split across threads: a debug build's LZW makes the run seconds long
    // on one. Each keeps one warm, dirty set for all its files, as a view
    // keeps one for every frame.
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    let chunk = files.len().div_ceil(threads);
    let results: Vec<(String, u64, u64, usize)> = std::thread::scope(|s| {
        let handles: Vec<_> = files
            .chunks(chunk)
            .map(|part| {
                s.spawn(move || {
                    let mut warm = (ChannelBufs::default(), ReadScratch::default());
                    part.iter()
                        .map(|(name, tiff)| {
                            let (digest, borrows, cases) = check_file(name, tiff, &mut warm);
                            (name.clone(), digest, borrows, cases)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    if std::env::var_os("FASTTIFF_PRINT_DIGESTS").is_some() {
        print_table("DIGESTS", results.iter().map(|r| (r.0.clone(), r.1)));
        print_table("BORROWS", results.iter().map(|r| (r.0.clone(), r.2)));
    }
    for (name, digest, borrows, _) in &results {
        assert_eq!(
            stored(DIGESTS, name),
            Some(*digest),
            "{name}: not what the old decode gave"
        );
        assert_eq!(
            stored(BORROWS, name),
            Some(*borrows),
            "{name}: the file's own bytes are not handed over where they were"
        );
    }
    let names: Vec<String> = results.iter().map(|r| r.0.clone()).collect();
    all_checked(DIGESTS, &names, "answers");
    all_checked(BORROWS, &names, "borrows");
    let cases: usize = results.iter().map(|r| r.3).sum();
    assert!(cases > 80_000, "only {cases} cases");
}

/// The auto-contrast scans an open runs: the same plane chosen, the same
/// range and the same map, for every channel stride.
#[test]
fn the_contrast_scans_equal_the_ones_they_replaced() {
    let mut results = Vec::new();
    for (name, tiff) in every_file() {
        let mut h = Fnv::new();
        let n = tiff.frames.len();
        for step in 1..=3usize {
            for channel in 0..step.min(n) {
                let new = crate::channels::channel_minmax(&tiff, channel, step);
                h.bytes(format!("{new:?}").as_bytes());
                let new = crate::channels::channel_float_minmax(&tiff, channel, step);
                h.bytes(format!("{new:?}").as_bytes());
            }
        }
        results.push((name, h.0));
    }
    if std::env::var_os("FASTTIFF_PRINT_DIGESTS").is_some() {
        print_table("CONTRASTS", results.iter().cloned());
    }
    for (name, digest) in &results {
        assert_eq!(
            stored(CONTRASTS, name),
            Some(*digest),
            "{name}: not the contrast the old scans found"
        );
    }
    let names: Vec<String> = results.iter().map(|r| r.0.clone()).collect();
    all_checked(CONTRASTS, &names, "contrasts");
}

/// Per file, which of the new decode's answers were the file's own bytes,
/// case by case, taken where every one the old decode borrowed was checked
/// to be among them: see the module docs. Printed with [`DIGESTS`]. The
/// half-float and double rows came at B1, as [`DIGESTS`]' did.
const BORROWS: &[(&str, u64)] = &[
    ("fixtures/ij_u16_spp1_p6_hyperstack.tif", 0x261ecce8630adfc1),
    ("fixtures/pil_u16_spp1_p1_lzw.tif", 0xe9b5d4f2946213d4),
    ("fixtures/pil_u8_spp1_p1_lzw.tif", 0xe27361bf4128104d),
    ("fixtures/pil_u8_spp1_p1_pb.tif", 0xe27361bf4128104d),
    ("fixtures/pil_u8_spp3_p1_zip.tif", 0x90b3465fe730ab89),
    ("fixtures/pil_u8_spp4_p1_cmyk-lzw.tif", 0x10225efbdb233047),
    ("fixtures/tff_f16_spp1_p2_none-be.tif", 0x0c7b9b02c751adc8),
    ("fixtures/tff_f16_spp1_p2_none-le.tif", 0x261ecce8630adfc1),
    ("fixtures/tff_f16_spp1_p2_zip-pred3.tif", 0xb85091f86426c5a7),
    (
        "fixtures/tff_f32_spp1_p1_tiled-zip-pred3.tif",
        0x5a14f6ddf52c9094,
    ),
    ("fixtures/tff_f32_spp1_p2_lzw-pred3.tif", 0xb85091f86426c5a7),
    ("fixtures/tff_f32_spp1_p2_none-le.tif", 0x05f81b1a6eb3d641),
    (
        "fixtures/tff_f32_spp1_p2_zip-pred3-be.tif",
        0xb85091f86426c5a7,
    ),
    ("fixtures/tff_f32_spp1_p2_zip-pred3.tif", 0xb85091f86426c5a7),
    ("fixtures/tff_f64_spp1_p2_none-le.tif", 0x0c7b9b02c751adc8),
    (
        "fixtures/tff_f64_spp1_p2_zip-pred3-be.tif",
        0xb85091f86426c5a7,
    ),
    ("fixtures/tff_i16_spp1_p2_lzw-pred2.tif", 0xb85091f86426c5a7),
    ("fixtures/tff_i16_spp1_p2_none-be.tif", 0x0c7b9b02c751adc8),
    ("fixtures/tff_i16_spp1_p2_none-le.tif", 0x0c7b9b02c751adc8),
    ("fixtures/tff_i32_spp1_p2_none-le.tif", 0x0c7b9b02c751adc8),
    ("fixtures/tff_i8_spp1_p2_none-le.tif", 0xdb205de130976c0e),
    ("fixtures/tff_u16_spp1_p1_tiled.tif", 0x5a14f6ddf52c9094),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-be.tif",
        0xb85091f86426c5a7,
    ),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-rps4.tif",
        0xb85091f86426c5a7,
    ),
    ("fixtures/tff_u16_spp1_p2_lzw-rps4.tif", 0xb85091f86426c5a7),
    ("fixtures/tff_u16_spp1_p2_none-be.tif", 0x0c7b9b02c751adc8),
    ("fixtures/tff_u16_spp1_p2_none-le.tif", 0x261ecce8630adfc1),
    ("fixtures/tff_u16_spp1_p2_pb-rps4.tif", 0xb85091f86426c5a7),
    ("fixtures/tff_u16_spp1_p2_zip-pred2.tif", 0xb85091f86426c5a7),
    ("fixtures/tff_u16_spp1_p2_zip-rps4.tif", 0xb85091f86426c5a7),
    ("fixtures/tff_u16_spp3_p2_zip-pred2.tif", 0x17c14e49e0fe29ab),
    (
        "fixtures/tff_u16_spp4_p1_cmyk-zip-pred2.tif",
        0xadf27dd4a82baf67,
    ),
    ("fixtures/tff_u16_spp4_p1_cmyk.tif", 0xadf27dd4a82baf67),
    ("fixtures/tff_u32_spp1_p2_none-le.tif", 0x0c7b9b02c751adc8),
    ("fixtures/tff_u32_spp1_p2_zip-pred2.tif", 0xb85091f86426c5a7),
    ("fixtures/tff_u8_spp1_p2_none-le.tif", 0xdb205de130976c0e),
    ("fixtures/tff_u8_spp1_p2_zip-pred2.tif", 0x91791d1646067db1),
    (
        "fixtures/tff_u8_spp3_p1_tiled-lzw-pred2.tif",
        0xdd36cdd96ee0b259,
    ),
    ("fixtures/tff_u8_spp3_p2_lzw-pred2.tif", 0xd4cbbce8341c8ad9),
    ("fixtures/tff_u8_spp3_p2_none.tif", 0xd4cbbce8341c8ad9),
    ("fixtures/tff_u8_spp4_p1_cmyk-lzw.tif", 0x10225efbdb233047),
    ("fixtures/tff_u8_spp4_p1_cmyk.tif", 0x10225efbdb233047),
    (
        "fixtures/tff_u8_spp4_p2_cmyk-planar.tif",
        0x588e2f0a13cc52fd,
    ),
    ("fixtures/tld_u16_spp1_p1_grid-lzw.tif", 0x5a14f6ddf52c9094),
    ("fixtures/tld_u16_spp1_p1_grid.tif", 0x5a14f6ddf52c9094),
    (
        "fixtures/tld_u8_spp3_p1_grid-planar.tif",
        0xdd36cdd96ee0b259,
    ),
    ("fixtures/tld_u8_spp3_p1_grid-pred2.tif", 0xdd36cdd96ee0b259),
    (
        "fuzz-regressions/overflow-crop-rows-height-u32max.tif",
        0xff0377e1732b483f,
    ),
    (
        "fuzz-regressions/overflow-strip-band-h4g-rps2g.tif",
        0xff0377e1732b483f,
    ),
    (
        "fuzz-regressions/overflow-tiled-crop-h4g-tile2g.tif",
        0xff0377e1732b483f,
    ),
    (
        "fuzz-regressions/overflow-w2g-h2g-spp4.tif",
        0xaeaa33db06881a27,
    ),
    ("fuzz-regressions/slow-tall-tile.tif", 0xfcb78a8038457959),
    ("fuzz-regressions/slow-tile-grid.tif", 0x9d983d98a33e25bf),
    ("seeds/bigtiff.tif", 0x1237f3933194106b),
    ("seeds/cmyk16_lzw.tif", 0xadf27dd4a82baf67),
    ("seeds/cmyk_chunky.tif", 0x10225efbdb233047),
    ("seeds/cmyk_planar.tif", 0x10225efbdb233047),
    ("seeds/float32.tif", 0xcb691aefae0220e8),
    ("seeds/float32_zlib_pred.tif", 0xe9b5d4f2946213d4),
    ("seeds/gray16.tif", 0x1237f3933194106b),
    ("seeds/gray16_be.tif", 0x1d34bcd561cf1ad0),
    ("seeds/gray16_lzw.tif", 0xe9b5d4f2946213d4),
    ("seeds/gray16_packbits.tif", 0xe9b5d4f2946213d4),
    ("seeds/gray16_strips.tif", 0x48130db566304e47),
    ("seeds/gray16_zlib.tif", 0xe9b5d4f2946213d4),
    ("seeds/gray16_zlib_pred.tif", 0xe9b5d4f2946213d4),
    ("seeds/gray8.tif", 0x2569114b3ca634ec),
    ("seeds/imagej_hyperstack.tif", 0x261ecce8630adfc1),
    ("seeds/imagej_lut.tif", 0x1237f3933194106b),
    ("seeds/ome.tif", 0x261ecce8630adfc1),
    ("seeds/palette4.tif", 0xcd2ea2bdba00c9e4),
    ("seeds/palette8.tif", 0x2569114b3ca634ec),
    ("seeds/regression-oom-huge-width.tif", 0xff0377e1732b483f),
    ("seeds/rgb_chunky.tif", 0x90b3465fe730ab89),
    ("seeds/rgb_planar.tif", 0x9233bb87d86c2400),
    ("seeds/stack3.tif", 0x78d694c1be251781),
    ("seeds/tiled16.tif", 0x5a14f6ddf52c9094),
    ("seeds/tiled16_lzw.tif", 0x5a14f6ddf52c9094),
    ("seeds/tiled_planar.tif", 0xdd36cdd96ee0b259),
    ("seeds/tiled_rgb_pred.tif", 0xdd36cdd96ee0b259),
    ("synthetic/U8 spp1 None rps10", 0xdb205de130976c0e),
    ("synthetic/U8 spp1 None rps3", 0x7c26cb38639507be),
    ("synthetic/U8 spp1 Lzw rps10", 0x91791d1646067db1),
    ("synthetic/U8 spp1 Lzw rps3", 0x91791d1646067db1),
    ("synthetic/U8 spp1 Lzw+pred rps10", 0x91791d1646067db1),
    ("synthetic/U8 spp1 Lzw+pred rps3", 0x91791d1646067db1),
    ("synthetic/U8 spp2 None rps10", 0x086c3cb6336be699),
    ("synthetic/U8 spp2 None rps3", 0x086c3cb6336be699),
    ("synthetic/U8 spp2 Lzw rps10", 0x086c3cb6336be699),
    ("synthetic/U8 spp2 Lzw rps3", 0x086c3cb6336be699),
    ("synthetic/U8 spp2 Lzw+pred rps10", 0x086c3cb6336be699),
    ("synthetic/U8 spp2 Lzw+pred rps3", 0x086c3cb6336be699),
    ("synthetic/U8 spp3 None rps10", 0xd4cbbce8341c8ad9),
    ("synthetic/U8 spp3 None rps3", 0xd4cbbce8341c8ad9),
    ("synthetic/U8 spp3 Lzw rps10", 0xd4cbbce8341c8ad9),
    ("synthetic/U8 spp3 Lzw rps3", 0xd4cbbce8341c8ad9),
    ("synthetic/U8 spp3 Lzw+pred rps10", 0xd4cbbce8341c8ad9),
    ("synthetic/U8 spp3 Lzw+pred rps3", 0xd4cbbce8341c8ad9),
    ("synthetic/U8 spp3 planar None rps10", 0xf11d5db889f6195e),
    ("synthetic/U8 spp3 planar None rps3", 0x782af3345538804e),
    ("synthetic/U8 spp3 planar Lzw rps10", 0xd4cbbce8341c8ad9),
    ("synthetic/U8 spp3 planar Lzw rps3", 0xd4cbbce8341c8ad9),
    (
        "synthetic/U8 spp3 planar Lzw+pred rps10",
        0xd4cbbce8341c8ad9,
    ),
    ("synthetic/U8 spp3 planar Lzw+pred rps3", 0xd4cbbce8341c8ad9),
    ("synthetic/U8 spp4 planar None rps10", 0xd1982f9c7753b39e),
    ("synthetic/U8 spp4 planar None rps3", 0x95eececdd72e9a4e),
    ("synthetic/U8 spp4 planar Lzw rps10", 0x864643fa98cb8cb1),
    ("synthetic/U8 spp4 planar Lzw rps3", 0x864643fa98cb8cb1),
    (
        "synthetic/U8 spp4 planar Lzw+pred rps10",
        0x864643fa98cb8cb1,
    ),
    ("synthetic/U8 spp4 planar Lzw+pred rps3", 0x864643fa98cb8cb1),
    ("synthetic/U16 spp1 None rps10", 0x261ecce8630adfc1),
    ("synthetic/U16 spp1 None rps3", 0x681247118f943209),
    ("synthetic/U16 spp1 Lzw rps10", 0xb85091f86426c5a7),
    ("synthetic/U16 spp1 Lzw rps3", 0xb85091f86426c5a7),
    ("synthetic/U16 spp1 Lzw+pred rps10", 0xb85091f86426c5a7),
    ("synthetic/U16 spp1 Lzw+pred rps3", 0xb85091f86426c5a7),
    ("synthetic/U16 spp2 None rps10", 0x0f0c95bd5f7eb37d),
    ("synthetic/U16 spp2 None rps3", 0x0f0c95bd5f7eb37d),
    ("synthetic/U16 spp2 Lzw rps10", 0x0f0c95bd5f7eb37d),
    ("synthetic/U16 spp2 Lzw rps3", 0x0f0c95bd5f7eb37d),
    ("synthetic/U16 spp2 Lzw+pred rps10", 0x0f0c95bd5f7eb37d),
    ("synthetic/U16 spp2 Lzw+pred rps3", 0x0f0c95bd5f7eb37d),
    ("synthetic/U16 spp3 None rps10", 0x17c14e49e0fe29ab),
    ("synthetic/U16 spp3 None rps3", 0x17c14e49e0fe29ab),
    ("synthetic/U16 spp3 Lzw rps10", 0x17c14e49e0fe29ab),
    ("synthetic/U16 spp3 Lzw rps3", 0x17c14e49e0fe29ab),
    ("synthetic/U16 spp3 Lzw+pred rps10", 0x17c14e49e0fe29ab),
    ("synthetic/U16 spp3 Lzw+pred rps3", 0x17c14e49e0fe29ab),
    ("synthetic/U16 spp3 planar None rps10", 0xca740a6e45409a99),
    ("synthetic/U16 spp3 planar None rps3", 0xc94fd2223f3f13e1),
    ("synthetic/U16 spp3 planar Lzw rps10", 0x17c14e49e0fe29ab),
    ("synthetic/U16 spp3 planar Lzw rps3", 0x17c14e49e0fe29ab),
    (
        "synthetic/U16 spp3 planar Lzw+pred rps10",
        0x17c14e49e0fe29ab,
    ),
    (
        "synthetic/U16 spp3 planar Lzw+pred rps3",
        0x17c14e49e0fe29ab,
    ),
    ("synthetic/U16 spp4 planar None rps10", 0xecee12d0d0d05dc1),
    ("synthetic/U16 spp4 planar None rps3", 0x5bf1a996a6ba5aa9),
    ("synthetic/U16 spp4 planar Lzw rps10", 0x162d90171ba59ce9),
    ("synthetic/U16 spp4 planar Lzw rps3", 0x162d90171ba59ce9),
    (
        "synthetic/U16 spp4 planar Lzw+pred rps10",
        0x162d90171ba59ce9,
    ),
    (
        "synthetic/U16 spp4 planar Lzw+pred rps3",
        0x162d90171ba59ce9,
    ),
    ("synthetic/I16 spp1 None rps10", 0x0c7b9b02c751adc8),
    ("synthetic/I16 spp1 None rps3", 0x9c1c2536d3f919c8),
    ("synthetic/I16 spp1 Lzw rps10", 0xb85091f86426c5a7),
    ("synthetic/I16 spp1 Lzw rps3", 0xb85091f86426c5a7),
    ("synthetic/I16 spp1 Lzw+pred rps10", 0xb85091f86426c5a7),
    ("synthetic/I16 spp1 Lzw+pred rps3", 0xb85091f86426c5a7),
    ("synthetic/I16 spp2 None rps10", 0x0f0c95bd5f7eb37d),
    ("synthetic/I16 spp2 None rps3", 0x0f0c95bd5f7eb37d),
    ("synthetic/I16 spp2 Lzw rps10", 0x0f0c95bd5f7eb37d),
    ("synthetic/I16 spp2 Lzw rps3", 0x0f0c95bd5f7eb37d),
    ("synthetic/I16 spp2 Lzw+pred rps10", 0x0f0c95bd5f7eb37d),
    ("synthetic/I16 spp2 Lzw+pred rps3", 0x0f0c95bd5f7eb37d),
    ("synthetic/I16 spp3 None rps10", 0x17c14e49e0fe29ab),
    ("synthetic/I16 spp3 None rps3", 0x17c14e49e0fe29ab),
    ("synthetic/I16 spp3 Lzw rps10", 0x17c14e49e0fe29ab),
    ("synthetic/I16 spp3 Lzw rps3", 0x17c14e49e0fe29ab),
    ("synthetic/I16 spp3 Lzw+pred rps10", 0x17c14e49e0fe29ab),
    ("synthetic/I16 spp3 Lzw+pred rps3", 0x17c14e49e0fe29ab),
    ("synthetic/I16 spp3 planar None rps10", 0x0bca399626f94a94),
    ("synthetic/I16 spp3 planar None rps3", 0xfc1955e068154d04),
    ("synthetic/I16 spp3 planar Lzw rps10", 0x17c14e49e0fe29ab),
    ("synthetic/I16 spp3 planar Lzw rps3", 0x17c14e49e0fe29ab),
    (
        "synthetic/I16 spp3 planar Lzw+pred rps10",
        0x17c14e49e0fe29ab,
    ),
    (
        "synthetic/I16 spp3 planar Lzw+pred rps3",
        0x17c14e49e0fe29ab,
    ),
    ("synthetic/I16 spp4 planar None rps10", 0x0af57719950efd9e),
    ("synthetic/I16 spp4 planar None rps3", 0x40ad2444a4b1dd8e),
    ("synthetic/I16 spp4 planar Lzw rps10", 0x162d90171ba59ce9),
    ("synthetic/I16 spp4 planar Lzw rps3", 0x162d90171ba59ce9),
    (
        "synthetic/I16 spp4 planar Lzw+pred rps10",
        0x162d90171ba59ce9,
    ),
    (
        "synthetic/I16 spp4 planar Lzw+pred rps3",
        0x162d90171ba59ce9,
    ),
    ("synthetic/U32 spp1 None rps10", 0x0c7b9b02c751adc8),
    ("synthetic/U32 spp1 None rps3", 0x9c1c2536d3f919c8),
    ("synthetic/U32 spp1 Lzw rps10", 0xb85091f86426c5a7),
    ("synthetic/U32 spp1 Lzw rps3", 0xb85091f86426c5a7),
    ("synthetic/U32 spp1 Lzw+pred rps10", 0xb85091f86426c5a7),
    ("synthetic/U32 spp1 Lzw+pred rps3", 0xb85091f86426c5a7),
    ("synthetic/U32 spp2 None rps10", 0x0f0c95bd5f7eb37d),
    ("synthetic/U32 spp2 None rps3", 0x0f0c95bd5f7eb37d),
    ("synthetic/U32 spp2 Lzw rps10", 0x0f0c95bd5f7eb37d),
    ("synthetic/U32 spp2 Lzw rps3", 0x0f0c95bd5f7eb37d),
    ("synthetic/U32 spp2 Lzw+pred rps10", 0x0f0c95bd5f7eb37d),
    ("synthetic/U32 spp2 Lzw+pred rps3", 0x0f0c95bd5f7eb37d),
    ("synthetic/U32 spp3 None rps10", 0x17c14e49e0fe29ab),
    ("synthetic/U32 spp3 None rps3", 0x17c14e49e0fe29ab),
    ("synthetic/U32 spp3 Lzw rps10", 0x17c14e49e0fe29ab),
    ("synthetic/U32 spp3 Lzw rps3", 0x17c14e49e0fe29ab),
    ("synthetic/U32 spp3 Lzw+pred rps10", 0x17c14e49e0fe29ab),
    ("synthetic/U32 spp3 Lzw+pred rps3", 0x17c14e49e0fe29ab),
    ("synthetic/U32 spp3 planar None rps10", 0x0bca399626f94a94),
    ("synthetic/U32 spp3 planar None rps3", 0xfc1955e068154d04),
    ("synthetic/U32 spp3 planar Lzw rps10", 0x17c14e49e0fe29ab),
    ("synthetic/U32 spp3 planar Lzw rps3", 0x17c14e49e0fe29ab),
    (
        "synthetic/U32 spp3 planar Lzw+pred rps10",
        0x17c14e49e0fe29ab,
    ),
    (
        "synthetic/U32 spp3 planar Lzw+pred rps3",
        0x17c14e49e0fe29ab,
    ),
    ("synthetic/U32 spp4 planar None rps10", 0x0af57719950efd9e),
    ("synthetic/U32 spp4 planar None rps3", 0x40ad2444a4b1dd8e),
    ("synthetic/U32 spp4 planar Lzw rps10", 0x162d90171ba59ce9),
    ("synthetic/U32 spp4 planar Lzw rps3", 0x162d90171ba59ce9),
    (
        "synthetic/U32 spp4 planar Lzw+pred rps10",
        0x162d90171ba59ce9,
    ),
    (
        "synthetic/U32 spp4 planar Lzw+pred rps3",
        0x162d90171ba59ce9,
    ),
    ("synthetic/F32 spp1 None rps10", 0x05f81b1a6eb3d641),
    ("synthetic/F32 spp1 None rps3", 0xfd7d39c6fc59a6f9),
    ("synthetic/F32 spp1 Lzw rps10", 0xb85091f86426c5a7),
    ("synthetic/F32 spp1 Lzw rps3", 0xb85091f86426c5a7),
    ("synthetic/F32 spp1 Lzw+pred rps10", 0xb85091f86426c5a7),
    ("synthetic/F32 spp1 Lzw+pred rps3", 0xb85091f86426c5a7),
    ("synthetic/F32 spp2 None rps10", 0x0f0c95bd5f7eb37d),
    ("synthetic/F32 spp2 None rps3", 0x0f0c95bd5f7eb37d),
    ("synthetic/F32 spp2 Lzw rps10", 0x0f0c95bd5f7eb37d),
    ("synthetic/F32 spp2 Lzw rps3", 0x0f0c95bd5f7eb37d),
    ("synthetic/F32 spp2 Lzw+pred rps10", 0x0f0c95bd5f7eb37d),
    ("synthetic/F32 spp2 Lzw+pred rps3", 0x0f0c95bd5f7eb37d),
    ("synthetic/F32 spp3 None rps10", 0x17c14e49e0fe29ab),
    ("synthetic/F32 spp3 None rps3", 0x17c14e49e0fe29ab),
    ("synthetic/F32 spp3 Lzw rps10", 0x17c14e49e0fe29ab),
    ("synthetic/F32 spp3 Lzw rps3", 0x17c14e49e0fe29ab),
    ("synthetic/F32 spp3 Lzw+pred rps10", 0x17c14e49e0fe29ab),
    ("synthetic/F32 spp3 Lzw+pred rps3", 0x17c14e49e0fe29ab),
    ("synthetic/F32 spp3 planar None rps10", 0x497afa869bd9225d),
    ("synthetic/F32 spp3 planar None rps3", 0x0574fa71409dfae5),
    ("synthetic/F32 spp3 planar Lzw rps10", 0x17c14e49e0fe29ab),
    ("synthetic/F32 spp3 planar Lzw rps3", 0x17c14e49e0fe29ab),
    (
        "synthetic/F32 spp3 planar Lzw+pred rps10",
        0x17c14e49e0fe29ab,
    ),
    (
        "synthetic/F32 spp3 planar Lzw+pred rps3",
        0x17c14e49e0fe29ab,
    ),
    ("synthetic/F32 spp4 planar None rps10", 0x9d0f719e8168a5a7),
    ("synthetic/F32 spp4 planar None rps3", 0x9af3be337642fb2f),
    ("synthetic/F32 spp4 planar Lzw rps10", 0x162d90171ba59ce9),
    ("synthetic/F32 spp4 planar Lzw rps3", 0x162d90171ba59ce9),
    (
        "synthetic/F32 spp4 planar Lzw+pred rps10",
        0x162d90171ba59ce9,
    ),
    (
        "synthetic/F32 spp4 planar Lzw+pred rps3",
        0x162d90171ba59ce9,
    ),
];

/// Per file, what the auto-contrast scans found for every channel stride,
/// taken where they were checked against the old scans. Printed with
/// [`DIGESTS`]. The half-float and double rows came at B1, as [`DIGESTS`]'
/// did; the tree before gave the same but for the predictor-3 file, which it
/// could not decompress.
const CONTRASTS: &[(&str, u64)] = &[
    ("fixtures/ij_u16_spp1_p6_hyperstack.tif", 0x478959ca932d30a5),
    ("fixtures/pil_u16_spp1_p1_lzw.tif", 0x1594fad510fc5c14),
    ("fixtures/pil_u8_spp1_p1_lzw.tif", 0x2e4eed762ddfec89),
    ("fixtures/pil_u8_spp1_p1_pb.tif", 0x2e4eed762ddfec89),
    ("fixtures/pil_u8_spp3_p1_zip.tif", 0x2d769dde13649068),
    ("fixtures/pil_u8_spp4_p1_cmyk-lzw.tif", 0xea0af86ffb32de71),
    ("fixtures/tff_f16_spp1_p2_none-be.tif", 0x58ffa54ebb7b8096),
    ("fixtures/tff_f16_spp1_p2_none-le.tif", 0x58ffa54ebb7b8096),
    ("fixtures/tff_f16_spp1_p2_zip-pred3.tif", 0x58ffa54ebb7b8096),
    (
        "fixtures/tff_f32_spp1_p1_tiled-zip-pred3.tif",
        0xff2f25d83542d166,
    ),
    ("fixtures/tff_f32_spp1_p2_lzw-pred3.tif", 0x76529c1ec2874248),
    ("fixtures/tff_f32_spp1_p2_none-le.tif", 0x76529c1ec2874248),
    (
        "fixtures/tff_f32_spp1_p2_zip-pred3-be.tif",
        0x76529c1ec2874248,
    ),
    ("fixtures/tff_f32_spp1_p2_zip-pred3.tif", 0x76529c1ec2874248),
    ("fixtures/tff_f64_spp1_p2_none-le.tif", 0x27d10004bc157203),
    (
        "fixtures/tff_f64_spp1_p2_zip-pred3-be.tif",
        0x27d10004bc157203,
    ),
    ("fixtures/tff_i16_spp1_p2_lzw-pred2.tif", 0x63652789b733ca9a),
    ("fixtures/tff_i16_spp1_p2_none-be.tif", 0x63652789b733ca9a),
    ("fixtures/tff_i16_spp1_p2_none-le.tif", 0x63652789b733ca9a),
    ("fixtures/tff_i32_spp1_p2_none-le.tif", 0x2a428080ac607cb7),
    ("fixtures/tff_i8_spp1_p2_none-le.tif", 0xf5945640622fcc37),
    ("fixtures/tff_u16_spp1_p1_tiled.tif", 0x1594fad510fc5c14),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-be.tif",
        0xb1a4a595c7bae2f2,
    ),
    (
        "fixtures/tff_u16_spp1_p2_lzw-pred2-rps4.tif",
        0xb1a4a595c7bae2f2,
    ),
    ("fixtures/tff_u16_spp1_p2_lzw-rps4.tif", 0xb1a4a595c7bae2f2),
    ("fixtures/tff_u16_spp1_p2_none-be.tif", 0xb1a4a595c7bae2f2),
    ("fixtures/tff_u16_spp1_p2_none-le.tif", 0xb1a4a595c7bae2f2),
    ("fixtures/tff_u16_spp1_p2_pb-rps4.tif", 0xb1a4a595c7bae2f2),
    ("fixtures/tff_u16_spp1_p2_zip-pred2.tif", 0xb1a4a595c7bae2f2),
    ("fixtures/tff_u16_spp1_p2_zip-rps4.tif", 0xb1a4a595c7bae2f2),
    ("fixtures/tff_u16_spp3_p2_zip-pred2.tif", 0xc6eb6d071ffa139c),
    (
        "fixtures/tff_u16_spp4_p1_cmyk-zip-pred2.tif",
        0x1699a9270f9982b7,
    ),
    ("fixtures/tff_u16_spp4_p1_cmyk.tif", 0x1699a9270f9982b7),
    ("fixtures/tff_u32_spp1_p2_none-le.tif", 0x64da99c103ba7df7),
    ("fixtures/tff_u32_spp1_p2_zip-pred2.tif", 0x64da99c103ba7df7),
    ("fixtures/tff_u8_spp1_p2_none-le.tif", 0x1431af24b26baf29),
    ("fixtures/tff_u8_spp1_p2_zip-pred2.tif", 0x1431af24b26baf29),
    (
        "fixtures/tff_u8_spp3_p1_tiled-lzw-pred2.tif",
        0x2d769dde13649068,
    ),
    ("fixtures/tff_u8_spp3_p2_lzw-pred2.tif", 0xf66ffafed721f4de),
    ("fixtures/tff_u8_spp3_p2_none.tif", 0xf66ffafed721f4de),
    ("fixtures/tff_u8_spp4_p1_cmyk-lzw.tif", 0xea0af86ffb32de71),
    ("fixtures/tff_u8_spp4_p1_cmyk.tif", 0xea0af86ffb32de71),
    (
        "fixtures/tff_u8_spp4_p2_cmyk-planar.tif",
        0x1431af24b26baf29,
    ),
    ("fixtures/tld_u16_spp1_p1_grid-lzw.tif", 0xbb2ea0f83b90d68c),
    ("fixtures/tld_u16_spp1_p1_grid.tif", 0xbb2ea0f83b90d68c),
    (
        "fixtures/tld_u8_spp3_p1_grid-planar.tif",
        0x2d769dde13649068,
    ),
    ("fixtures/tld_u8_spp3_p1_grid-pred2.tif", 0x2d769dde13649068),
    (
        "fuzz-regressions/overflow-crop-rows-height-u32max.tif",
        0x2cdd6f10297936ad,
    ),
    (
        "fuzz-regressions/overflow-strip-band-h4g-rps2g.tif",
        0x2cdd6f10297936ad,
    ),
    (
        "fuzz-regressions/overflow-tiled-crop-h4g-tile2g.tif",
        0x2cdd6f10297936ad,
    ),
    (
        "fuzz-regressions/overflow-w2g-h2g-spp4.tif",
        0x2cdd6f10297936ad,
    ),
    ("fuzz-regressions/slow-tall-tile.tif", 0x2cdd6f10297936ad),
    ("fuzz-regressions/slow-tile-grid.tif", 0x2cdd6f10297936ad),
    ("seeds/bigtiff.tif", 0xdd7b87f974442867),
    ("seeds/cmyk16_lzw.tif", 0x8407edd114f3e916),
    ("seeds/cmyk_chunky.tif", 0x71dbdf4ae8495452),
    ("seeds/cmyk_planar.tif", 0xffb9b121553c8ad9),
    ("seeds/float32.tif", 0x2ccc639d86f6a9c2),
    ("seeds/float32_zlib_pred.tif", 0x2ccc639d86f6a9c2),
    ("seeds/gray16.tif", 0xdd7b87f974442867),
    ("seeds/gray16_be.tif", 0xdd7b87f974442867),
    ("seeds/gray16_lzw.tif", 0xdd7b87f974442867),
    ("seeds/gray16_packbits.tif", 0xdd7b87f974442867),
    ("seeds/gray16_strips.tif", 0xdd7b87f974442867),
    ("seeds/gray16_zlib.tif", 0xdd7b87f974442867),
    ("seeds/gray16_zlib_pred.tif", 0xdd7b87f974442867),
    ("seeds/gray8.tif", 0x95ef8453412fc7d8),
    ("seeds/imagej_hyperstack.tif", 0x6c2918ae29bb1df8),
    ("seeds/imagej_lut.tif", 0xdd7b87f974442867),
    ("seeds/ome.tif", 0x6c2918ae29bb1df8),
    ("seeds/palette4.tif", 0x2cdd6f10297936ad),
    ("seeds/palette8.tif", 0x95ef8453412fc7d8),
    ("seeds/regression-oom-huge-width.tif", 0x2cdd6f10297936ad),
    ("seeds/rgb_chunky.tif", 0x0f7c3aeb5216981d),
    ("seeds/rgb_planar.tif", 0x0f7c3aeb5216981d),
    ("seeds/stack3.tif", 0xe77ef193122e7ded),
    ("seeds/tiled16.tif", 0x27fc19ef7a1fbc6d),
    ("seeds/tiled16_lzw.tif", 0x27fc19ef7a1fbc6d),
    ("seeds/tiled_planar.tif", 0x2d769dde13649068),
    ("seeds/tiled_rgb_pred.tif", 0x2d769dde13649068),
    ("synthetic/U8 spp1 None rps10", 0xc56776cbce7fc072),
    ("synthetic/U8 spp1 None rps3", 0xc56776cbce7fc072),
    ("synthetic/U8 spp1 Lzw rps10", 0xc56776cbce7fc072),
    ("synthetic/U8 spp1 Lzw rps3", 0xc56776cbce7fc072),
    ("synthetic/U8 spp1 Lzw+pred rps10", 0xc56776cbce7fc072),
    ("synthetic/U8 spp1 Lzw+pred rps3", 0xc56776cbce7fc072),
    ("synthetic/U8 spp2 None rps10", 0x98a73cc245eb5f6d),
    ("synthetic/U8 spp2 None rps3", 0x98a73cc245eb5f6d),
    ("synthetic/U8 spp2 Lzw rps10", 0x98a73cc245eb5f6d),
    ("synthetic/U8 spp2 Lzw rps3", 0x98a73cc245eb5f6d),
    ("synthetic/U8 spp2 Lzw+pred rps10", 0x98a73cc245eb5f6d),
    ("synthetic/U8 spp2 Lzw+pred rps3", 0x98a73cc245eb5f6d),
    ("synthetic/U8 spp3 None rps10", 0x98a73cc245eb5f6d),
    ("synthetic/U8 spp3 None rps3", 0x98a73cc245eb5f6d),
    ("synthetic/U8 spp3 Lzw rps10", 0x98a73cc245eb5f6d),
    ("synthetic/U8 spp3 Lzw rps3", 0x98a73cc245eb5f6d),
    ("synthetic/U8 spp3 Lzw+pred rps10", 0x98a73cc245eb5f6d),
    ("synthetic/U8 spp3 Lzw+pred rps3", 0x98a73cc245eb5f6d),
    ("synthetic/U8 spp3 planar None rps10", 0xc56776cbce7fc072),
    ("synthetic/U8 spp3 planar None rps3", 0xc56776cbce7fc072),
    ("synthetic/U8 spp3 planar Lzw rps10", 0xc56776cbce7fc072),
    ("synthetic/U8 spp3 planar Lzw rps3", 0xc56776cbce7fc072),
    (
        "synthetic/U8 spp3 planar Lzw+pred rps10",
        0xc56776cbce7fc072,
    ),
    ("synthetic/U8 spp3 planar Lzw+pred rps3", 0xc56776cbce7fc072),
    ("synthetic/U8 spp4 planar None rps10", 0xc56776cbce7fc072),
    ("synthetic/U8 spp4 planar None rps3", 0xc56776cbce7fc072),
    ("synthetic/U8 spp4 planar Lzw rps10", 0xc56776cbce7fc072),
    ("synthetic/U8 spp4 planar Lzw rps3", 0xc56776cbce7fc072),
    (
        "synthetic/U8 spp4 planar Lzw+pred rps10",
        0xc56776cbce7fc072,
    ),
    ("synthetic/U8 spp4 planar Lzw+pred rps3", 0xc56776cbce7fc072),
    ("synthetic/U16 spp1 None rps10", 0x40d4c84625abccf0),
    ("synthetic/U16 spp1 None rps3", 0x40d4c84625abccf0),
    ("synthetic/U16 spp1 Lzw rps10", 0x40d4c84625abccf0),
    ("synthetic/U16 spp1 Lzw rps3", 0x40d4c84625abccf0),
    ("synthetic/U16 spp1 Lzw+pred rps10", 0x40d4c84625abccf0),
    ("synthetic/U16 spp1 Lzw+pred rps3", 0x40d4c84625abccf0),
    ("synthetic/U16 spp2 None rps10", 0x6880bcaf0be1a3c9),
    ("synthetic/U16 spp2 None rps3", 0x6880bcaf0be1a3c9),
    ("synthetic/U16 spp2 Lzw rps10", 0x6880bcaf0be1a3c9),
    ("synthetic/U16 spp2 Lzw rps3", 0x6880bcaf0be1a3c9),
    ("synthetic/U16 spp2 Lzw+pred rps10", 0x6880bcaf0be1a3c9),
    ("synthetic/U16 spp2 Lzw+pred rps3", 0x6880bcaf0be1a3c9),
    ("synthetic/U16 spp3 None rps10", 0xd38403328f099d2d),
    ("synthetic/U16 spp3 None rps3", 0xd38403328f099d2d),
    ("synthetic/U16 spp3 Lzw rps10", 0xd38403328f099d2d),
    ("synthetic/U16 spp3 Lzw rps3", 0xd38403328f099d2d),
    ("synthetic/U16 spp3 Lzw+pred rps10", 0xd38403328f099d2d),
    ("synthetic/U16 spp3 Lzw+pred rps3", 0xd38403328f099d2d),
    ("synthetic/U16 spp3 planar None rps10", 0x40d4c84625abccf0),
    ("synthetic/U16 spp3 planar None rps3", 0x40d4c84625abccf0),
    ("synthetic/U16 spp3 planar Lzw rps10", 0x40d4c84625abccf0),
    ("synthetic/U16 spp3 planar Lzw rps3", 0x40d4c84625abccf0),
    (
        "synthetic/U16 spp3 planar Lzw+pred rps10",
        0x40d4c84625abccf0,
    ),
    (
        "synthetic/U16 spp3 planar Lzw+pred rps3",
        0x40d4c84625abccf0,
    ),
    ("synthetic/U16 spp4 planar None rps10", 0x40d4c84625abccf0),
    ("synthetic/U16 spp4 planar None rps3", 0x40d4c84625abccf0),
    ("synthetic/U16 spp4 planar Lzw rps10", 0x40d4c84625abccf0),
    ("synthetic/U16 spp4 planar Lzw rps3", 0x40d4c84625abccf0),
    (
        "synthetic/U16 spp4 planar Lzw+pred rps10",
        0x40d4c84625abccf0,
    ),
    (
        "synthetic/U16 spp4 planar Lzw+pred rps3",
        0x40d4c84625abccf0,
    ),
    ("synthetic/I16 spp1 None rps10", 0xdbe1e7493a120561),
    ("synthetic/I16 spp1 None rps3", 0xdbe1e7493a120561),
    ("synthetic/I16 spp1 Lzw rps10", 0xdbe1e7493a120561),
    ("synthetic/I16 spp1 Lzw rps3", 0xdbe1e7493a120561),
    ("synthetic/I16 spp1 Lzw+pred rps10", 0xdbe1e7493a120561),
    ("synthetic/I16 spp1 Lzw+pred rps3", 0xdbe1e7493a120561),
    ("synthetic/I16 spp2 None rps10", 0xa8d89870066263cd),
    ("synthetic/I16 spp2 None rps3", 0xa8d89870066263cd),
    ("synthetic/I16 spp2 Lzw rps10", 0xa8d89870066263cd),
    ("synthetic/I16 spp2 Lzw rps3", 0xa8d89870066263cd),
    ("synthetic/I16 spp2 Lzw+pred rps10", 0xa8d89870066263cd),
    ("synthetic/I16 spp2 Lzw+pred rps3", 0xa8d89870066263cd),
    ("synthetic/I16 spp3 None rps10", 0xc9da5d34433557d9),
    ("synthetic/I16 spp3 None rps3", 0xc9da5d34433557d9),
    ("synthetic/I16 spp3 Lzw rps10", 0xc9da5d34433557d9),
    ("synthetic/I16 spp3 Lzw rps3", 0xc9da5d34433557d9),
    ("synthetic/I16 spp3 Lzw+pred rps10", 0xc9da5d34433557d9),
    ("synthetic/I16 spp3 Lzw+pred rps3", 0xc9da5d34433557d9),
    ("synthetic/I16 spp3 planar None rps10", 0xdbe1e7493a120561),
    ("synthetic/I16 spp3 planar None rps3", 0xdbe1e7493a120561),
    ("synthetic/I16 spp3 planar Lzw rps10", 0xdbe1e7493a120561),
    ("synthetic/I16 spp3 planar Lzw rps3", 0xdbe1e7493a120561),
    (
        "synthetic/I16 spp3 planar Lzw+pred rps10",
        0xdbe1e7493a120561,
    ),
    (
        "synthetic/I16 spp3 planar Lzw+pred rps3",
        0xdbe1e7493a120561,
    ),
    ("synthetic/I16 spp4 planar None rps10", 0xdbe1e7493a120561),
    ("synthetic/I16 spp4 planar None rps3", 0xdbe1e7493a120561),
    ("synthetic/I16 spp4 planar Lzw rps10", 0xdbe1e7493a120561),
    ("synthetic/I16 spp4 planar Lzw rps3", 0xdbe1e7493a120561),
    (
        "synthetic/I16 spp4 planar Lzw+pred rps10",
        0xdbe1e7493a120561,
    ),
    (
        "synthetic/I16 spp4 planar Lzw+pred rps3",
        0xdbe1e7493a120561,
    ),
    ("synthetic/U32 spp1 None rps10", 0xc1a260fe4c590e94),
    ("synthetic/U32 spp1 None rps3", 0xc1a260fe4c590e94),
    ("synthetic/U32 spp1 Lzw rps10", 0xc1a260fe4c590e94),
    ("synthetic/U32 spp1 Lzw rps3", 0xc1a260fe4c590e94),
    ("synthetic/U32 spp1 Lzw+pred rps10", 0xc1a260fe4c590e94),
    ("synthetic/U32 spp1 Lzw+pred rps3", 0xc1a260fe4c590e94),
    ("synthetic/U32 spp2 None rps10", 0x33334db6bd3bad04),
    ("synthetic/U32 spp2 None rps3", 0x33334db6bd3bad04),
    ("synthetic/U32 spp2 Lzw rps10", 0x33334db6bd3bad04),
    ("synthetic/U32 spp2 Lzw rps3", 0x33334db6bd3bad04),
    ("synthetic/U32 spp2 Lzw+pred rps10", 0x33334db6bd3bad04),
    ("synthetic/U32 spp2 Lzw+pred rps3", 0x33334db6bd3bad04),
    ("synthetic/U32 spp3 None rps10", 0x2764ebee96b77b46),
    ("synthetic/U32 spp3 None rps3", 0x2764ebee96b77b46),
    ("synthetic/U32 spp3 Lzw rps10", 0x2764ebee96b77b46),
    ("synthetic/U32 spp3 Lzw rps3", 0x2764ebee96b77b46),
    ("synthetic/U32 spp3 Lzw+pred rps10", 0x2764ebee96b77b46),
    ("synthetic/U32 spp3 Lzw+pred rps3", 0x2764ebee96b77b46),
    ("synthetic/U32 spp3 planar None rps10", 0x3550f36d03618c9a),
    ("synthetic/U32 spp3 planar None rps3", 0x3550f36d03618c9a),
    ("synthetic/U32 spp3 planar Lzw rps10", 0x3550f36d03618c9a),
    ("synthetic/U32 spp3 planar Lzw rps3", 0x3550f36d03618c9a),
    (
        "synthetic/U32 spp3 planar Lzw+pred rps10",
        0x3550f36d03618c9a,
    ),
    (
        "synthetic/U32 spp3 planar Lzw+pred rps3",
        0x3550f36d03618c9a,
    ),
    ("synthetic/U32 spp4 planar None rps10", 0x3550f36d03618c9a),
    ("synthetic/U32 spp4 planar None rps3", 0x3550f36d03618c9a),
    ("synthetic/U32 spp4 planar Lzw rps10", 0x3550f36d03618c9a),
    ("synthetic/U32 spp4 planar Lzw rps3", 0x3550f36d03618c9a),
    (
        "synthetic/U32 spp4 planar Lzw+pred rps10",
        0x3550f36d03618c9a,
    ),
    (
        "synthetic/U32 spp4 planar Lzw+pred rps3",
        0x3550f36d03618c9a,
    ),
    ("synthetic/F32 spp1 None rps10", 0x1cd51d8bbaa85bbb),
    ("synthetic/F32 spp1 None rps3", 0x1cd51d8bbaa85bbb),
    ("synthetic/F32 spp1 Lzw rps10", 0x1cd51d8bbaa85bbb),
    ("synthetic/F32 spp1 Lzw rps3", 0x1cd51d8bbaa85bbb),
    ("synthetic/F32 spp1 Lzw+pred rps10", 0x1cd51d8bbaa85bbb),
    ("synthetic/F32 spp1 Lzw+pred rps3", 0x1cd51d8bbaa85bbb),
    ("synthetic/F32 spp2 None rps10", 0xd968425567820fe3),
    ("synthetic/F32 spp2 None rps3", 0xd968425567820fe3),
    ("synthetic/F32 spp2 Lzw rps10", 0xd968425567820fe3),
    ("synthetic/F32 spp2 Lzw rps3", 0xd968425567820fe3),
    ("synthetic/F32 spp2 Lzw+pred rps10", 0xd968425567820fe3),
    ("synthetic/F32 spp2 Lzw+pred rps3", 0xd968425567820fe3),
    ("synthetic/F32 spp3 None rps10", 0x076389b54e3fbc99),
    ("synthetic/F32 spp3 None rps3", 0x076389b54e3fbc99),
    ("synthetic/F32 spp3 Lzw rps10", 0x076389b54e3fbc99),
    ("synthetic/F32 spp3 Lzw rps3", 0x076389b54e3fbc99),
    ("synthetic/F32 spp3 Lzw+pred rps10", 0x076389b54e3fbc99),
    ("synthetic/F32 spp3 Lzw+pred rps3", 0x076389b54e3fbc99),
    ("synthetic/F32 spp3 planar None rps10", 0x4d11f7ec7700118f),
    ("synthetic/F32 spp3 planar None rps3", 0x4d11f7ec7700118f),
    ("synthetic/F32 spp3 planar Lzw rps10", 0x4d11f7ec7700118f),
    ("synthetic/F32 spp3 planar Lzw rps3", 0x4d11f7ec7700118f),
    (
        "synthetic/F32 spp3 planar Lzw+pred rps10",
        0x4d11f7ec7700118f,
    ),
    (
        "synthetic/F32 spp3 planar Lzw+pred rps3",
        0x4d11f7ec7700118f,
    ),
    ("synthetic/F32 spp4 planar None rps10", 0x4d11f7ec7700118f),
    ("synthetic/F32 spp4 planar None rps3", 0x4d11f7ec7700118f),
    ("synthetic/F32 spp4 planar Lzw rps10", 0x4d11f7ec7700118f),
    ("synthetic/F32 spp4 planar Lzw rps3", 0x4d11f7ec7700118f),
    (
        "synthetic/F32 spp4 planar Lzw+pred rps10",
        0x4d11f7ec7700118f,
    ),
    (
        "synthetic/F32 spp4 planar Lzw+pred rps3",
        0x4d11f7ec7700118f,
    ),
];
