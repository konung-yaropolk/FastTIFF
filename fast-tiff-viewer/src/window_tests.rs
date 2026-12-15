//! Cancelling a window part-way through its bands.

use super::*;
use std::sync::atomic::Ordering;

/// A tall, narrow 8-bit frame: at four bytes a row, a band is the most rows
/// one may hold (4096), so the frame is eight bands of a few kilobytes each.
const W: u32 = 4;
const H: u32 = 8 * 4096;

fn tall_stack() -> (TiffStack, Vec<u8>) {
    use fast_tiff_lib::{SampleType, TiffWriter, WriterOptions};
    let opts = WriterOptions::new(W, H, SampleType::U8).rows_per_strip(512);
    let mut w = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    let px: Vec<u8> = (0..W * H).map(|i| (i % 251) as u8).collect();
    w.write_frame_bytes(&px).unwrap();
    let tiff = TiffStack::from_bytes(w.finish().unwrap().into_inner()).unwrap();
    (tiff, px)
}

fn job() -> ChannelJob {
    ChannelJob {
        channel: 0,
        ifd_idx: 0,
        plane: 0,
        kind: ChannelKind::Int8,
        rgb: false,
        width: W,
        height: H,
    }
}

/// Told to stop after its first band, a build asks before the second, stops
/// there with `Cancelled`, and decodes nothing more.
#[test]
fn a_cancelled_window_stops_at_the_next_band() {
    let (tiff, px) = tall_stack();
    let roi = Roi::full(W, H);
    let bands_in_frame = bandcache::bands_covering(0..H, bandcache::band_rows(W, 1)).len();
    assert_eq!(bands_in_frame, 8, "the test needs several bands");

    let mut bands = BandCache::default();
    let (token, asked) = CancelToken::after(1);
    let scratch = &mut crate::prefetch::ReadScratch::default();
    match assemble(&tiff, &mut bands, 1, &[job()], &roi, 0, &token, scratch) {
        Err(e) => assert!(e.is::<Cancelled>(), "{e:#}"),
        Ok(_) => panic!("a cancelled window came back built"),
    }
    assert_eq!(
        asked.load(Ordering::Relaxed),
        2,
        "asked before each band: one decoded, stopped before the second"
    );

    // Never cancelled, the same window is the whole frame.
    let planes = assemble(
        &tiff,
        &mut bands,
        1,
        &[job()],
        &roi,
        0,
        &CancelToken::never(),
        scratch,
    )
    .expect("not cancelled");
    match &planes[0] {
        Decoded::U8(got) => assert!(got == &px, "the frame, sample for sample"),
        _ => panic!("8-bit samples should come back as U8"),
    }
}

/// The cache may turn a band away — one larger than the cache may hold, of a
/// budget cut short — and that costs a second decode some day, never a strip
/// of the picture.
#[test]
fn a_band_the_cache_turns_away_is_still_drawn() {
    let (tiff, px) = tall_stack();
    let mut bands = BandCache::default();
    bands.set_share(1);
    let planes = assemble(
        &tiff,
        &mut bands,
        1,
        &[job()],
        &Roi::full(W, H),
        0,
        &CancelToken::never(),
        &mut crate::prefetch::ReadScratch::default(),
    )
    .expect("not cancelled");
    match &planes[0] {
        Decoded::U8(got) => assert!(got == &px, "the frame, sample for sample"),
        _ => panic!("8-bit samples should come back as U8"),
    }
    assert!(bands.is_empty(), "nothing was held");
}

/// Panning about at random, up, down and sideways, on a budget another cache
/// comes and goes from: the bands held never come to more than the cache may
/// hold as it stands, some are always there to be had again, and what is drawn
/// is the frame whatever was kept of it.
#[test]
fn bands_stay_within_their_account_under_random_pans() {
    use fast_tiff_lib::budget::MemoryBudget;
    let (tiff, px) = tall_stack();
    let band = u64::from(W) * 4096;
    // Room for three and a half of the frame's eight bands.
    let memory = MemoryBudget::new(band * 7 / 2);
    let mut bands = BandCache::new(&memory);
    let scratch = &mut crate::prefetch::ReadScratch::default();

    let mut seed = 0x9E37_79B9u32;
    let mut random = move |below: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed % below
    };
    let mut other = None;
    let mut full = 0;
    for pan in 0..200 {
        // Now and then another cache takes a share, or gives it back. The
        // most this one is left with is then one band, and half a one.
        if random(8) == 0 {
            other = match other {
                None => Some(memory.register("another cache", 512 << 20)),
                Some(_) => None,
            };
        }
        let roi = Roi {
            x: random(W - 1),
            y: random(H - 1500),
            w: 1,
            h: 1500,
            stride: 1,
        };
        let planes = assemble(
            &tiff,
            &mut bands,
            1,
            &[job()],
            &roi,
            0,
            &CancelToken::never(),
            scratch,
        )
        .expect("not cancelled");

        let limit = bands.limit();
        let halves = if other.is_some() { 3 } else { 7 };
        assert_eq!(limit, band * halves / 2, "pan {pan}");
        assert!(
            bands.bytes() <= limit,
            "pan {pan}: {} bytes held of {limit}",
            bands.bytes()
        );
        let held: u64 = memory.report().iter().map(|a| a.used).sum();
        assert_eq!(held, bands.bytes(), "pan {pan}: the books");
        full += usize::from(bands.len() == 3);

        let want: Vec<u8> = (roi.y..roi.y + roi.h)
            .map(|y| px[(y * W + roi.x) as usize])
            .collect();
        match &planes[0] {
            Decoded::U8(got) => assert!(got == &want, "pan {pan}: {roi:?}"),
            _ => panic!("8-bit samples should come back as U8"),
        }
    }
    assert!(full > 50, "the cache filled only {full} times in 200 pans");
}

/// A frame of `w` x `h` 8-bit samples in 16 x 16 tiles, uncompressed, sample
/// `i` being `i % 251`; the writer here writes only strips.
fn tiled_stack(w: u32, h: u32) -> (TiffStack, Vec<u8>) {
    const TILE: u32 = 16;
    let px: Vec<u8> = (0..w * h).map(|i| (i % 251) as u8).collect();
    let (across, down) = (w.div_ceil(TILE), h.div_ceil(TILE));
    let n = across * down;
    assert!(n > 1, "one tile's offset would be stored in its entry");
    let mut b = b"II*\0\0\0\0\0".to_vec();
    for tile in 0..n {
        let (x0, y0) = (tile % across * TILE, tile / across * TILE);
        for y in y0..y0 + TILE {
            b.extend((x0..x0 + TILE).map(|x| {
                if x < w && y < h {
                    px[(y * w + x) as usize]
                } else {
                    0
                }
            }));
        }
    }
    let offsets = b.len() as u32;
    b.extend((0..n).flat_map(|t| (8 + t * TILE * TILE).to_le_bytes()));
    let counts = b.len() as u32;
    b.extend((0..n).flat_map(|_| (TILE * TILE).to_le_bytes()));
    let ifd = b.len() as u32;
    b[4..8].copy_from_slice(&ifd.to_le_bytes());
    // (tag, type, count, value): a SHORT's value is the first two bytes of
    // the four, which a little-endian u32 of it is.
    let tags: [(u16, u16, u32, u32); 10] = [
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 1, 8),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (277, 3, 1, 1),
        (322, 4, 1, TILE),
        (323, 4, 1, TILE),
        (324, 4, n, offsets),
        (325, 4, n, counts),
    ];
    b.extend((tags.len() as u16).to_le_bytes());
    for (tag, kind, count, value) in tags {
        b.extend(tag.to_le_bytes());
        b.extend(kind.to_le_bytes());
        b.extend(count.to_le_bytes());
        b.extend(value.to_le_bytes());
    }
    b.extend(0u32.to_le_bytes());
    (TiffStack::from_bytes(b).unwrap(), px)
}

/// Whether a window is worth caching is judged by the frame's full width, the
/// most a band can come to, against all a cache asks for. A tiled frame's
/// bands are narrowed to the window's tile columns, which can be a small part
/// of that: a cache whose share is cut below the full-width window, as the
/// interface thread's is once a worker decodes windows, still keeps the
/// narrow bands it can hold, for the next view over those columns.
#[test]
fn a_cut_share_still_keeps_the_narrowed_bands_of_a_tiled_frame() {
    let (w, h) = (64, 16);
    let (tiff, px) = tiled_stack(w, h);
    let job = ChannelJob {
        width: w,
        height: h,
        ..job()
    };
    let roi = Roi {
        x: 16,
        y: 0,
        w: 16,
        h,
        stride: 1,
    };
    let full_width = u64::from(bandcache::band_rows(w, 1) * w);
    let mut bands = BandCache::default();
    bands.set_share(full_width / 64);
    let planes = assemble(
        &tiff,
        &mut bands,
        1,
        &[job],
        &roi,
        0,
        &CancelToken::never(),
        &mut crate::prefetch::ReadScratch::default(),
    )
    .expect("not cancelled");

    let want: Vec<u8> = (0..h)
        .flat_map(|y| px[(y * w + 16) as usize..(y * w + 32) as usize].to_vec())
        .collect();
    match &planes[0] {
        Decoded::U8(got) => assert!(got == &want, "the window, sample for sample"),
        _ => panic!("8-bit samples should come back as U8"),
    }
    assert_eq!(
        (bands.len(), bands.bytes()),
        (1, u64::from(16 * h)),
        "one band, one tile column wide"
    );
    assert!(bands.bytes() <= bands.limit() && bands.limit() < full_width);
}
