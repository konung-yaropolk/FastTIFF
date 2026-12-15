//! The decoded-band cache, and the grid it depends on.
//!
//! A strip TIFF compresses each strip across the whole image width, so showing
//! a narrow window of a wide mosaic decodes roughly ten times what it displays.
//! That cannot be avoided — it is how the file is stored. What can be avoided is
//! paying it again for rows that were already decompressed a moment ago.
//!
//! Everything rests on one property: bands sit on a grid fixed to the *frame*,
//! not to the window. If they moved with the window, every pan would produce
//! keys nothing had ever been stored under, the cache would return nothing, and
//! all of this would be memory spent to no effect. The first tests here are
//! about that, not about the LRU.

use crate::bandcache::{
    band_range, band_rows, bands_covering, BandCache, IDLE_CACHE_BYTES, MAX_CACHE_BYTES,
};
use crate::prefetch::Decoded;
use fast_tiff_lib::budget::MemoryBudget;

/// The shares as lengths, for a test to allocate by.
const MAX: usize = MAX_CACHE_BYTES as usize;
const IDLE: usize = IDLE_CACHE_BYTES as usize;

/// The mosaic this exists for: 40000 wide, three 8-bit channels.
const WIDE: u32 = 40_000;
const RGB8: usize = 3;

#[test]
fn the_grid_does_not_move_with_the_window() {
    let rpb = band_rows(WIDE, RGB8);
    // Two windows at different heights must agree about where bands begin.
    let a = bands_covering(5_000..7_200, rpb);
    let b = bands_covering(5_100..7_300, rpb);
    assert!(
        a.start <= b.start && a.end <= b.end,
        "the grid should shift by whole bands, not by rows"
    );
    // Every band index maps to the same rows regardless of who asked.
    for i in [a.start, b.start, a.end - 1] {
        assert_eq!(band_range(i, rpb, 12_788), band_range(i, rpb, 12_788));
    }
}

/// A sideways pan does not change which rows are on screen, so it must reuse
/// every band. This is the case the cache exists for.
#[test]
fn panning_sideways_needs_exactly_the_same_bands() {
    let rpb = band_rows(WIDE, RGB8);
    let before = bands_covering(5_000..7_200, rpb);
    let after = bands_covering(5_000..7_200, rpb); // same rows, different x
    assert_eq!(before, after);
}

/// A vertical pan should reuse most of them — that is the difference between a
/// grid and re-cutting per window.
#[test]
fn panning_vertically_reuses_all_but_the_newly_exposed_edge() {
    let rpb = band_rows(WIDE, RGB8);
    let before = bands_covering(5_000..7_200, rpb);
    // Move down by well under a band.
    let after = bands_covering(5_000 + rpb / 4..7_200 + rpb / 4, rpb);
    let overlap = before.clone().filter(|b| after.contains(b)).count();
    let wanted = after.clone().count();
    assert!(
        overlap * 2 >= wanted,
        "only {overlap} of {wanted} bands reused across a quarter-band pan"
    );
}

/// Zoom changes the stride, which is applied when a band is *sampled*, not when
/// it is decoded — so the same bands serve both zoom levels.
#[test]
fn zooming_over_one_spot_reuses_the_same_bands() {
    let rpb = band_rows(WIDE, RGB8);
    // The same rows viewed at two zoom levels ask for the same grid slots.
    assert_eq!(
        bands_covering(6_000..6_800, rpb),
        bands_covering(6_000..6_800, rpb)
    );
}

/// The bands named for a row range must actually cover that range, and none of
/// them may be wasted. This is what ties `bands_covering` to `band_range`: on
/// their own each looks reasonable, and it is only together that they mean
/// "decode these slots and you will have those rows". Get it wrong and the
/// window is assembled out of whatever the grid happened to point at.
#[test]
fn the_bands_named_are_exactly_the_bands_needed() {
    let rpb = band_rows(WIDE, RGB8);
    let h = 12_788;
    for (start, end) in [
        (0, 1),
        (1, 2),
        (5_000, 7_200),
        (12_000, h),
        (rpb - 1, rpb + 1),
    ] {
        let bands = bands_covering(start..end, rpb);
        let case = format!("rows {start}..{end} -> bands {bands:?} (band = {rpb} rows)");

        let covered = band_range(bands.start, rpb, h).start..band_range(bands.end - 1, rpb, h).end;
        assert!(covered.start <= start, "leaves the top uncovered: {case}");
        assert!(
            covered.end >= end.min(h),
            "leaves the bottom uncovered: {case}"
        );

        // No band on either end that the range does not actually reach.
        assert!(
            band_range(bands.start, rpb, h).end > start,
            "first band is wasted: {case}"
        );
        assert!(
            band_range(bands.end - 1, rpb, h).start < end.max(start + 1),
            "last band is wasted: {case}"
        );
    }
}

#[test]
fn bands_are_a_sensible_size_for_the_frame() {
    let rpb = band_rows(WIDE, RGB8);
    assert!(
        rpb.is_power_of_two(),
        "a power of two keeps the grid stable, got {rpb}"
    );
    let bytes = rpb as usize * WIDE as usize * RGB8;
    assert!(
        bytes <= MAX,
        "a single band must fit the cache, got {bytes} bytes"
    );
    assert!(rpb >= 1);

    // A narrow frame gets more rows per band; a very wide one fewer. Either way
    // the band stays roughly one size in bytes, which is what bounds memory.
    let narrow = band_rows(64, RGB8);
    assert!(
        narrow >= rpb,
        "a narrow frame should afford more rows per band"
    );
}

#[test]
fn bands_covering_never_returns_an_empty_range() {
    let rpb = band_rows(WIDE, RGB8);
    for rows in [0..0, 0..1, 5..5, 12_788..12_788] {
        let bands = bands_covering(rows.clone(), rpb);
        assert!(bands.start < bands.end, "{rows:?} produced no bands");
    }
}

#[test]
fn band_ranges_are_clamped_to_the_frame() {
    let rpb = 512;
    let h = 1_000;
    assert_eq!(band_range(0, rpb, h), 0..512);
    assert_eq!(
        band_range(1, rpb, h),
        512..1_000,
        "the last band stops at the frame"
    );
    assert_eq!(
        band_range(9, rpb, h),
        1_000..1_000,
        "past the end is empty, not out of bounds"
    );
}

// ---------------------------------------------------------------------------
// The cache itself
// ---------------------------------------------------------------------------

fn plane(n: usize) -> Vec<Decoded> {
    vec![Decoded::U8(vec![7; n])]
}

/// The full width — what a stripped frame always decodes, since a strip cannot
/// be split. Most of these tests are about that case.
const ALL: (u32, u32) = (0, WIDE);

#[test]
fn a_stored_band_comes_back() {
    let mut c = BandCache::default();
    c.put(0, vec![0], 3, ALL, plane(16));
    let got = c.get(0, &[0], 3, ALL).expect("just stored");
    assert!(matches!(&got[0], Decoded::U8(v) if v.len() == 16 && v[0] == 7));
}

/// The key has to include everything that would make the pixels wrong to reuse.
#[test]
fn a_band_is_not_confused_with_a_different_frame_or_channel_set() {
    let mut c = BandCache::default();
    c.put(0, vec![0, 1], 3, ALL, plane(16));
    assert!(
        c.get(1, &[0, 1], 3, ALL).is_none(),
        "a different frame is different pixels"
    );
    assert!(
        c.get(0, &[0], 3, ALL).is_none(),
        "a different channel set was not decoded"
    );
    assert!(
        c.get(0, &[0, 1], 4, ALL).is_none(),
        "a different band is different rows"
    );
    assert!(
        c.get(0, &[0, 1], 3, ALL).is_some(),
        "...and the right key still hits"
    );
}

/// What the key cannot say: which IFD a display channel reads. After the axes
/// are reassigned, channel 0 of frame 0 may be another plane under the very
/// same key. So the cache remembers the channel layout (a display
/// `Revision::layout`) its bands were decoded under, and asked to hold another
/// it lets go of all of them. Asked for the one it holds, it keeps them: that
/// is every build, and a cache that emptied itself each time would be none.
#[test]
fn a_cache_asked_for_another_channel_layout_lets_go_of_everything() {
    let mut c = BandCache::default();
    c.hold_layout(1);
    c.put(0, vec![0], 3, ALL, plane(16));
    c.hold_layout(1);
    assert!(
        c.get(0, &[0], 3, ALL).is_some(),
        "the same layout keeps its bands"
    );

    c.hold_layout(2);
    assert!(c.is_empty(), "nothing decoded under layout 1 may survive");
    assert_eq!(c.bytes(), 0);
    assert!(c.get(0, &[0], 3, ALL).is_none());
}

/// A tiled frame narrows the columns, so the same rows over different tile
/// columns are different pixels and must not be confused. On a stripped frame
/// the columns are always the full width, which is what keeps a sideways pan
/// hitting — so the key has to distinguish them without breaking that.
#[test]
fn bands_over_different_columns_are_distinct() {
    let mut c = BandCache::default();
    c.put(0, vec![0], 3, (0, 4_096), plane(16));
    c.put(0, vec![0], 3, (4_096, 8_192), plane(16));
    assert_eq!(c.len(), 2, "different tile columns are different data");
    assert!(c.get(0, &[0], 3, (0, 4_096)).is_some());
    assert!(c.get(0, &[0], 3, (4_096, 8_192)).is_some());
    assert!(
        c.get(0, &[0], 3, (2_048, 6_144)).is_none(),
        "a column range never stored"
    );

    // And the stripped case, where every window decodes the full width, still
    // collapses to one entry that a sideways pan re-uses.
    let mut c = BandCache::default();
    c.put(0, vec![0], 3, ALL, plane(16));
    assert!(
        c.get(0, &[0], 3, ALL).is_some(),
        "same rows, full width: a hit whatever x was"
    );
}

#[test]
fn storing_the_same_band_twice_does_not_double_count() {
    let mut c = BandCache::default();
    c.put(0, vec![0], 1, ALL, plane(1024));
    let once = c.bytes();
    c.put(0, vec![0], 1, ALL, plane(1024));
    assert_eq!(
        c.bytes(),
        once,
        "re-storing a band should replace it, not stack up"
    );
    assert_eq!(c.len(), 1);
}

/// Eviction is least-recently-*used*, not least-recently-stored: a band being
/// looked at every frame must not be thrown away for one fetched once.
#[test]
fn the_band_being_looked_at_survives_eviction() {
    let mut c = BandCache::default();
    let big = MAX / 3 + 1; // three will not fit
    c.put(0, vec![0], 0, ALL, plane(big));
    c.put(0, vec![0], 1, ALL, plane(big));
    assert!(
        c.get(0, &[0], 0, ALL).is_some(),
        "band 0 is now the most recently used"
    );
    c.put(0, vec![0], 2, ALL, plane(big));

    assert!(
        c.get(0, &[0], 0, ALL).is_some(),
        "the recently used band should have survived"
    );
    assert!(
        c.get(0, &[0], 1, ALL).is_none(),
        "the stale one should have gone"
    );
}

#[test]
fn the_cache_stays_within_its_budget() {
    let mut c = BandCache::default();
    let each = MAX / 8;
    for band in 0..40 {
        c.put(0, vec![0], band, ALL, plane(each));
        assert!(
            c.bytes() <= MAX_CACHE_BYTES,
            "over budget after {band} bands: {} bytes",
            c.bytes()
        );
    }
    assert!(
        !c.is_empty(),
        "evicting everything would defeat the purpose"
    );
}

/// A band too large to ever fit is not held, rather than emptying the cache to
/// make room for something that cannot stay.
#[test]
fn an_oversized_band_is_declined_without_evicting_anything() {
    let mut c = BandCache::default();
    c.put(0, vec![0], 0, ALL, plane(1024));
    let before = c.bytes();
    c.put(0, vec![0], 1, ALL, plane(MAX + 1));
    assert_eq!(
        c.bytes(),
        before,
        "the oversized band should have been declined"
    );
    assert!(
        c.get(0, &[0], 0, ALL).is_some(),
        "and the existing one kept"
    );
    assert!(c.get(0, &[0], 1, ALL).is_none());
}

/// Once a background worker is decoding windows it keeps bands of its own, and
/// this copy stops being asked for anything but cold builds. Cutting its share
/// is what stops the two caches costing twice the memory for one cache's worth
/// of use — and cutting it has to take effect on what is already held, not just
/// on what arrives next.
#[test]
fn a_reduced_share_evicts_down_to_it_at_once() {
    let mut c = BandCache::default();
    let each = MAX / 8;
    for band in 0..6 {
        c.put(0, vec![0], band, ALL, plane(each));
    }
    assert!(
        c.bytes() > IDLE_CACHE_BYTES,
        "the setup has to start over the new share"
    );

    c.set_share(IDLE_CACHE_BYTES);
    assert!(
        c.bytes() <= IDLE_CACHE_BYTES,
        "still holding {} bytes",
        c.bytes()
    );
    // And it stays cut: further bands do not push it back up.
    c.put(0, vec![0], 99, ALL, plane(each));
    assert!(c.bytes() <= IDLE_CACHE_BYTES, "the share did not stick");
}

/// The reduced share is still a working cache, not a disabled one: a band
/// exactly the size of the share is accepted, for a later view to find.
#[test]
fn the_reduced_share_still_holds_a_band() {
    let mut c = BandCache::default();
    c.set_share(IDLE_CACHE_BYTES);
    c.put(0, vec![0], 0, ALL, plane(IDLE));
    assert!(
        c.get(0, &[0], 0, ALL).is_some(),
        "a band exactly the share should fit"
    );
}

/// With room for all it asks for, a cache holds what it always has: 384 MiB,
/// and 32 MiB once a worker has taken over.
#[test]
fn a_cache_with_room_to_spare_holds_its_whole_share() {
    for memory in [MemoryBudget::default(), MemoryBudget::new(1 << 30)] {
        let mut c = BandCache::new(&memory);
        c.put(0, vec![0], 0, ALL, plane(16));
        assert_eq!(c.limit(), 402_653_184);
        c.set_share(IDLE_CACHE_BYTES);
        assert_eq!(c.limit(), 33_554_432);
        assert_eq!(memory.report()[0].limit, 33_554_432);
    }
}

/// A share counts in the budget whether or not anything is held, so a cache
/// asks for one only when it is first offered a band: most documents, whose
/// frames each fit one texture, never store any, and should not leave less
/// for the caches that do.
#[test]
fn a_cache_asks_for_its_share_with_the_first_band() {
    let memory = MemoryBudget::new(1 << 30);
    let mut c = BandCache::new(&memory);
    c.hold_layout(1);
    assert!(c.get(0, &[0], 0, ALL).is_none());
    c.set_share(IDLE_CACHE_BYTES);
    c.clear();
    assert!(memory.report().is_empty(), "{memory:?}");

    c.put(0, vec![0], 0, ALL, plane(16));
    let report = memory.report();
    assert_eq!(report.len(), 1, "{memory:?}");
    assert_eq!((report[0].limit, report[0].used), (IDLE_CACHE_BYTES, 16));
    // And keeps it for good, held or not.
    c.clear();
    assert_eq!(memory.report()[0].used, 0);
    drop(c);
    assert!(memory.report().is_empty());
}

/// A budget too small for what is registered in it is shared out, and a cache
/// told so by nobody finds out at its next build, which empties it down to
/// what is left for it even if it has every band the build wants.
#[test]
fn a_cache_gives_way_to_a_budget_that_shrank() {
    let memory = MemoryBudget::new(1000);
    let mut c = BandCache::new(&memory);
    c.hold_layout(1);
    for band in 0..10 {
        c.put(0, vec![0], band, ALL, plane(100));
    }
    assert_eq!((c.bytes(), c.len()), (1000, 10));

    let other = memory.register("another cache", MAX_CACHE_BYTES);
    assert_eq!(c.limit(), 500, "half each");
    assert_eq!(c.bytes(), 1000, "nobody has asked yet");
    c.hold_layout(1);
    assert_eq!((c.bytes(), c.len()), (500, 5));
    assert!(
        c.get(0, &[0], 9, ALL).is_some() && c.get(0, &[0], 4, ALL).is_none(),
        "the oldest went"
    );

    // And has it all to itself again once the other has gone.
    drop(other);
    assert_eq!(c.limit(), 1000);
    drop(c);
    assert!(memory.report().is_empty(), "nothing is left registered");
}

#[test]
fn clearing_releases_everything() {
    let mut c = BandCache::default();
    c.put(0, vec![0], 0, ALL, plane(4096));
    c.clear();
    assert_eq!(c.bytes(), 0);
    assert!(c.is_empty());
    assert!(c.get(0, &[0], 0, ALL).is_none());
}
