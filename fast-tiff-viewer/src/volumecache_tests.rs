//! The kept volumes on their own: what is kept, what is let go of first,
//! the account they are charged to, and the generations they are of. What
//! the 3D view does with them is in `sync_tests.rs`.

use super::*;
use crate::volume::BuildStats;
use scivis_render::pack::{TexelFormat, VolumeLayout};

/// A volume of `dims` voxels of one 8-bit channel, every level and brick
/// maximum there and zero.
fn volume(dims: (u32, u32, u32)) -> Arc<PackedVolume> {
    let layout = VolumeLayout::new(dims, 1, TexelFormat::Unorm8);
    let mut volume = PackedVolume::new(layout.clone());
    volume.levels = (0..layout.textures.len())
        .map(|t| {
            (0..layout.levels)
                .map(|level| vec![0; layout.level_bytes(t, level)])
                .collect()
        })
        .collect();
    let (bx, by, bz) = volume.bricks.dims;
    volume.bricks.max = vec![vec![0.0; (bx * by * bz) as usize]; layout.channels];
    volume.check().expect("as finish() leaves it");
    Arc::new(volume)
}

/// What one [`volume`] of the tests' size is charged.
fn one() -> u64 {
    held_bytes(&volume(DIMS))
}

const DIMS: (u32, u32, u32) = (64, 64, 16);

/// Kept volumes charged to a budget of `volumes` of the tests' size, and the
/// budget.
fn cache_of(volumes: f64) -> (VolumeCache, MemoryBudget) {
    let memory = MemoryBudget::new((one() as f64 * volumes) as u64);
    (VolumeCache::new(&memory), memory)
}

/// What the cache holds the volume of timepoint `time` of, in generation 1.
fn held(cache: &VolumeCache, time: usize) -> Option<Arc<PackedVolume>> {
    cache.get(1, time)
}

#[test]
fn a_volume_kept_is_the_one_found() {
    let (cache, _) = cache_of(10.0);
    let v = volume(DIMS);
    assert!(held(&cache, 0).is_none());
    cache.keep(1, 0, &v, 4);
    let found = held(&cache, 0).expect("kept");
    assert!(Arc::ptr_eq(&found, &v), "the same volume, not a copy");
    assert!(held(&cache, 1).is_none(), "of its timepoint only");
    assert!(cache.get(2, 0).is_none(), "of its generation only");
    let stats = cache.stats();
    assert_eq!((stats.hits, stats.misses, stats.kept), (1, 3, 1));
}

#[test]
fn the_least_recently_used_goes_first() {
    // Room for two and a half.
    let (cache, _) = cache_of(2.5);
    for t in 0..2 {
        cache.keep(1, t, &volume(DIMS), 8);
    }
    // Timepoint 0 shown again: 1 is now the least recently used.
    assert!(held(&cache, 0).is_some());
    cache.keep(1, 2, &volume(DIMS), 8);
    assert_eq!(cache.times(), [0, 2]);
    let (limit, used) = cache.account().expect("open");
    assert_eq!(used, 2 * one());
    assert!(used <= limit);
    assert_eq!(cache.stats().evicted, 1);
}

#[test]
fn a_volume_kept_again_is_not_charged_twice() {
    let (cache, _) = cache_of(10.0);
    let v = volume(DIMS);
    cache.keep(1, 0, &v, 4);
    cache.keep(1, 1, &volume(DIMS), 4);
    cache.keep(1, 0, &v, 4);
    assert_eq!(cache.times(), [1, 0], "made the most recently used");
    assert_eq!(cache.account().unwrap().1, 2 * one());
    assert_eq!(cache.stats().kept, 2);
}

#[test]
fn while_a_movie_plays_only_what_there_is_room_for_is_kept() {
    let (cache, _) = cache_of(2.5);
    cache.set_use(VolumeUse::Playing);
    // A loop of five timepoints, twice round: the first two are kept, and
    // found the second time round; the others are not, and let none go.
    for _ in 0..2 {
        for t in 0..5 {
            if held(&cache, t).is_none() {
                cache.keep(1, t, &volume(DIMS), 5);
            }
        }
    }
    assert_eq!(cache.times(), [0, 1]);
    let stats = cache.stats();
    assert_eq!((stats.hits, stats.declined, stats.evicted), (2, 6, 0));

    // Stopped: the least recently used goes for the newest.
    cache.set_use(VolumeUse::Browsing);
    cache.keep(1, 4, &volume(DIMS), 5);
    assert_eq!(cache.times(), [1, 4]);
}

#[test]
fn a_volume_larger_than_the_account_is_not_kept() {
    let (cache, _) = cache_of(0.5);
    cache.keep(1, 0, &volume(DIMS), 1);
    assert!(cache.times().is_empty());
    assert_eq!(cache.stats().declined, 1);
    assert_eq!(cache.held_bytes(), 0);
}

#[test]
fn the_share_is_a_volume_a_timepoint_up_to_its_most() {
    let memory = MemoryBudget::default();
    let cache = VolumeCache::new(&memory);
    assert!(memory.report().is_empty(), "nothing asked before a volume");
    cache.keep(1, 0, &volume(DIMS), 3);
    let report = memory.report();
    assert_eq!(report.len(), 1);
    assert_eq!(report[0].name, "kept volumes");
    assert_eq!((report[0].limit, report[0].used), (3 * one(), one()));

    // A stack of more timepoints than the most allows asks for the most,
    // in whole volumes.
    let cache = VolumeCache::new(&memory);
    let timepoints = (KEPT_VOLUME_BYTES / one()) as usize + 10;
    cache.keep(1, 0, &volume(DIMS), timepoints);
    let whole = KEPT_VOLUME_BYTES / one() * one();
    assert_eq!(cache.account().unwrap().0, whole);
}

#[test]
fn the_volumes_share_what_the_bands_leave_with_the_planes() {
    let memory = MemoryBudget::new(10 * one());
    let _bands = memory.register("bands", 4 * one());
    let _planes = memory.register_leftover("decoded planes", 6 * one());
    let cache = VolumeCache::new(&memory);
    // Six left, asked for six by each: three each.
    cache.keep(1, 0, &volume(DIMS), 6);
    assert_eq!(cache.account().unwrap().0, 3 * one());
}

#[test]
fn a_newer_generation_lets_go_of_the_older_and_closes_the_account() {
    let (cache, memory) = cache_of(10.0);
    let v = volume(DIMS);
    cache.keep(1, 0, &v, 4);
    cache.keep(1, 1, &volume(DIMS), 4);
    cache.retire_before(1);
    assert_eq!(cache.times(), [0, 1], "the generation stands");

    cache.retire_before(2);
    assert!(cache.times().is_empty());
    assert!(cache.account().is_none());
    assert!(memory.report().is_empty(), "the account closed");
    assert_eq!(Arc::strong_count(&v), 1, "let go of");
    assert_eq!(cache.stats().evicted, 2);

    // A build of the generation left that finishes after is not kept, and
    // a look under it finds nothing.
    cache.keep(1, 0, &v, 4);
    assert!(cache.times().is_empty());
    assert!(cache.get(1, 0).is_none());
    // One of the new generation is.
    cache.keep(2, 0, &v, 4);
    assert!(cache.get(2, 0).is_some());
}

#[test]
fn a_look_under_a_newer_generation_lets_go_of_the_older() {
    let (cache, _) = cache_of(10.0);
    cache.keep(1, 0, &volume(DIMS), 4);
    assert!(cache.get(3, 0).is_none());
    assert!(cache.times().is_empty());
    assert!(cache.account().is_none());
}

#[test]
fn only_full_volumes_are_kept_from_what_is_built() {
    let (cache, _) = cache_of(10.0);
    let built = |v: &Arc<PackedVolume>| BuiltVolume {
        packed: (**v).clone(),
        stats: BuildStats::default(),
    };
    let v = volume(DIMS);
    let landed = cache.deposit((1, 0, Level::Preview), built(&v), 4);
    assert!(landed.stats.is_some());
    assert!(cache.times().is_empty(), "a preview is not kept");
    let landed = cache.deposit((1, 0, Level::Full), built(&v), 4);
    let found = held(&cache, 0).expect("kept");
    assert!(Arc::ptr_eq(&found, &landed.packed), "handed on as kept");
}

#[test]
fn a_lower_total_is_trimmed_to() {
    let (cache, memory) = cache_of(4.5);
    for t in 0..4 {
        cache.keep(1, t, &volume(DIMS), 4);
    }
    assert_eq!(cache.times().len(), 4);
    memory.set_total(2 * one());
    cache.trim();
    assert_eq!(cache.times(), [2, 3]);
    let (limit, used) = cache.account().unwrap();
    assert!(used <= limit);
}

#[test]
fn cleared_it_holds_nothing_and_asks_nothing() {
    let (cache, memory) = cache_of(10.0);
    cache.keep(1, 0, &volume(DIMS), 4);
    assert_eq!(cache.held_bytes(), one());
    cache.clear();
    assert_eq!(cache.held_bytes(), 0);
    assert!(memory.report().is_empty());
    // Kept again from the next volume, of the same generation.
    cache.keep(1, 1, &volume(DIMS), 4);
    assert_eq!(cache.times(), [1]);
}

#[test]
fn a_builder_holds_no_document_s_volumes() {
    let (cache, _) = cache_of(10.0);
    let weak = cache.weak();
    let v = volume(DIMS);
    let built = || BuiltVolume {
        packed: (*v).clone(),
        stats: BuildStats::default(),
    };
    weak.deposit((1, 0, Level::Full), built(), 4);
    assert_eq!(cache.times(), [0]);
    drop(cache);
    // The document gone, what is built is handed on and kept nowhere.
    let landed = weak.deposit((1, 1, Level::Full), built(), 4);
    assert_eq!(Arc::strong_count(&landed.packed), 1);
}

/// Only whole volumes are of use: the volumes' share is the least that
/// gives as many as their claim would, and the part of one over goes to the
/// decoded planes.
#[test]
fn the_part_of_a_volume_over_goes_to_the_planes() {
    let v = one();
    let memory = MemoryBudget::new(3 * v);
    let planes = memory.register_leftover("decoded planes", 2 * v);
    let cache = VolumeCache::new(&memory);
    // A claim of eight against the planes' two, of three: 2.4 volumes, two
    // of them whole. The planes had 0.6 of a volume; now they have one.
    for t in 0..3 {
        cache.keep(1, t, &volume(DIMS), 8);
    }
    assert_eq!(cache.times(), [1, 2]);
    assert_eq!(cache.account(), Some((2 * v, 2 * v)));
    assert_eq!(planes.limit(), v);
}

/// A volume declined, larger than the account may hold, leaves no account
/// open: one with nothing in it would cut the decoded planes' limit for
/// nothing, for as long as the document is open.
#[test]
fn a_volume_declined_leaves_no_account_open() {
    let big = volume((64, 64, 64));
    let b = held_bytes(&big);
    let memory = MemoryBudget::new(b);
    let planes = memory.register_leftover("decoded planes", b);
    let cache = VolumeCache::new(&memory);
    // Four timepoints: the volumes ask for 4b, the planes b, of b: the
    // volumes may hold 0.8b, less than one.
    cache.keep(1, 0, &big, 4);
    assert_eq!(cache.stats().declined, 1);
    assert!(cache.times().is_empty());
    assert_eq!(planes.limit(), b, "{:?}", memory.report());
    cache.clear();
    assert_eq!(planes.limit(), b);
    assert_eq!(memory.report().len(), 1, "{:?}", memory.report());
}

/// The total lowered so far that every volume is let go of: the account
/// closes with the last.
#[test]
fn a_cache_trimmed_empty_closes_its_account() {
    let (cache, memory) = cache_of(4.5);
    for t in 0..4 {
        cache.keep(1, t, &volume(DIMS), 4);
    }
    memory.set_total(0);
    cache.trim();
    assert!(cache.times().is_empty());
    assert!(cache.account().is_none());
    assert!(memory.report().is_empty(), "{:?}", memory.report());
}

/// Out of the 3D view the volumes give way to the decoded planes: they
/// claim no more than they hold, and keep what fits beside the planes'
/// whole share, the least recently used going first, so the planes have
/// the limit they had before any volume. One built meanwhile is kept only
/// where there is room for it there. Back in 3D, they claim again what
/// they have a use for.
#[test]
fn out_of_3d_the_volumes_give_way_to_the_planes() {
    let v = one();
    // Five volumes' worth; the planes ask for two of them.
    let memory = MemoryBudget::new(5 * v);
    let planes = memory.register_leftover("decoded planes", 2 * v);
    let cache = VolumeCache::new(&memory);
    // In 3D, a claim of eight against two: four fifths of five, four.
    for t in 0..4 {
        cache.keep(1, t, &volume(DIMS), 8);
    }
    assert_eq!(cache.times(), [0, 1, 2, 3]);
    assert_eq!(planes.limit(), v);

    cache.set_use(VolumeUse::Away);
    cache.trim();
    assert_eq!(cache.times(), [1, 2, 3], "what fits beside the planes' two");
    assert_eq!(planes.limit(), 2 * v, "as before any volume");
    cache.keep(1, 4, &volume(DIMS), 8);
    assert_eq!(cache.times(), [1, 2, 3], "no room for another");
    assert_eq!(cache.stats().declined, 1);
    cache.trim();
    assert_eq!(planes.limit(), 2 * v);

    cache.set_use(VolumeUse::Browsing);
    cache.trim();
    assert_eq!(cache.times(), [1, 2, 3]);
    cache.keep(1, 4, &volume(DIMS), 8);
    assert_eq!(cache.times(), [1, 2, 3, 4]);
    assert_eq!(planes.limit(), v);
}

/// Whether a volume finished now would be kept is what keeping it would
/// say: where nothing plays, the least recently used goes for it; while a
/// movie plays, only room beside those held will do.
#[test]
fn a_volume_would_be_kept_where_a_keep_would_keep_it() {
    let (cache, _) = cache_of(2.5);
    assert!(cache.would_keep(), "nothing held: the keep says");
    cache.keep(1, 0, &volume(DIMS), 5);
    cache.keep(1, 1, &volume(DIMS), 5);
    assert!(
        cache.would_keep(),
        "the least recently used would go for it"
    );
    cache.set_use(VolumeUse::Playing);
    assert!(!cache.would_keep(), "no room beside those held");
    cache.keep(1, 2, &volume(DIMS), 5);
    assert_eq!(cache.times(), [0, 1]);
}

/// The next timepoint a movie lacks, round a stack of thousands with all but
/// two held: found in a pass over each, where asking of every timepoint in
/// turn whether it was held took the two multiplied.
#[test]
fn the_next_timepoint_lacking_is_found_round_the_stack() {
    const N: usize = 4096;
    let (cache, _) = cache_of(N as f64 + 1.0);
    let v = volume(DIMS);
    for t in (0..N).filter(|&t| t != 7 && t != 4000) {
        cache.keep(1, t, &v, N);
    }
    assert_eq!(cache.times().len(), N - 2, "all kept");
    assert_eq!(cache.next_missing_after(1, 10, N), Some(4000));
    assert_eq!(
        cache.next_missing_after(1, 4000, N),
        Some(7),
        "round the end"
    );
    assert_eq!(cache.next_missing_after(1, 3, N), Some(7));
    assert_eq!(
        cache.next_missing_after(2, 3, N),
        Some(4),
        "none held of another generation"
    );
    cache.keep(1, 7, &v, N);
    assert_eq!(
        cache.next_missing_after(1, 4000, N),
        None,
        "all others held"
    );
    assert_eq!(cache.next_missing_after(1, 0, 1), None, "a stack of one");
    assert_eq!(cache.walks(), 6);
}
