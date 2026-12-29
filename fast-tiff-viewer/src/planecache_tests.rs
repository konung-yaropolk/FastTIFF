//! The plane cache on its own: what it keeps, what it gives back, and what
//! it lets go of. How the views use it is tested with the sync
//! (`sync_tests.rs`).

use super::*;
use crate::prefetch::Decoded;
use scivis_render::ChannelKind;

/// The key of IFD `ifd` read as a 16-bit channel under layout `layout`.
fn key(layout: u64, ifd: usize) -> PlaneKey {
    PlaneKey {
        layout,
        ifd,
        plane: 0,
        kind: ChannelKind::Int16,
    }
}

/// A 16-bit plane of `n` samples of `v`: `2 * n` bytes.
fn plane(n: usize, v: u16) -> Decoded {
    Decoded::U16(vec![v; n])
}

fn first(p: &Decoded) -> u16 {
    match p {
        Decoded::U16(v) => v[0],
        _ => panic!("a 16-bit plane"),
    }
}

/// A plane kept is found by its key, and nothing else is; nothing is asked
/// of the budget until a plane is kept.
#[test]
fn a_plane_kept_is_found_by_its_key() {
    let memory = MemoryBudget::new(1 << 20);
    let cache = PlaneCache::new(&memory);
    assert!(cache.get(&key(1, 0)).is_none());
    assert!(
        memory.report().is_empty(),
        "nothing kept, nothing asked for"
    );

    assert!(
        cache.keep(key(1, 0), plane(100, 7)).is_none(),
        "room for it"
    );
    assert_eq!(first(&cache.get(&key(1, 0)).expect("kept")), 7);
    assert!(cache.get(&key(1, 1)).is_none(), "another IFD");
    let report = memory.report();
    assert_eq!(report.len(), 1);
    assert_eq!(report[0].name, "decoded planes");
    assert_eq!(report[0].used, 200);
    let stats = cache.stats();
    assert_eq!((stats.hits, stats.misses, stats.kept), (1, 1, 1));
}

/// Over its account, the least recently used goes first, and its buffer
/// comes back for the next decode: a stream of planes allocates nothing
/// once the account is full.
#[test]
fn over_its_account_the_least_recently_used_goes_and_its_buffer_comes_back() {
    // Room for three planes of 100 samples.
    let memory = MemoryBudget::new(600);
    let cache = PlaneCache::new(&memory);
    for ifd in 0..3 {
        assert!(cache.keep(key(1, ifd), plane(100, ifd as u16)).is_none());
    }
    // A look at the first makes the second the least recently used.
    assert!(cache.get(&key(1, 0)).is_some());
    let back = cache.keep(key(1, 3), plane(100, 3)).expect("one let go of");
    assert_eq!(first(&back), 1, "the least recently used");
    assert!(cache.get(&key(1, 1)).is_none());
    for ifd in [0, 2, 3] {
        assert!(cache.get(&key(1, ifd)).is_some(), "{ifd}");
    }
    assert_eq!(cache.used(), 600);

    // A plane another reader still holds goes too, but its buffer stays
    // with that reader.
    let held = cache.peek(&key(1, 0)).expect("kept");
    assert!(cache.keep(key(1, 4), plane(100, 4)).is_none());
    assert_eq!(first(&held), 0);
    assert!(cache.get(&key(1, 0)).is_none());
}

/// A peek leaves the order as it was: a reader of every plane does not make
/// the view's frames look recent.
#[test]
fn a_peek_does_not_make_a_plane_recent() {
    let memory = MemoryBudget::new(400);
    let cache = PlaneCache::new(&memory);
    for ifd in 0..2 {
        cache.keep(key(1, ifd), plane(100, ifd as u16));
    }
    assert!(cache.peek(&key(1, 0)).is_some());
    let back = cache.keep(key(1, 2), plane(100, 2)).expect("one let go of");
    assert_eq!(first(&back), 0, "still the least recently used");
}

/// A plane is not kept when it could not stay: larger than the account, of
/// a layout older than one already seen, or holding nothing. It comes back.
#[test]
fn a_plane_that_cannot_stay_comes_back() {
    let memory = MemoryBudget::new(100);
    let cache = PlaneCache::new(&memory);
    let back = cache.keep(key(1, 0), plane(100, 9)).expect("too large");
    assert_eq!(first(&back), 9);
    assert_eq!(cache.len(), 0);

    let cache = PlaneCache::new(&MemoryBudget::default());
    assert!(cache.keep(key(5, 0), plane(10, 1)).is_none());
    let back = cache
        .keep(key(4, 0), plane(10, 2))
        .expect("an older layout");
    assert_eq!(first(&back), 2);
    let back = cache
        .keep(key(5, 1), Decoded::empty())
        .expect("nothing in it");
    assert_eq!(back.held_bytes(), 0);
    assert_eq!(cache.len(), 1);
}

/// The first plane asked for or kept under a newer channel layout empties
/// the cache of the older one's: they are of planes no channel reads now.
#[test]
fn a_newer_layout_lets_go_of_the_planes_of_the_older() {
    let memory = MemoryBudget::new(1 << 20);
    let cache = PlaneCache::new(&memory);
    for ifd in 0..3 {
        cache.keep(key(1, ifd), plane(100, 0));
    }
    assert!(
        cache.get(&key(2, 0)).is_none(),
        "the same IFD, another layout"
    );
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.used(), 0);
    // And a reader still on the older layout finds nothing, and empties
    // nothing.
    cache.keep(key(2, 0), plane(100, 0));
    assert!(cache.get(&key(1, 0)).is_none());
    assert_eq!(cache.len(), 1);
}

/// A total lowered after the planes were kept is honoured on the next
/// lookup, without waiting for another plane to be kept.
#[test]
fn a_lower_total_is_honoured_on_the_next_lookup() {
    let memory = MemoryBudget::new(1 << 20);
    let cache = PlaneCache::new(&memory);
    for ifd in 0..4 {
        cache.keep(key(1, ifd), plane(100, 0));
    }
    memory.set_total(400);
    assert!(cache.get(&key(1, 3)).is_some(), "the most recent stays");
    assert_eq!(cache.len(), 2);
    assert!(cache.used() <= 400);
}

/// The share asked for is the cache's own; a budget with less to give cuts
/// it, and one with no total gives all of it.
#[test]
fn the_cache_asks_for_its_share() {
    let memory = MemoryBudget::default();
    let cache = PlaneCache::new(&memory);
    cache.keep(key(1, 0), plane(1, 0));
    assert_eq!(memory.report()[0].limit, PLANE_CACHE_BYTES);
}

/// Its account is of what the other caches' shares leave: it has what they
/// do not ask for, and cuts none of them. At the desktop's least budget,
/// the bands keep all 416 MiB the window being looked at needs.
#[test]
fn the_cache_has_what_the_other_caches_leave() {
    use crate::bandcache::{IDLE_CACHE_BYTES, MAX_CACHE_BYTES};
    const MIB: u64 = 1 << 20;
    let memory = MemoryBudget::new(512 * MIB);
    let bands = memory.register("decoded bands", MAX_CACHE_BYTES);
    let idle = memory.register("decoded bands", IDLE_CACHE_BYTES);
    let cache = PlaneCache::new(&memory);
    assert!(cache.keep(key(1, 0), plane(1, 0)).is_none());
    let report = memory.report();
    let limits: Vec<u64> = report.iter().map(|a| a.limit).collect();
    assert_eq!(limits, [384 * MIB, 32 * MIB, 96 * MIB]);
    assert_eq!(report[2].name, "decoded planes");
    drop((bands, idle));
    assert_eq!(memory.report()[0].limit, 512 * MIB, "theirs too, once gone");
}

/// Emptied for a volume short of RAM: nothing held, nothing charged, and
/// nothing found; the layout it was of stays the newest.
#[test]
fn a_cache_emptied_holds_and_finds_nothing() {
    let memory = MemoryBudget::new(1 << 20);
    let cache = PlaneCache::new(&memory);
    for ifd in 0..3 {
        cache.keep(key(2, ifd), plane(100, 0));
    }
    cache.clear();
    assert_eq!((cache.len(), cache.used()), (0, 0));
    assert_eq!(memory.report()[0].used, 0);
    assert!(cache.get(&key(2, 0)).is_none());
    assert!(!cache.holds_all(&[key(2, 1)]));
    assert_eq!(cache.stats().evicted, 3);
    let back = cache
        .keep(key(1, 0), plane(10, 4))
        .expect("an older layout");
    assert_eq!(first(&back), 4);
    assert!(cache.keep(key(2, 0), plane(10, 5)).is_none());
    assert_eq!(first(&cache.get(&key(2, 0)).expect("kept again")), 5);
}

/// While playback is behind, a plane is kept only in exchange for one let
/// go of: not while the account has room, which would leave the next decode
/// to allocate, and not where the plane to go is held by another reader,
/// whose buffer would not come back. Kept, the buffer of the one let go of
/// comes back. The same plane kept again is its own exchange.
#[test]
fn behind_a_plane_is_kept_only_in_exchange() {
    // Room for three planes of 100 samples.
    let memory = MemoryBudget::new(600);
    let cache = PlaneCache::new(&memory);
    cache.set_keeping(Keeping::InExchange);
    let back = cache
        .keep(key(1, 0), plane(100, 0))
        .expect("room: declined");
    assert_eq!(first(&back), 0);
    assert_eq!((cache.len(), cache.stats().declined), (0, 1));

    cache.set_keeping(Keeping::Always);
    for ifd in 0..3 {
        assert!(cache.keep(key(1, ifd), plane(100, ifd as u16)).is_none());
    }
    cache.set_keeping(Keeping::InExchange);
    let back = cache.keep(key(1, 3), plane(100, 3)).expect("one let go of");
    assert_eq!(first(&back), 0, "the least recently used, in exchange");
    assert_eq!(cache.len(), 3);
    assert!(cache.get(&key(1, 3)).is_some());

    // The least recently used (1) held by a reader: declined.
    let held = cache.peek(&key(1, 1)).expect("kept");
    let back = cache.keep(key(1, 4), plane(100, 4)).expect("declined");
    assert_eq!(first(&back), 4);
    assert!(cache.get(&key(1, 1)).is_some());
    drop(held);

    // Kept again under its own key: its old buffer comes back.
    let back = cache.keep(key(1, 3), plane(100, 30)).expect("its own");
    assert_eq!(first(&back), 3);
    assert_eq!(first(&cache.get(&key(1, 3)).expect("kept")), 30);
    assert_eq!(cache.stats().declined, 2);
}

/// No plane kept under one channel layout is served under another, nor any
/// kept under the older once a newer one has been asked for: the same IFD
/// read as the red of an RGB layout and as a plain intensity under the
/// next is two planes.
#[test]
fn no_plane_of_one_layout_is_served_under_another() {
    let cache = PlaneCache::new(&MemoryBudget::default());
    let rgb = |ifd, plane| PlaneKey {
        layout: 7,
        ifd,
        plane,
        kind: ChannelKind::Int8,
    };
    for p in 0..3 {
        cache.keep(rgb(0, p), Decoded::U8(vec![p as u8 + 1; 10]));
    }
    let gray = PlaneKey {
        layout: 8,
        ..rgb(0, 0)
    };
    assert!(cache.get(&gray).is_none(), "the same IFD and plane");
    assert_eq!(cache.len(), 0);
    cache.keep(gray, Decoded::U8(vec![9; 10]));
    for p in 0..3 {
        assert!(cache.get(&rgb(0, p)).is_none(), "the older layout's");
        assert!(cache.keep(rgb(0, p), Decoded::U8(vec![1; 10])).is_some());
    }
    assert_eq!(cache.len(), 1);
}

/// Many small planes: every one is found, the order is kept, and the least
/// recently used is let go of first, however many are held.
#[test]
fn many_planes_keep_their_order() {
    const N: usize = 20_000;
    let memory = MemoryBudget::new(N as u64 * 2);
    let cache = PlaneCache::new(&memory);
    for ifd in 0..N {
        assert!(cache.keep(key(1, ifd), plane(1, ifd as u16)).is_none());
    }
    // Every other one looked at: the rest are now the least recent.
    for ifd in (0..N).step_by(2) {
        assert!(cache.get(&key(1, ifd)).is_some());
    }
    for i in 0..N / 2 {
        let back = cache
            .keep(key(1, N + i), plane(1, 0))
            .expect("one let go of");
        assert_eq!(first(&back), (2 * i + 1) as u16, "{i}");
    }
    let held: Vec<PlaneKey> = (0..N).step_by(2).map(|ifd| key(1, ifd)).collect();
    assert!(cache.holds_all(&held));
    assert_eq!(cache.len(), N);
}
