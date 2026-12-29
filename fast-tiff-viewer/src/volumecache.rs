//! Built 3D volumes, kept per timepoint, so that each timepoint of a 4D
//! stack is built only once.
//!
//! A 4D stack is shown in the 3D view a timepoint at a time, and each
//! timepoint's volume was built from its planes when it came on show:
//! every one of them decoded and averaged down, a quarter of a second or
//! more for 64 planes of 1024 x 1024 in two channels. A movie played round
//! again, a scrub back over timepoints just seen, the 2D view and back: each
//! built every timepoint anew, though its volume was in memory a moment
//! before, and was dropped once it was on the GPU. This keeps the full
//! volumes built, up to an account of the viewer's one memory budget
//! ([`Viewer::set_memory_budget`](crate::Viewer::set_memory_budget)), so a
//! timepoint whose volume is here is one upload, refilling the textures the
//! volume up was in, and no build.
//!
//! # What is kept, and when
//!
//! Full volumes only ([`Level::Full`]): a coarse preview is a placeholder
//! for one, and is never kept as one. Each is kept by the build that made
//! it, as it finishes: the background builder's, before it publishes the
//! volume, and the one stepped on the interface thread where there are no
//! threads. So a build the view has stopped waiting for, of a timepoint
//! the movie has played on from, is kept for when its timepoint comes back,
//! where it used to be dropped unclaimed. While a movie plays a stack with
//! no previews, the full build under way when the clock moves on is
//! finished first, not given up for the next timepoint's (see
//! `sync::sync_volume`): each round of the movie builds timepoints the one
//! before did not, until all that fit are kept. The volume moves in whole,
//! an `Arc`, and is never copied: the view hands the same one to the
//! renderer.
//!
//! The least recently used goes first, to make room, except while a movie
//! plays ([`VolumeUse::Playing`]). A movie goes round its timepoints in
//! order, and the volume least recently shown is the one it wants next;
//! with more timepoints than the account holds, letting it go for the
//! newest would leave none for the next round to find. So while one plays a
//! volume is kept only where there is room for it beside those held: as
//! many timepoints as fit, built once, where the least-recently-used rule
//! finds none. The next round finds those the clock lands on: all of them
//! where the builds keep up with it, as at 3 frames a second on the stack
//! measured below ([`KEPT_VOLUME_BYTES`]), and ten to twelve of thirteen at
//! 10, where the clock passes some while the view shows a volume built.
//! A build under way when a kept volume lands in its place, which the view
//! will not show now, is stopped unless it is worth finishing: there is room
//! to keep it, or its timepoint is the next the movie lacks, which takes it
//! when it is on show (see `sync::kept_volume`).
//!
//! Stepping through the timepoints by hand, with nothing playing, keeps to
//! the least-recently-used rule: one stepped forward and back again finds
//! those just seen, which the movie's rule would have let go of first. Its
//! worst case is a sweep forward, round and round, through more timepoints
//! than fit: each is let go of just before its turn comes again, and none
//! is found. On the stack measured, 20 timepoints swept through twice with
//! 13 held: the second round built every one again, as fast as with no
//! volumes kept, and the volumes held 3.5 GiB more of private memory
//! meanwhile (4.4 GiB against 0.9).
//!
//! # Which volumes
//!
//! A volume is known by its timepoint and the generation it was built in
//! ([`VolumeResidency::generation`](crate::residency::VolumeResidency)): a
//! generation fixes the channel layout, the reduction and the texel format,
//! and moves with any of them, so a volume of another is never shown. Only
//! the newest generation's are held. The first volume kept or looked for
//! under a newer one lets go of the rest, as does the sync, at its top,
//! once the residency has moved on (a layout changed, a new VRAM limit
//! the volume no longer fits, an upload out of GPU memory rebuilt smaller):
//! [`retire_before`](VolumeCache::retire_before). Generations only move
//! forward, so a build of an older one that finishes after is not kept.
//!
//! # What it may hold
//!
//! Its account is a leftover one
//! ([`MemoryBudget::register_leftover`]): of what the ordinary accounts'
//! shares leave (the decoded bands'), shared with the decoded planes' in
//! proportion where that is short, and it never cuts the bands. In the 3D
//! view its claim is what it has a use for: a volume for every timepoint of
//! the stack, of the size the generation builds, up to
//! [`KEPT_VOLUME_BYTES`]. Only whole volumes are of use, so its share is
//! the least that gives as many as that claim would
//! ([`Account::set_share_in_units`]), and the part of a volume over goes to
//! the planes. Out of the 3D view ([`VolumeUse::Away`]) the volumes claim
//! no more than they hold, and give way: they keep what fits beside the
//! planes' whole share, the least recently used going first, so the 2D
//! view's plane cache is as large as it was before 3D, and a return to 3D
//! finds what is left.
//!
//! The account is opened with the first volume kept, so a document never
//! shown in 3D asks nothing of the budget, and closed whenever the cache
//! holds nothing: emptied, a generation left, every volume let go of to
//! make room, or the first volume declined. The cache is held to it at
//! every sync ([`trim`](VolumeCache::trim)).
//!
//! A volume let go of is freed on a thread of its own, where there are
//! threads ([`let_go`]): a large one is some tens of milliseconds of
//! whichever thread drops it last.

use crate::volume::{let_go, BuildKey, BuiltVolume, Landed, Level};
use fast_tiff_lib::budget::{Account, MemoryBudget};
use scivis_render::pack::PackedVolume;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

/// The most the kept volumes ask of the memory budget, of what the decoded
/// bands leave: their share is a volume for every timepoint of the stack,
/// up to this ([module docs](self#what-it-may-hold)).
///
/// Measured on a 4D stack of 20 timepoints of 64 planes of 1024 x 1024 in
/// two 16-bit channels, LZW, 293 MiB a volume, on a desktop with 32 GB
/// (19 GiB free, so the app's budget of a quarter of that is 4.7 to 4.9
/// GiB), the decoded planes' account closed. Under this cap the volumes
/// hold thirteen timepoints: one of those shown again is 64 ms, its upload,
/// where its build was 300 ms, and a movie played at 10 frames a second
/// shows about 3 volumes a second the first time round, 4 the second and
/// 5.5 to 6.5 from then on. With a budget of 1.25 GiB, four are kept, and
/// the movie shows about 3.9 a second, little better than the 3.3 with
/// none kept. Uncapped, the volumes would have no more there: the budget is
/// what limits them. Where it has more, the cap leaves it to the rest;
/// where it has less, the volumes have four fifths of what the bands leave
/// and the decoded planes one, so the 2D view still has room for a scrub.
/// With the planes' account open as well, thirteen take a budget of 4.64
/// GiB or more.
///
/// An eighth of that in a browser: with the planes' 512 MiB the two shares
/// are then the tab's whole budget of 1 GiB, and a heap grown once is never
/// given back.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const KEPT_VOLUME_BYTES: u64 = 4 << 30;
#[cfg(target_arch = "wasm32")]
pub(crate) const KEPT_VOLUME_BYTES: u64 = 512 << 20;

/// How the kept volumes have been used since the document opened, for the
/// tests and the bench: what was looked for and found or not, and what was
/// kept and let go of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeptVolumeStats {
    /// Volumes looked for and found.
    pub hits: u64,
    /// Volumes looked for and not found: each a build asked for.
    pub misses: u64,
    /// Volumes kept.
    pub kept: u64,
    /// Volumes let go of: to stay within the account, or because the
    /// generation they were built in has been left.
    pub evicted: u64,
    /// Volumes built and not kept: larger than the account may hold, or,
    /// while a movie played or another view was on show, with no room for
    /// them beside those held.
    pub declined: u64,
}

/// What the view does with the kept volumes now, which decides what is
/// kept, what goes to make room, and what they ask of the budget; set at
/// every sync ([`VolumeCache::set_use`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum VolumeUse {
    /// The 3D view is on show, its time moved by hand or not at all: a
    /// volume built is kept, the least recently used going to make room.
    #[default]
    Browsing,
    /// A movie plays in the 3D view: a volume is kept only where there is
    /// room for it beside those held.
    Playing,
    /// Another view is on show: the volumes claim no more than they hold,
    /// keep what fits beside the other leftover accounts' whole shares (the
    /// decoded planes'), and a volume built meanwhile only where there is
    /// room for it there.
    Away,
}

impl VolumeUse {
    const ALL: [VolumeUse; 3] = [VolumeUse::Browsing, VolumeUse::Playing, VolumeUse::Away];
}

/// The kept volumes of one document; see the [module docs](self).
///
/// A handle: a clone is the same cache. The background builder keeps what
/// it builds in it through a [`WeakVolumeCache`]. A call takes a lock at
/// most, and none builds, copies or frees a volume under it.
#[derive(Clone)]
pub(crate) struct VolumeCache {
    shared: Arc<Shared>,
}

/// A handle on a document's kept volumes that does not keep them: what the
/// background builder keeps the volumes it builds through
/// ([`VolumeCache::weak`]). The builder's thread lets go of what it holds a
/// step after the document goes (see [`crate::worker`]); through this, the
/// volumes kept go with the document, not with the thread.
pub(crate) struct WeakVolumeCache(Weak<Shared>);

impl WeakVolumeCache {
    /// [`VolumeCache::deposit`], into the cache this is of while it is
    /// there; with the document gone, what was built is handed on and kept
    /// nowhere.
    pub(crate) fn deposit(&self, key: BuildKey, built: BuiltVolume, timepoints: usize) -> Landed {
        match self.0.upgrade() {
            Some(shared) => VolumeCache { shared }.deposit(key, built, timepoints),
            None => Landed {
                packed: Arc::new(built.packed),
                stats: Some(built.stats),
            },
        }
    }
}

struct Shared {
    /// The newest generation a volume was kept or looked for under, or the
    /// sync said was current: what lets [`VolumeCache::retire_before`] take
    /// no lock while the generation stands. `0` before any (generations
    /// start at 1).
    newest: AtomicU64,
    /// Whether anything is held: a cache that holds nothing is trimmed
    /// without a lock. The account is open while it is.
    held: AtomicBool,
    /// The [`VolumeUse`] the view said last, as its index in
    /// [`VolumeUse::ALL`].
    usage: AtomicU8,
    books: Mutex<Books>,
    /// What [`VolumeCache::walks`] counts.
    #[cfg(test)]
    walks: AtomicU64,
}

struct Books {
    /// The budget the volumes are charged to.
    memory: MemoryBudget,
    /// What they are charged to: open while anything is held, from the
    /// first volume kept.
    account: Option<Account>,
    /// What the volumes claim in the 3D view: a volume for every timepoint
    /// of the stack, up to [`KEPT_VOLUME_BYTES`]; as of the last kept.
    claim: u64,
    /// What one volume is charged, as of the last kept: those of a
    /// generation are all of a size.
    unit: u64,
    /// The generation every volume held was built in.
    generation: u64,
    /// The volumes held, the least recently used first.
    entries: Vec<Entry>,
    stats: KeptVolumeStats,
}

struct Entry {
    time: usize,
    volume: Arc<PackedVolume>,
    /// What it is charged: its textures' bytes and its brick maxima.
    bytes: u64,
}

/// What `volume` holds in RAM: every level of every texture, and its brick
/// maxima.
pub(crate) fn held_bytes(volume: &PackedVolume) -> u64 {
    let maxima: usize = volume.bricks.max.iter().map(Vec::len).sum();
    (volume.layout.total_bytes() as u64).saturating_add(maxima as u64 * 4)
}

impl VolumeCache {
    /// An empty cache charged to `memory`.
    pub(crate) fn new(memory: &MemoryBudget) -> Self {
        VolumeCache {
            shared: Arc::new(Shared {
                newest: AtomicU64::new(0),
                held: AtomicBool::new(false),
                usage: AtomicU8::new(0),
                books: Mutex::new(Books {
                    memory: memory.clone(),
                    account: None,
                    claim: 0,
                    unit: 0,
                    generation: 0,
                    entries: Vec::new(),
                    stats: KeptVolumeStats::default(),
                }),
                #[cfg(test)]
                walks: AtomicU64::new(0),
            }),
        }
    }

    /// A handle on this cache that does not keep it ([`WeakVolumeCache`]).
    pub(crate) fn weak(&self) -> WeakVolumeCache {
        WeakVolumeCache(Arc::downgrade(&self.shared))
    }

    /// Say what the view does with the volumes, as it does at every sync:
    /// see [`VolumeUse`]. What they hold is fitted to it at the next
    /// [`trim`](Self::trim). Takes no lock.
    pub(crate) fn set_use(&self, usage: VolumeUse) {
        let at = VolumeUse::ALL.iter().position(|&u| u == usage);
        self.shared
            .usage
            .store(at.unwrap_or(0) as u8, Ordering::Relaxed);
    }

    /// What [`set_use`](Self::set_use) said last.
    fn usage(&self) -> VolumeUse {
        let at = self.shared.usage.load(Ordering::Relaxed) as usize;
        VolumeUse::ALL.get(at).copied().unwrap_or_default()
    }

    /// The full volume of timepoint `time` built in generation
    /// `generation`, if it is held, made the most recently used. A look
    /// under a newer generation than any before lets go of every volume
    /// held ([`retire_before`](Self::retire_before)).
    pub(crate) fn get(&self, generation: u64, time: usize) -> Option<Arc<PackedVolume>> {
        self.retire_before(generation);
        let mut books = self.lock();
        let found = match books.generation == generation {
            true => books.entries.iter().position(|e| e.time == time),
            false => None,
        };
        let Some(at) = found else {
            books.stats.misses += 1;
            return None;
        };
        books.stats.hits += 1;
        let entry = books.entries.remove(at);
        let volume = Arc::clone(&entry.volume);
        books.entries.push(entry);
        Some(volume)
    }

    /// What a build `key` asked for made, `built`, for the view to hand to
    /// the renderer: kept here first where it is a full volume, as one of a
    /// stack of `timepoints` volumes ([`keep`](Self::keep)).
    pub(crate) fn deposit(&self, key: BuildKey, built: BuiltVolume, timepoints: usize) -> Landed {
        let (generation, time, level) = key;
        let packed = Arc::new(built.packed);
        if level == Level::Full {
            self.keep(generation, time, &packed, timepoints);
        }
        Landed {
            packed,
            stats: Some(built.stats),
        }
    }

    /// Keep `volume`, the full volume of timepoint `time` built in
    /// generation `generation`, one of a stack of `timepoints`, letting the
    /// least recently used go to make room for it in the 3D view where
    /// nothing plays. Not kept: one of a generation older than the newest,
    /// one held already (made the most recently used instead), one larger
    /// than the account may hold, and, while a movie plays or another view
    /// is on show, one there is no room for beside those held.
    pub(crate) fn keep(
        &self,
        generation: u64,
        time: usize,
        volume: &Arc<PackedVolume>,
        timepoints: usize,
    ) {
        self.retire_before(generation);
        let bytes = held_bytes(volume);
        let usage = self.usage();
        let mut books = self.lock();
        if books.generation != generation {
            return;
        }
        if let Some(at) = books.entries.iter().position(|e| e.time == time) {
            let entry = books.entries.remove(at);
            books.entries.push(entry);
            return;
        }
        books.claim = bytes
            .saturating_mul(timepoints.max(1) as u64)
            .min(KEPT_VOLUME_BYTES);
        books.unit = bytes;
        if books.account.is_none() {
            let account = books.memory.register_leftover("kept volumes", 0);
            books.account = Some(account);
        }
        if books.fits(usage, bytes) {
            if let Some(account) = &books.account {
                account.charge(bytes);
            }
            books.entries.push(Entry {
                time,
                volume: Arc::clone(volume),
                bytes,
            });
            books.stats.kept += 1;
        } else {
            books.stats.declined += 1;
        }
        // Declined, the room may have come down for those held, or there
        // may be none held, and no account to keep open.
        let gone = books.evict();
        self.shared
            .held
            .store(!books.entries.is_empty(), Ordering::Release);
        drop(books);
        gone.into_iter().for_each(let_go);
    }

    /// Whether a full volume of the size of those held, finished now, would
    /// be kept, for the view to know whether a build of one that nothing
    /// will show is worth finishing. Shapes the account as
    /// [`keep`](Self::keep) would. `true` where nothing is held: whether it
    /// fits at all is then the keep's to say.
    pub(crate) fn would_keep(&self) -> bool {
        if !self.shared.held.load(Ordering::Acquire) {
            return true;
        }
        let usage = self.usage();
        let books = self.lock();
        books.account.is_none() || books.fits(usage, books.unit)
    }

    /// Let go of every volume held of a generation older than `generation`,
    /// the one the view's residency is of now, and close the account: they
    /// will never be shown. Takes no lock while the generation stands.
    pub(crate) fn retire_before(&self, generation: u64) {
        if generation <= self.shared.newest.load(Ordering::Acquire) {
            return;
        }
        let mut books = self.lock();
        self.shared.newest.fetch_max(generation, Ordering::AcqRel);
        if books.generation >= generation {
            return;
        }
        books.generation = generation;
        let gone = books.empty();
        self.shared.held.store(false, Ordering::Release);
        drop(books);
        gone.into_iter().for_each(let_go);
    }

    /// Let the least recently used go until what is held is within the
    /// account again: for a limit that has come down since the last volume
    /// was kept, when another cache opened an account of its own or the
    /// total was lowered, and, out of the 3D view, until what is held fits
    /// beside the other leftover accounts' whole shares. The account's share
    /// is worked out again first, so one that the others' have left more
    /// room asks for it. Takes no lock when nothing is held.
    pub(crate) fn trim(&self) {
        if !self.shared.held.load(Ordering::Acquire) {
            return;
        }
        let usage = self.usage();
        let mut books = self.lock();
        let mut gone = Vec::new();
        loop {
            books.room(usage, 0);
            let evicted = books.evict();
            // Away, the claim is what is held, and comes down with it: so
            // does what it is given where the planes' share is short of room.
            let again = usage == VolumeUse::Away && !evicted.is_empty();
            gone.extend(evicted);
            if !again {
                break;
            }
        }
        self.shared
            .held
            .store(!books.entries.is_empty(), Ordering::Release);
        drop(books);
        gone.into_iter().for_each(let_go);
    }

    /// Let go of every volume held, and close the account: for a 3D volume
    /// that the RAM it is built in reduces.
    pub(crate) fn clear(&self) {
        let mut books = self.lock();
        let gone = books.empty();
        self.shared.held.store(false, Ordering::Release);
        drop(books);
        gone.into_iter().for_each(let_go);
    }

    /// Bytes held, charged to the account: RAM a new volume plan can count
    /// on, as the volumes of an older generation are let go of and those of
    /// the current one are of the size it plans again.
    pub(crate) fn held_bytes(&self) -> u64 {
        if !self.shared.held.load(Ordering::Acquire) {
            return 0;
        }
        self.lock().held()
    }

    /// The first timepoint after `from`, going forward round a stack of
    /// `timepoints` as a movie does, whose volume of generation
    /// `generation` is not held: the next a movie playing on from `from`
    /// asks to be built. `None` where every other one is held.
    ///
    /// A pass over the volumes held, under the lock, and one over the
    /// timepoints, off it: 7 us for 10000 timepoints all held, in a release
    /// build on an i9-9900. Asking of each timepoint in turn whether it was
    /// held took the two multiplied: 23 ms there, 64 ms for 16384.
    pub(crate) fn next_missing_after(
        &self,
        generation: u64,
        from: usize,
        timepoints: usize,
    ) -> Option<usize> {
        #[cfg(test)]
        self.shared.walks.fetch_add(1, Ordering::Relaxed);
        let n = timepoints.max(1);
        let mut held = vec![false; n];
        {
            let books = self.lock();
            if books.generation == generation {
                for entry in &books.entries {
                    if let Some(held) = held.get_mut(entry.time) {
                        *held = true;
                    }
                }
            }
        }
        let from = from % n;
        let after = held[from + 1..].iter().position(|&h| !h);
        match after {
            Some(at) => Some(from + 1 + at),
            None => held[..from].iter().position(|&h| !h),
        }
    }

    /// How many times [`next_missing_after`](Self::next_missing_after) has
    /// gone round the stack.
    #[cfg(test)]
    pub(crate) fn walks(&self) -> u64 {
        self.shared.walks.load(Ordering::Relaxed)
    }

    /// Whether any volume of generation `generation` is held.
    pub(crate) fn holds(&self, generation: u64) -> bool {
        if !self.shared.held.load(Ordering::Acquire) {
            return false;
        }
        let books = self.lock();
        books.generation == generation && !books.entries.is_empty()
    }

    /// How the cache has been used since it was made.
    pub(crate) fn stats(&self) -> KeptVolumeStats {
        self.lock().stats
    }

    /// The timepoints held, the least recently used first.
    #[cfg(test)]
    pub(crate) fn times(&self) -> Vec<usize> {
        self.lock().entries.iter().map(|e| e.time).collect()
    }

    /// What the account allows, and what is charged to it; `None` while it
    /// is closed.
    #[cfg(test)]
    pub(crate) fn account(&self) -> Option<(u64, u64)> {
        let books = self.lock();
        books.account.as_ref().map(|a| (a.limit(), a.used()))
    }

    /// The books. Nothing is left half written in them by a panic, so one
    /// elsewhere that held the lock is no reason to fail here.
    fn lock(&self) -> MutexGuard<'_, Books> {
        self.shared
            .books
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

impl Books {
    /// The bytes held.
    fn held(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    /// Set the account's share for `usage`, with `extra` bytes more to be
    /// kept, and say what the volumes may hold: whole volumes, as many as
    /// their claim gives (see the [module docs](self#what-it-may-hold)).
    /// `0` while the account is closed.
    fn room(&self, usage: VolumeUse, extra: u64) -> u64 {
        let Some(account) = &self.account else {
            return 0;
        };
        let claim = match usage {
            VolumeUse::Away => self.held().saturating_add(extra),
            VolumeUse::Browsing | VolumeUse::Playing => self.claim,
        };
        account.set_share_in_units(claim, self.unit)
    }

    /// Whether a volume of `bytes` would be kept now, under `usage`: there
    /// is room for it once the least recently used have gone, where they
    /// go for it, and beside those held where they do not. Shapes the
    /// account for it.
    fn fits(&self, usage: VolumeUse, bytes: u64) -> bool {
        let room = self.room(usage, bytes);
        match usage {
            VolumeUse::Browsing => bytes <= room,
            VolumeUse::Playing | VolumeUse::Away => self.held().saturating_add(bytes) <= room,
        }
    }

    /// Take every volume held, and close the account, for the caller to let
    /// go of off the lock.
    fn empty(&mut self) -> Vec<Arc<PackedVolume>> {
        self.stats.evicted += self.entries.len() as u64;
        self.account = None;
        self.entries.drain(..).map(|e| e.volume).collect()
    }

    /// Take the least recently used until what is held is within the
    /// account's limit, for the caller to let go of off the lock, and close
    /// the account if that leaves nothing held.
    fn evict(&mut self) -> Vec<Arc<PackedVolume>> {
        let mut gone = Vec::new();
        if let Some(account) = &self.account {
            let mut over = account.used().saturating_sub(account.limit());
            let mut freed = 0;
            while over > 0 && !self.entries.is_empty() {
                let old = self.entries.remove(0);
                over = over.saturating_sub(old.bytes);
                freed += old.bytes;
                gone.push(old.volume);
            }
            if freed > 0 {
                account.release(freed);
            }
            self.stats.evicted += gone.len() as u64;
        }
        if self.entries.is_empty() {
            self.account = None;
        }
        gone
    }
}

/// The volumes still held when the document goes are let go of as any
/// other: not on whichever thread drops the last handle.
impl Drop for Books {
    fn drop(&mut self) {
        self.entries.drain(..).for_each(|e| let_go(e.volume));
    }
}

#[cfg(test)]
#[path = "volumecache_tests.rs"]
mod tests;
