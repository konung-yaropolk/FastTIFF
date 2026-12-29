//! Decoded planes, kept so that going back to a frame does not decode it
//! again.
//!
//! A compressed frame is decoded every time it is shown: scrub back over
//! frames just seen, play a short movie round again, step between two time
//! points of a 4D stack in the 3D view with the histograms open, and each
//! frame is decompressed anew, though the same samples were in memory a
//! moment ago. This keeps them, up to an account of the viewer's one memory
//! budget ([`Viewer::set_memory_budget`](crate::Viewer::set_memory_budget)),
//! and lets the least recently used go first.
//!
//! # What is kept, and when
//!
//! Only planes that had to be decoded. A plane the file already holds as its
//! texture wants it (uncompressed, in the host's byte order) is borrowed
//! where it lies, from the mapping, and never comes here: there is nothing
//! to save, and the zero-copy path stays as it was.
//!
//! A plane is kept when the frame it is of is left, not when it is decoded:
//! when the buffer it was decoded into would be decoded into again, on the
//! interface thread ([`InlineDecode`](crate::residency::InlineDecode)), or
//! handed back to the read-ahead
//! ([`Prefetcher::recycle`](crate::prefetch::Prefetcher::recycle)). It moves in
//! whole, an `Arc` round the buffer, and is never copied. What it gives back
//! instead is what feeds the next decode: a plane let go of to make room for
//! it, when nothing else holds that one. So once the account is full, a
//! frame shown is decoded into the buffer of the frame least recently shown,
//! and a stream of frames allocates nothing, as it did before there was a
//! cache.
//!
//! Until it is full, each plane kept is a buffer the next decode allocates
//! afresh, and faults in page by page: about a millisecond for 8 MiB, which
//! is what [`InlineDecode`](crate::residency::InlineDecode) keeps its buffers
//! to avoid, and more where a decode across cores faults them in at once. A
//! view with time to spare pays it once a plane, and gets every visit after
//! the first for nothing. A movie whose decode is what each frame waits for
//! has none, and would show fewer frames for it, so while one plays with
//! its decode taking more than half the frame interval ([`Pace::keeping`]),
//! a plane is kept only in exchange for one let go of
//! ([`Keeping::InExchange`]), whose buffer the decode takes in its place:
//! the cache does not grow, and the movie plays as it did before there was
//! one.
//!
//! # What it may hold
//!
//! Its account is a leftover one
//! ([`MemoryBudget::register_leftover`]): of what the other caches' shares
//! leave, up to [`PLANE_CACHE_BYTES`]. So it never cuts the decoded bands,
//! which need theirs for the window being looked at to fit, and it comes
//! down when one of them opens an account, as the window worker's bands do
//! when the view first works in bands, or when the total is lowered. The
//! cache is held to it at every sync ([`PlaneCache::trim`]), whether or not
//! that sync looked anything up.
//!
//! # Who reads it
//!
//! The view, before it decodes the frame on screen: the frame's upload and
//! its histograms (in the 3D view too, where only the histograms decode).
//! The read-ahead is not asked for a frame whose planes are all here. A copy
//! of the view ([`snapshot`](crate::snapshot)) and the 3D volume build look
//! a frame's planes up and keep nothing: a build reads every plane of the
//! stack once, and would otherwise push out every frame the view had kept
//! for one it will not show.
//!
//! # Keys
//!
//! A plane is known by what its decode is a function of: the IFD and the
//! sample plane read, and the texture kind it is read as, under the channel
//! layout ([`Revision::layout`](crate::display::Revision::layout)) that
//! asked for it. The layout moves with every change of what a display
//! channel decodes to, its units included (the display mapping of a 16-bit
//! channel, the span of a float one, whether the planes are read as RGB),
//! so a plane decoded under one is never served under another. Layouts only
//! move forward: the first plane asked for or kept under a newer one empties
//! the cache of the older one's.

use crate::prefetch::{ChannelJob, Decoded, Have};
use fast_tiff_lib::budget::{Account, MemoryBudget};
use scivis_render::ChannelKind;
use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// Bytes of decoded planes worth keeping: the most the cache asks of the
/// memory budget, of what the other caches leave ([module docs](self#what-it-may-hold)).
///
/// A 60-frame loop of 2048 x 2048 16-bit frames in two channels, or 128
/// frames of one: about what one plays or scrubs over at a time. A movie
/// longer than the account holds is decoded on every loop, as it was before
/// (the least recently used is always the next one wanted), so more would
/// help only a longer loop, at the price of a second gigabyte. Where the
/// budget has less to give, the cache has what is left of it: 96 MiB of the
/// desktop's least, beside the bands' 416.
///
/// Half that in a browser, whose tab holds the file itself in the same heap
/// of 4 GiB at most, and a heap grown once is never given back.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const PLANE_CACHE_BYTES: u64 = 1 << 30;
#[cfg(target_arch = "wasm32")]
pub(crate) const PLANE_CACHE_BYTES: u64 = 512 << 20;

/// What a decoded plane is known by; see the [module docs](self#keys).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlaneKey {
    layout: u64,
    ifd: usize,
    plane: usize,
    kind: ChannelKind,
}

/// By the same fields as equality: `ChannelKind` by its variant.
impl Hash for PlaneKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.layout.hash(state);
        self.ifd.hash(state);
        self.plane.hash(state);
        std::mem::discriminant(&self.kind).hash(state);
    }
}

impl PlaneKey {
    /// The key of what `job` reads, under channel layout `layout`.
    pub(crate) fn of(layout: u64, job: &ChannelJob) -> Self {
        PlaneKey {
            layout,
            ifd: job.ifd_idx,
            plane: job.plane,
            kind: job.kind,
        }
    }

    /// The keys of `jobs`, in order.
    pub(crate) fn of_jobs(layout: u64, jobs: &[ChannelJob]) -> Vec<Self> {
        jobs.iter().map(|job| PlaneKey::of(layout, job)).collect()
    }
}

/// When a plane left is kept ([`PlaneCache::set_keeping`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Keeping {
    /// Whenever there is room for it, though the next decode then has to
    /// allocate its buffer afresh: the view has the time for that.
    #[default]
    Always,
    /// Only in exchange for a plane let go of to make room for it, whose
    /// buffer the next decode takes: for a movie whose decode is what its
    /// frames wait for, which a fresh buffer's page faults would slow. Until
    /// the account is full, nothing is kept, and the buffer is decoded into
    /// again, as before there was a cache.
    InExchange,
}

/// The smoothed demand ([`Pace::demand`]) past which a movie is behind its
/// rate, where how long its frames take to decode is not known (a browser
/// has no clock to time them by): 5% short. Behind by less, it loses less
/// than 5% of its frames to the page faults of a plane kept, the most the
/// plane cache may cost a first loop.
const BEHIND: f32 = 1.05;

/// What says whether the view's decode has the time to spare for a fresh
/// buffer: the frame interval of the movie playing, and how far behind its
/// rate it is ([`keeping`](Self::keeping)).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Pace {
    /// The frame interval while a movie plays; `None` while it does not, or
    /// the scrubber holds it.
    pub(crate) interval: Option<Duration>,
    /// The frames each render is asked to move on, smoothed: 1 while
    /// playback keeps up ([`Playback`](crate::Playback)).
    pub(crate) demand: f32,
}

impl Pace {
    /// When a plane left is kept, with a frame taking `took` to decode for
    /// the view, as the last one did (`None` where there is no clock, or
    /// none was timed yet): only in exchange for one let go of while a movie
    /// plays and its decode takes more than half the frame interval, which
    /// is not the time to fault a fresh buffer in; where that is not known,
    /// while it is behind its rate. Whenever there is room otherwise.
    ///
    /// Half, because the faults of a fresh buffer can come to half a decode
    /// across cores (that of a 2048 x 2048 16-bit LZW frame by the
    /// read-ahead), and the frame has its upload to fit in besides.
    pub(crate) fn keeping(self, took: Option<Duration>) -> Keeping {
        let Some(interval) = self.interval else {
            return Keeping::Always;
        };
        let short = match took {
            Some(took) => took * 2 > interval,
            None => self.demand > BEHIND,
        };
        match short {
            true => Keeping::InExchange,
            false => Keeping::Always,
        }
    }
}

/// When a decode for the view started, natively: what [`Pace::keeping`]
/// goes by. In a browser there is no clock (`Instant::now` panics on
/// `wasm32-unknown-unknown`), and how long a decode took is not known.
pub(crate) struct DecodeTimer {
    #[cfg(not(target_arch = "wasm32"))]
    at: std::time::Instant,
}

impl DecodeTimer {
    pub(crate) fn start() -> Self {
        DecodeTimer {
            #[cfg(not(target_arch = "wasm32"))]
            at: std::time::Instant::now(),
        }
    }

    /// How long since it started; `None` where there is no clock.
    pub(crate) fn took(&self) -> Option<Duration> {
        #[cfg(not(target_arch = "wasm32"))]
        return Some(self.at.elapsed());
        #[cfg(target_arch = "wasm32")]
        None
    }
}

/// How the cache has been used since it was made, for the tests and the
/// bench: what was looked up and found or not, and what was kept and let go
/// of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlaneCacheStats {
    /// Planes looked up and found.
    pub hits: u64,
    /// Planes looked up and not found.
    pub misses: u64,
    /// Planes kept.
    pub kept: u64,
    /// Planes let go of to stay within the account, because the layout
    /// they were decoded under has been left, or to make room for a 3D
    /// volume.
    pub evicted: u64,
    /// Planes left that were not kept because no plane could be let go of
    /// for them, while a movie's decode had no time to spare, when a plane
    /// is kept only in exchange for one.
    pub declined: u64,
}

/// The decoded planes of one document; see the [module docs](self).
///
/// A handle: a clone is the same cache, for a thread that only looks up (the
/// volume build). Every call takes one lock, for a hash lookup and, to make a
/// plane recent or let one go, a step in an ordered map: no call scans what
/// is held, and nothing is decoded or copied under it.
#[derive(Clone)]
pub(crate) struct PlaneCache {
    shared: Arc<Shared>,
}

struct Shared {
    /// Whether anything has been kept since the cache was made or last
    /// emptied: a document whose planes are all borrowed from the file never
    /// keeps one, and a lookup in it takes no lock.
    held: AtomicBool,
    /// Whether a plane is kept only in exchange for one let go of
    /// ([`Keeping::InExchange`]), as the view last said.
    in_exchange: AtomicBool,
    books: Mutex<Books>,
}

struct Books {
    /// The budget the planes are charged to.
    memory: MemoryBudget,
    /// What they are charged to, opened with the first plane kept: a
    /// document whose planes are all borrowed never keeps one, and has no
    /// line in the budget's report.
    account: Option<Account>,
    /// The planes held, by key.
    entries: HashMap<PlaneKey, Entry>,
    /// The keys of the planes held, by when each was last kept or looked
    /// up: the first is the least recently used, the next to go.
    order: BTreeMap<u64, PlaneKey>,
    /// What the next plane kept or looked up is stamped with.
    tick: u64,
    /// The newest channel layout a plane was asked for or kept under.
    layout: Option<u64>,
    stats: PlaneCacheStats,
}

struct Entry {
    plane: Arc<Decoded>,
    /// What it is charged: its allocation, filled or not.
    bytes: u64,
    /// Its place in [`Books::order`].
    tick: u64,
}

impl PlaneCache {
    /// An empty cache charged to `memory`.
    pub(crate) fn new(memory: &MemoryBudget) -> Self {
        PlaneCache {
            shared: Arc::new(Shared {
                held: AtomicBool::new(false),
                in_exchange: AtomicBool::new(false),
                books: Mutex::new(Books {
                    memory: memory.clone(),
                    account: None,
                    entries: HashMap::new(),
                    order: BTreeMap::new(),
                    tick: 0,
                    layout: None,
                    stats: PlaneCacheStats::default(),
                }),
            }),
        }
    }

    /// Say when a plane left is kept from now on: what the view says before
    /// it leaves a frame ([`Pace::keeping`]). Takes no lock.
    pub(crate) fn set_keeping(&self, keeping: Keeping) {
        let in_exchange = keeping == Keeping::InExchange;
        self.shared
            .in_exchange
            .store(in_exchange, Ordering::Relaxed);
    }

    /// The plane `key` names, if it is held, made the most recently used.
    pub(crate) fn get(&self, key: &PlaneKey) -> Option<Arc<Decoded>> {
        self.find(key, true)
    }

    /// The plane `key` names, if it is held, leaving the order as it is: for
    /// a reader of every plane (the volume build), which would otherwise
    /// make the frames the view kept look recent.
    pub(crate) fn peek(&self, key: &PlaneKey) -> Option<Arc<Decoded>> {
        self.find(key, false)
    }

    /// Whether every one of `keys` is held, counted as no lookup: what says
    /// a frame need not be read ahead.
    pub(crate) fn holds_all(&self, keys: &[PlaneKey]) -> bool {
        if keys.is_empty() || !self.shared.held.load(Ordering::Acquire) {
            return false;
        }
        let books = self.lock();
        keys.iter().all(|key| books.entries.contains_key(key))
    }

    fn find(&self, key: &PlaneKey, promote: bool) -> Option<Arc<Decoded>> {
        if !self.shared.held.load(Ordering::Acquire) {
            return None;
        }
        let mut books = self.lock();
        books.hold_layout(key.layout, &self.shared.held);
        // A limit that has come down since the last plane was kept.
        books.evict();
        let Books {
            entries,
            order,
            tick,
            stats,
            ..
        } = &mut *books;
        let Some(entry) = entries.get_mut(key) else {
            stats.misses += 1;
            return None;
        };
        stats.hits += 1;
        if promote {
            order.remove(&entry.tick);
            order.insert(*tick, *key);
            entry.tick = *tick;
            *tick += 1;
        }
        Some(Arc::clone(&entry.plane))
    }

    /// Keep `plane`, decoded as `key` says, and give back a buffer for the
    /// next decode: a plane let go of to make room for it, when one was and
    /// nothing else holds it, or `plane` itself when it is not kept — an
    /// empty one, one decoded under a layout since left, one larger than
    /// the account may hold, or, while a plane is kept only in exchange
    /// ([`Keeping::InExchange`]), one no plane could be let go of for.
    pub(crate) fn keep(&self, key: PlaneKey, plane: Decoded) -> Option<Decoded> {
        let bytes = plane.held_bytes() as u64;
        if bytes == 0 {
            return Some(plane);
        }
        let in_exchange = self.shared.in_exchange.load(Ordering::Relaxed);
        let mut books = self.lock();
        books.hold_layout(key.layout, &self.shared.held);
        if books.layout != Some(key.layout) {
            return Some(plane);
        }
        let Books {
            memory,
            account,
            entries,
            order,
            tick,
            stats,
            ..
        } = &mut *books;
        let account = account
            .get_or_insert_with(|| memory.register_leftover("decoded planes", PLANE_CACHE_BYTES));
        let limit = account.limit();
        if bytes > limit {
            return Some(plane);
        }
        let replaced = entries.remove(&key);
        if in_exchange && replaced.is_none() {
            // Kept only where it pushes out a plane whose buffer comes back:
            // the account full, and the least recently used plane held by
            // nothing else. Read under the lock, so no reader can take that
            // one up meanwhile.
            let full = account.used().saturating_add(bytes) > limit;
            let lru = order.first_key_value().and_then(|(_, k)| entries.get(k));
            let reusable = lru.is_some_and(|e| Arc::strong_count(&e.plane) == 1);
            if !(full && reusable) {
                stats.declined += 1;
                return Some(plane);
            }
        }
        let mut back = None;
        if let Some(old) = replaced {
            order.remove(&old.tick);
            account.release(old.bytes);
            back = Arc::try_unwrap(old.plane).ok();
        }
        let at = *tick;
        *tick += 1;
        order.insert(at, key);
        entries.insert(
            key,
            Entry {
                plane: Arc::new(plane),
                bytes,
                tick: at,
            },
        );
        account.charge(bytes);
        stats.kept += 1;
        self.shared.held.store(true, Ordering::Release);
        let evicted = books.evict();
        back.or(evicted)
    }

    /// Let go of the least recently used planes until what is held is within
    /// the account again: for a limit that has come down since the last
    /// plane was kept or looked up, when another cache opened an account of
    /// its own, or the total was lowered. Not a lookup; takes no lock when
    /// nothing is held.
    pub(crate) fn trim(&self) {
        if self.shared.held.load(Ordering::Acquire) {
            drop(self.lock().evict());
        }
    }

    /// Let go of every plane held: for a 3D volume that the RAM it is built
    /// in reduces, which matters more than the 2D view's way back. The
    /// account stays open, with nothing charged to it.
    pub(crate) fn clear(&self) {
        if self.shared.held.load(Ordering::Acquire) {
            let mut books = self.lock();
            books.empty();
            self.shared.held.store(false, Ordering::Release);
        }
    }

    /// How the cache has been used since it was made.
    pub(crate) fn stats(&self) -> PlaneCacheStats {
        self.lock().stats
    }

    /// Bytes charged for what is held.
    #[cfg(test)]
    pub(crate) fn used(&self) -> u64 {
        let books = self.lock();
        books.account.as_ref().map_or(0, Account::used)
    }

    /// How many planes are held.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.lock().entries.len()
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

/// A document's plane cache as the planes of one channel layout are looked
/// up in it, keeping nothing and making nothing recent: what the 3D volume
/// build reads through ([`VolumePlan::planes`](crate::volume::VolumePlan)).
#[derive(Clone)]
pub(crate) struct LayoutPlanes {
    cache: PlaneCache,
    layout: u64,
}

impl LayoutPlanes {
    /// `cache`, for the planes of channel layout `layout`.
    pub(crate) fn new(cache: &PlaneCache, layout: u64) -> Self {
        LayoutPlanes {
            cache: cache.clone(),
            layout,
        }
    }

    /// What the cache holds of each of `jobs`, in order; `None` when it
    /// holds none of them, for the reader to read the frame as it would
    /// with no cache.
    pub(crate) fn have(&self, jobs: &[ChannelJob]) -> Option<Vec<Have>> {
        if !self.cache.shared.held.load(Ordering::Acquire) {
            return None;
        }
        let have: Vec<Have> = jobs
            .iter()
            .map(|job| {
                let key = PlaneKey::of(self.layout, job);
                self.cache.peek(&key).map_or(Have::Nothing, Have::Kept)
            })
            .collect();
        have.iter()
            .any(|h| !matches!(h, Have::Nothing))
            .then_some(have)
    }
}

impl Books {
    /// Make `layout` the newest asked for when it is newer than any before,
    /// letting go of every plane decoded under another: they are of planes
    /// no channel reads any more. One older than the newest changes nothing.
    fn hold_layout(&mut self, layout: u64, held: &AtomicBool) {
        if self.layout.is_some_and(|newest| newest >= layout) {
            return;
        }
        self.layout = Some(layout);
        if !self.entries.is_empty() {
            self.empty();
            held.store(false, Ordering::Release);
        }
    }

    /// Let go of every plane held.
    fn empty(&mut self) {
        let gone: u64 = self.entries.values().map(|e| e.bytes).sum();
        self.stats.evicted += self.entries.len() as u64;
        self.entries.clear();
        self.order.clear();
        if let Some(account) = &self.account {
            account.release(gone);
        }
    }

    /// Let the least recently used go until what is held is within the
    /// account's limit. The first of them that nothing else holds comes back,
    /// for a decode to reuse.
    fn evict(&mut self) -> Option<Decoded> {
        let account = self.account.as_ref()?;
        let (limit, used) = (account.limit(), account.used());
        let mut over = used.saturating_sub(limit);
        let (mut back, mut gone) = (None, 0);
        while over > 0 {
            let Some((_, key)) = self.order.pop_first() else {
                break;
            };
            let old = self
                .entries
                .remove(&key)
                .expect("every key in order is held");
            over = over.saturating_sub(old.bytes);
            gone += old.bytes;
            self.stats.evicted += 1;
            if back.is_none() {
                back = Arc::try_unwrap(old.plane).ok();
            }
        }
        if gone > 0 {
            account.release(gone);
        }
        back
    }
}

#[cfg(test)]
#[path = "planecache_tests.rs"]
mod tests;
