//! Decoded strip bands, kept so that moving the view re-uses what has already
//! been decompressed.
//!
//! A strip-based TIFF compresses each strip across the **full image width**, so
//! reading any pixel of a strip costs the whole strip. Showing a 3840-pixel-wide
//! window of a 40000-pixel-wide mosaic therefore decodes about ten times what it
//! displays, and that is a property of the file, not of the reader — nothing
//! here can avoid it. (A *tiled* TIFF can, which is why tiles are worth reading
//! natively; see `fast_tiff_lib`.)
//!
//! What can be avoided is paying it *twice*. Pan sideways and the rows on screen
//! do not change at all, yet every strip covering them would be decompressed
//! again. So bands are cached.
//!
//! The one design decision that matters is that bands sit on a **fixed grid** of
//! source rows, not on the window. A band aligned to the window would move with
//! it, so every pan would miss and the cache would never return anything. On a
//! fixed grid a sideways pan hits every band, and a vertical pan hits all but
//! the newly exposed edge. The grid is also independent of zoom — the stride is
//! applied when a band is *sampled*, not when it is decoded — so zooming in and
//! out over one spot re-uses the same bands too.
//!
//! How much of it all is kept is the viewer's one memory budget's to say
//! ([`Viewer::set_memory_budget`](crate::Viewer::set_memory_budget)): from the
//! first band it is offered, a cache asks it for [`MAX_CACHE_BYTES`] and
//! evicts down to what it is given.

use crate::prefetch::Decoded;
use fast_tiff_lib::budget::{Account, MemoryBudget};
use std::ops::Range;

/// Bytes of decoded band worth keeping: a cache's share of the memory budget.
///
/// Sized to hold a screen-height window at full resolution plus a little for
/// panning, on the kind of frame this exists for. Larger would buy reuse over
/// longer journeys across the image at a memory cost that is hard to justify
/// for a viewer; smaller and a single window would not fit, which is the one
/// case that has to hit.
pub(crate) const MAX_CACHE_BYTES: u64 = 384 << 20;

/// The share of the interface thread's cache once a background worker has taken
/// over window decoding: what a cold build there (a new file, frame or channel
/// set) may keep for a later view, one band's worth rather than a second full
/// cache standing idle. The build itself does not need it, as each band is
/// drawn as soon as it is decoded.
pub(crate) const IDLE_CACHE_BYTES: u64 = TARGET_BAND_BYTES as u64;

/// Bytes a single band should come to, before rounding to a power-of-two row
/// count. Small enough that the grid is fine-grained for vertical panning,
/// large enough that per-band overhead stays lost against the decode.
const TARGET_BAND_BYTES: usize = 32 << 20;

/// Rows per band for a frame `width` wide costing `bytes_per_row_sample` per
/// sample across all resident channels.
///
/// A power of two, and derived only from things that are fixed for the open
/// file, so the grid never shifts underfoot — which is the whole basis of the
/// cache returning anything.
pub(crate) fn band_rows(width: u32, bytes_per_row_sample: usize) -> u32 {
    let per_row = (width as usize).saturating_mul(bytes_per_row_sample).max(1);
    let rows = (TARGET_BAND_BYTES / per_row).clamp(1, 4096);
    // Round down to a power of two: any two frames of the same file then agree
    // on where band boundaries fall.
    1u32 << (u32::BITS - 1 - (rows as u32).leading_zeros())
}

/// The rows band `index` covers, clamped to the frame.
pub(crate) fn band_range(index: u32, rows_per_band: u32, height: u32) -> Range<u32> {
    let start = index.saturating_mul(rows_per_band).min(height);
    let end = start.saturating_add(rows_per_band).min(height);
    start..end
}

/// The bands a row range touches.
pub(crate) fn bands_covering(rows: Range<u32>, rows_per_band: u32) -> Range<u32> {
    let rpb = rows_per_band.max(1);
    let first = rows.start / rpb;
    let last = rows.end.max(rows.start + 1).div_ceil(rpb);
    first..last.max(first + 1)
}

struct Entry {
    frame: usize,
    channels: Vec<usize>,
    band: u32,
    cols: (u32, u32),
    planes: Vec<Decoded>,
    bytes: u64,
}

/// A least-recently-used cache of decoded bands.
///
/// Keyed by the *columns actually decoded* as well as the band, because a tiled
/// frame narrows them: two windows over the same rows but different tile
/// columns hold different pixels. On a stripped frame the columns are always
/// the full width, so the key collapses back to the band and a sideways pan
/// still hits — which is the case the cache was built for.
///
/// Deliberately a plain vector: it holds a handful of entries, a linear scan of
/// which is nothing next to decompressing one of them, and the ordering *is* the
/// recency information.
///
/// An entry is keyed by *display channel*, so it is only right for the channel
/// layout it was decoded under: after a dimension override channel 0 reads
/// another IFD. The cache records that layout ([`hold_layout`](Self::hold_layout))
/// and empties itself when asked for another, which is what keeps the window
/// worker's own cache — which nothing else can reach to clear — from splicing
/// the old mapping's pixels into a new window.
pub(crate) struct BandCache {
    entries: Vec<Entry>,
    /// The budget the entries are charged to.
    memory: MemoryBudget,
    /// How much of it the cache asks for: [`MAX_CACHE_BYTES`], or
    /// [`IDLE_CACHE_BYTES`] once another thread decodes the windows.
    share: u64,
    /// What the entries are charged to, and what says how much they may come
    /// to. Opened when the first band is offered: a share counts whether or
    /// not anything is held, and most documents, whose frames each fit one
    /// texture, never store a band.
    account: Option<Account>,
    /// The [`Revision::layout`](crate::display::Revision::layout) the entries
    /// were decoded under, once anything has said.
    layout: Option<u64>,
}

/// A cache on a budget of its own, with room for all it asks for.
impl Default for BandCache {
    fn default() -> Self {
        Self::new(&MemoryBudget::default())
    }
}

impl BandCache {
    /// An empty cache charged to `memory`.
    pub(crate) fn new(memory: &MemoryBudget) -> Self {
        Self {
            entries: Vec::new(),
            memory: memory.clone(),
            share: MAX_CACHE_BYTES,
            account: None,
            layout: None,
        }
    }

    /// Make this the cache of channel layout `layout` (a
    /// [`Revision::layout`](crate::display::Revision::layout)): drop everything
    /// held if it was decoded under another one.
    ///
    /// [`crate::window::assemble`] calls it before every build, so no holder
    /// of a cache has to remember to. It is also where a limit that has come
    /// down since the last build takes effect: a build that finds all its
    /// bands held stores none, and would not ask.
    pub(crate) fn hold_layout(&mut self, layout: u64) {
        if self.layout != Some(layout) {
            self.clear();
            self.layout = Some(layout);
        }
        self.evict();
    }

    /// Bytes this cache may hold as things stand, or, before it has been
    /// offered anything, the share it will ask for.
    #[cfg(test)]
    pub(crate) fn limit(&self) -> u64 {
        self.account.as_ref().map_or(self.share, Account::limit)
    }

    /// The decoded planes of `band`, if they are still held.
    ///
    /// Takes `&mut self` because a hit is what makes an entry recent; a cache
    /// that did not record that would evict whatever is being looked at.
    pub(crate) fn get(
        &mut self,
        frame: usize,
        channels: &[usize],
        band: u32,
        cols: (u32, u32),
    ) -> Option<&[Decoded]> {
        let at = self.entries.iter().position(|e| {
            e.band == band && e.cols == cols && e.frame == frame && e.channels == channels
        })?;
        let entry = self.entries.remove(at);
        self.entries.push(entry);
        self.entries.last().map(|e| e.planes.as_slice())
    }

    /// Hold a decoded band, evicting the least recently used until the total is
    /// back within the account's limit.
    ///
    /// A band too large to fit on its own is simply not held rather than
    /// emptying the cache for something that cannot stay. And the limit is the
    /// whole budget's to move at any time, so a band just stored may not be
    /// there to [`get`](Self::get): what is needed now is used first.
    pub(crate) fn put(
        &mut self,
        frame: usize,
        channels: Vec<usize>,
        band: u32,
        cols: (u32, u32),
        planes: Vec<Decoded>,
    ) {
        let bytes: u64 = planes.iter().map(|p| p.bytes() as u64).sum();
        let account = self
            .account
            .get_or_insert_with(|| self.memory.register("decoded bands", self.share));
        if bytes > account.limit() {
            return;
        }
        self.entries.retain(|e| {
            let replaced =
                e.band == band && e.cols == cols && e.frame == frame && e.channels == channels;
            if replaced {
                account.release(e.bytes);
            }
            !replaced
        });
        self.entries.push(Entry {
            frame,
            channels,
            band,
            cols,
            planes,
            bytes,
        });
        account.charge(bytes);
        self.evict();
    }

    /// Change how much of the budget this cache asks for, evicting down to
    /// what it is then given.
    ///
    /// Window decoding moves to a background thread once one is running, and
    /// that thread caches its own bands. The copy on the interface thread then
    /// serves only the cold builds — a new file, a new frame, a new channel
    /// set — which are misses whatever it is holding. Rather than pay for two
    /// full caches so one of them can go unread, its share is cut when the
    /// worker starts.
    pub(crate) fn set_share(&mut self, bytes: u64) {
        self.share = bytes;
        if let Some(account) = &self.account {
            account.set_share(bytes);
        }
        self.evict();
    }

    /// Drop least-recently-used bands until what is held is within the
    /// account again: for a limit that has come down since the last band
    /// was kept, when another cache opened an account of its own or the
    /// total was lowered.
    pub(crate) fn trim(&mut self) {
        self.evict();
    }

    /// Drop least-recently-used bands until the total is back within budget.
    fn evict(&mut self) {
        let Some(account) = &self.account else {
            return;
        };
        while account.over_budget() && !self.entries.is_empty() {
            let dropped = self.entries.remove(0);
            account.release(dropped.bytes);
        }
    }

    /// Drop everything. Called when what the cache describes stops being true —
    /// a new file, or a re-interpretation of the current one.
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        if let Some(account) = &self.account {
            account.release(account.used());
        }
    }

    /// Bytes currently held.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> u64 {
        self.account.as_ref().map_or(0, Account::used)
    }

    /// How many bands are held.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing is held.
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
#[path = "bandcache_tests.rs"]
mod tests;
