//! One allowance of memory for everything a program keeps but could do
//! without.
//!
//! A program that reads large stacks caches in more than one place: decoded
//! planes, decoded strips, ranges of the file. Give each cache a limit of its
//! own and together they hold the sum of the limits, a figure nobody chose.
//! A [`MemoryBudget`] is that figure. Each cache opens an [`Account`] in it
//! with its *share*, the most it has a use for, records what it holds, and
//! lets go of something when the account says it is over:
//!
//! ```
//! use fast_tiff_lib::budget::MemoryBudget;
//!
//! let memory = MemoryBudget::new(1 << 30);
//! let account = memory.register("decoded planes", 256 << 20);
//! let mut held: std::collections::VecDeque<Vec<u8>> = Default::default();
//! # let decoded = || vec![0u8; 1024];
//!
//! let plane = decoded();
//! account.charge(plane.len() as u64);
//! held.push_back(plane);
//! while account.over_budget() {
//!     let Some(oldest) = held.pop_front() else { break };
//!     account.release(oldest.len() as u64);
//! }
//! assert_eq!(account.used(), 1024);
//! ```
//!
//! This is the bookkeeping alone. Nothing here allocates on anyone's behalf,
//! measures anything or calls anybody back: an account is polled by the cache
//! that owns it, which evicts on its own thread and in its own order. How
//! large the total is, and the shares, is for the program to decide.
//!
//! # Shares and limits
//!
//! An account may hold its whole share while the shares come to no more than
//! the total. Where they come to more, each is cut in the same proportion, so
//! the [limits](Account::limit) never add up to more than the total and do not
//! depend on who registered first. A share counts from
//! [`register`](MemoryBudget::register) until the account is dropped, whether
//! or not anything is charged to it, so an account is best opened when there
//! is something to keep.
//!
//! An account opened with [`register_leftover`](MemoryBudget::register_leftover)
//! takes only what the others leave: its limit is what is left of the total
//! once their shares are counted, at most its own share, and it cuts nobody
//! else's. It is for a cache that is cheap to do without beside the others,
//! which should not cost them what they hold for its sake: the leftover
//! accounts share the rest between them, in proportion where it is short.
//!
//! A cache of things all of one size can use only a whole number of them,
//! and the part of one its limit has over would be held back from the others
//! for nothing: [`Account::set_share_in_units`] asks for the least share that
//! still gives it as many.
//!
//! A limit moves when the total is set or another account comes or goes, and
//! the account finds out when it next asks.
//!
//! Every figure is a `u64`. A `usize` is 32 bits on wasm32, where a total of
//! 4 GiB in one is 0.

use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// A total of memory that several caches share; see the [module](self).
///
/// A handle: a clone is the same budget, for a cache on another thread to
/// register with. The [`Default`] one has no total, so that every account in
/// it may hold its whole share.
#[derive(Clone)]
pub struct MemoryBudget {
    books: Arc<Mutex<Books>>,
}

struct Books {
    total: u64,
    /// The open accounts, in the order they registered.
    open: Vec<Line>,
    /// What the next account is known by.
    next_id: u64,
}

struct Line {
    id: u64,
    name: &'static str,
    share: u64,
    used: u64,
    /// Opened with [`MemoryBudget::register_leftover`]: of what the other
    /// accounts' shares leave.
    leftover: bool,
}

impl Books {
    fn line(&self, id: u64) -> &Line {
        let line = self.open.iter().find(|l| l.id == id);
        line.expect("an account is in the books until it is dropped")
    }

    fn line_mut(&mut self, id: u64) -> &mut Line {
        let line = self.open.iter_mut().find(|l| l.id == id);
        line.expect("an account is in the books until it is dropped")
    }

    /// What the account of `line` may hold, beside the others open: of the
    /// total, or for a leftover account, of what the others' shares leave.
    fn limit(&self, line: &Line) -> u64 {
        // In u128: the shares of a few accounts with no limit of their own do
        // not add up in a u64, nor do two figures of 4 GiB multiply in one.
        let asked = |leftover: bool| -> u128 {
            let open = self.open.iter().filter(|l| l.leftover == leftover);
            open.map(|l| u128::from(l.share)).sum()
        };
        let total = u128::from(self.total);
        let (pool, asked) = match line.leftover {
            false => (total, asked(false)),
            true => (total.saturating_sub(asked(false)), asked(true)),
        };
        if asked <= pool {
            return line.share;
        }
        // Rounded down, so the limits come to the total at most. No larger
        // than the share, so it fits.
        (u128::from(line.share) * pool / asked) as u64
    }

    /// The least share that gives the account of `line` a limit of `limit`
    /// at least, beside the others as they stand: `limit` itself where the
    /// shares then fit, else what the proportion asks for. `None` where no
    /// share would.
    fn share_for(&self, line: &Line, limit: u64) -> Option<u64> {
        let asked = |leftover: bool| -> u128 {
            let open = self.open.iter().filter(|l| l.leftover == leftover);
            open.filter(|l| l.id != line.id)
                .map(|l| u128::from(l.share))
                .sum()
        };
        let total = u128::from(self.total);
        let (pool, others) = match line.leftover {
            // The account's own share is not among the ordinary ones a
            // leftover account's pool is what is left of.
            false => (total, asked(false)),
            true => (total.saturating_sub(asked(false)), asked(true)),
        };
        let wanted = u128::from(limit);
        if wanted + others <= pool {
            return Some(limit);
        }
        // Short: the limit is share * pool / (share + others), at least
        // `wanted` once share * (pool - wanted) >= wanted * others.
        let room = pool.checked_sub(wanted).filter(|&room| room > 0)?;
        u64::try_from((wanted * others).div_ceil(room)).ok()
    }
}

impl MemoryBudget {
    /// A budget of `total` bytes, with no account open.
    pub fn new(total: u64) -> Self {
        MemoryBudget {
            books: Arc::new(Mutex::new(Books {
                total,
                open: Vec::new(),
                next_id: 0,
            })),
        }
    }

    /// The bytes all the accounts may hold between them.
    pub fn total(&self) -> u64 {
        self.lock().total
    }

    /// Change the total. An account that is over for it finds out when it
    /// next asks.
    pub fn set_total(&self, total: u64) {
        self.lock().total = total;
    }

    /// Open an account for something that has a use for up to `share` bytes.
    /// `name` is for [`report`](Self::report); two accounts may have the same
    /// one.
    pub fn register(&self, name: &'static str, share: u64) -> Account {
        self.open(name, share, false)
    }

    /// Open an account for something that has a use for up to `share` bytes
    /// of what the accounts opened with [`register`](Self::register) leave:
    /// its limit is the total less their shares, at most `share`, and it
    /// cuts none of theirs. See the [module](self#shares-and-limits).
    pub fn register_leftover(&self, name: &'static str, share: u64) -> Account {
        self.open(name, share, true)
    }

    fn open(&self, name: &'static str, share: u64, leftover: bool) -> Account {
        let mut books = self.lock();
        let id = books.next_id;
        books.next_id += 1;
        books.open.push(Line {
            id,
            name,
            share,
            used: 0,
            leftover,
        });
        drop(books);
        Account {
            budget: self.clone(),
            id,
        }
    }

    /// What each open account may hold and does, in the order they
    /// registered.
    pub fn report(&self) -> Vec<AccountReport> {
        let books = self.lock();
        let open = books.open.iter();
        open.map(|l| AccountReport {
            name: l.name,
            limit: books.limit(l),
            used: l.used,
        })
        .collect()
    }

    /// The books. Nothing is left half written in them by a panic, so one
    /// elsewhere that held the lock is no reason to fail here.
    fn lock(&self) -> MutexGuard<'_, Books> {
        self.books.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A budget with no total: every account may hold its whole share.
impl Default for MemoryBudget {
    fn default() -> Self {
        MemoryBudget::new(u64::MAX)
    }
}

impl fmt::Debug for MemoryBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemoryBudget")
            .field("total", &self.total())
            .field("accounts", &self.report())
            .finish()
    }
}

/// One account of a [`MemoryBudget`], as [`MemoryBudget::report`] gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccountReport {
    /// What it was registered as.
    pub name: &'static str,
    /// The bytes it may hold ([`Account::limit`]).
    pub limit: u64,
    /// The bytes charged to it.
    pub used: u64,
}

/// One cache's part of a [`MemoryBudget`]; see the [module](self).
///
/// Held by what it counts for, and dropped with it: dropping an account gives
/// back its share and whatever is still charged to it.
#[derive(Debug)]
pub struct Account {
    budget: MemoryBudget,
    id: u64,
}

impl Account {
    /// Record `bytes` more held.
    ///
    /// Always succeeds, since the bytes are there by the time anyone can say
    /// how many they are: ask [`over_budget`](Self::over_budget) next, or
    /// [`limit`](Self::limit) before keeping something that may not fit at
    /// all.
    pub fn charge(&self, bytes: u64) {
        let mut books = self.budget.lock();
        let line = books.line_mut(self.id);
        line.used = line.used.saturating_add(bytes);
    }

    /// Record `bytes` let go of, which were charged before.
    pub fn release(&self, bytes: u64) {
        let mut books = self.budget.lock();
        let line = books.line_mut(self.id);
        let used = line.used;
        line.used = used.saturating_sub(bytes);
        drop(books);
        debug_assert!(bytes <= used, "{bytes} bytes released of {used} held");
    }

    /// Whether more is charged than the account may hold.
    pub fn over_budget(&self) -> bool {
        let books = self.budget.lock();
        let line = books.line(self.id);
        line.used > books.limit(line)
    }

    /// The bytes the account may hold: its share, or the part of it that is
    /// left where the shares come to more than the total (for a leftover
    /// account, more than the others leave).
    pub fn limit(&self) -> u64 {
        let books = self.budget.lock();
        books.limit(books.line(self.id))
    }

    /// The bytes charged and not released.
    pub fn used(&self) -> u64 {
        self.budget.lock().line(self.id).used
    }

    /// Change the share, for a cache that has come to have more use for
    /// memory, or less.
    pub fn set_share(&self, share: u64) {
        self.budget.lock().line_mut(self.id).share = share;
    }

    /// Ask for `claim`, of which only whole units of `unit` bytes are of
    /// use, for a cache of things all of one size: the share is set to the
    /// least that gives as many whole units as `claim` would, beside the
    /// other accounts as they stand, so a part of a unit no one can use is
    /// not held back from them. Returns those units' bytes: the limit is
    /// that, or a little more, and less than one unit more. A `unit` of `0`
    /// is a byte.
    ///
    /// Where the shares come to more than the total, the others' limits go
    /// up by what the part of a unit was. The share does not follow them
    /// afterwards: ask again when what may be held matters, as before
    /// keeping another unit.
    pub fn set_share_in_units(&self, claim: u64, unit: u64) -> u64 {
        let mut books = self.budget.lock();
        books.line_mut(self.id).share = claim;
        let line = books.line(self.id);
        let whole = match books.limit(line) {
            limit if unit == 0 => limit,
            limit => limit / unit * unit,
        };
        // No larger than the claim, which gives as much: the limit grows
        // with the share.
        let share = books.share_for(line, whole).map_or(claim, |s| s.min(claim));
        books.line_mut(self.id).share = share;
        whole
    }
}

impl Drop for Account {
    fn drop(&mut self) {
        self.budget.lock().open.retain(|l| l.id != self.id);
    }
}

#[cfg(test)]
#[path = "budget_tests.rs"]
mod tests;
