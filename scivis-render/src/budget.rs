//! GPU memory, accounted for in one place: a ledger every allocation of a
//! renderer is leased from, so that what the 2D view, the 3D volume, a
//! bricked atlas, a GPU registration and the off-screen renders hold on one
//! device is known to each of them, and all of it is held to one total.
//!
//! A driver can say how much of its memory this process may still use
//! (the wgpu backend's `vram` module asks it where it can), but not who in
//! the process holds what, and in a browser, on Metal and on an integrated
//! GPU it cannot say at all. Each allocation therefore takes a [`Lease`] of
//! its bytes under a [`Class`], held beside the texture or buffer it covers
//! and given back when that is dropped, and whatever sizes itself to the GPU
//! — the 2D view's textures, the volume before it is built — asks what its
//! class could hold ([`GpuLedger::grantable`]).
//!
//! What it could hold is worked out from the ledger's **total**, which is
//! the host's to set ([`GpuLedger::set_total`]). FastTIFF's viewer sets it to
//! its VRAM limit's share of what the driver says this process could have
//! ([`GpuLedger::capacity`]), and to a fixed figure where the driver cannot
//! say. The capacity is the driver's word when it was last asked
//! ([`GpuLedger::observe_driver`]), what it said was left, plus what the
//! ledger held then: so a texture leased since does not shrink it, and one
//! given back does not grow it. The driver stays the authority where it
//! speaks: the ledger counts the bytes textures hold as their formats pack
//! them, while a driver rounds every allocation up, holds the window's own
//! surfaces and the host's UI, and frees a destroyed texture when it gets
//! round to it. So it is asked again whenever a figure is about to decide
//! something — once a document or a volume, not once a frame, as the ask can
//! cost a system call or two — and with what is about to be replaced given
//! back first: a small texture may be carved out of memory wgpu holds
//! already, which the driver's figure does not show, and adding it to that
//! figure would count it twice.
//!
//! A ledger is one renderer's ([`GpuLedger::claim_for_renderer`]): its
//! grants are by class, so the 2D textures and the volume a grant is worked
//! out in the place of are the renderer's own, and its host sets the total
//! and notes the driver's word. Whatever else allocates on the same device
//! leases from that ledger under a class of its own — a registration's
//! batch under [`Class::Compute`], an atlas under [`Class::Atlas`] — and
//! comes off the renderer's grants. A second renderer on the device has a
//! ledger of its own, and its host splits the GPU between the two totals.
//!
//! Nothing here touches a GPU or runs per frame: a lease is taken when a
//! texture is made and given back when it is dropped, and a renderer that
//! keeps what it has makes no call here at all. The ledger is a mutex over a
//! handful of counters, `Send + Sync`, to be shared with whatever else
//! allocates on the same device.

use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

/// What GPU memory is held for: what a [`Lease`] is taken under, and what
/// [`GpuLedger::grantable`] is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    /// The 2D view's frame: each display channel's texture, at the size it
    /// was made for the window of the frame on show.
    Frame2d,
    /// The 3D volume held whole: its packed textures with every mip level,
    /// the textures a new volume is written into beside it while it is
    /// drawn, and the occupancy texture the ray-march skips empty space
    /// with.
    Volume,
    /// A volume held a brick at a time, in an atlas of slots.
    Atlas,
    /// Computation on the renderer's device: a registration's buffers.
    Compute,
    /// Off-screen render targets: the 3D view's reduced render while it
    /// moves, and a capture's tile. Not the buffer a capture is read back
    /// through, which is the host's memory, mapped for reading.
    Capture,
    /// What every view needs, held for the renderer's life: the LUT array
    /// the 2D and 3D views are coloured through.
    Shared,
}

impl Class {
    /// Every class, in the order [`LedgerReport::used`] lists them.
    pub const ALL: [Class; 6] = [
        Class::Frame2d,
        Class::Volume,
        Class::Atlas,
        Class::Compute,
        Class::Capture,
        Class::Shared,
    ];

    /// How many classes there are.
    pub const COUNT: usize = Class::ALL.len();

    /// Where the class is in [`ALL`](Self::ALL).
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The class as a word, for a report a person reads.
    pub const fn name(self) -> &'static str {
        match self {
            Class::Frame2d => "2D",
            Class::Volume => "volume",
            Class::Atlas => "atlas",
            Class::Compute => "compute",
            Class::Capture => "capture",
            Class::Shared => "shared",
        }
    }
}

/// The GPU memory one device's users hold, by [`Class`], and the total they
/// are held to; see the [module docs](self).
#[derive(Debug)]
pub struct GpuLedger {
    state: Mutex<State>,
}

#[derive(Clone, Copy, Debug)]
struct State {
    /// Bytes leased, by [`Class::index`].
    used: [u64; Class::COUNT],
    /// What the driver last said this process could have in all: what it
    /// said was left, plus what the ledger held then. `None` when it could
    /// not say, or was never asked.
    capacity: Option<u64>,
    /// What everything leased is held to (see [`GpuLedger::set_total`]).
    total: u64,
    /// Leases taken, resized and given back, counted.
    changes: u64,
    /// Whether a renderer leases from it ([`GpuLedger::claim_for_renderer`]).
    claimed: bool,
}

impl State {
    fn held(&self) -> u64 {
        self.used.iter().fold(0, |all, &u| all.saturating_add(u))
    }

    fn free(&self) -> u64 {
        self.total.saturating_sub(self.held())
    }
}

impl Default for GpuLedger {
    /// A ledger held to [`DEFAULT_TOTAL`](Self::DEFAULT_TOTAL) until its
    /// host sets another.
    fn default() -> Self {
        GpuLedger::new(GpuLedger::DEFAULT_TOTAL)
    }
}

impl GpuLedger {
    /// What a ledger is held to until its host sets a total of its own:
    /// 768 MiB, what FastTIFF's viewer takes for the GPU at its default VRAM
    /// limit where the driver will not say how much there is (in a browser,
    /// on Metal, and on an integrated GPU, whose "dedicated" memory is a
    /// carve-out of the computer's RAM, or nothing).
    pub const DEFAULT_TOTAL: u64 = 768 << 20;

    /// A ledger with nothing leased, held to `total` bytes.
    pub fn new(total: u64) -> GpuLedger {
        GpuLedger {
            state: Mutex::new(State {
                used: [0; Class::COUNT],
                capacity: None,
                total,
                changes: 0,
                claimed: false,
            }),
        }
    }

    /// Claim the ledger for the renderer that leases from it, which holds the
    /// claim for its life: a ledger is one renderer's (see the
    /// [module docs](self)). Each backend's `new` and `with_ledger` take it.
    ///
    /// # Panics
    ///
    /// When another renderer holds it. Its grants would take that one's 2D
    /// textures and volume for the caller's own, to be made again in their
    /// place, and each would size itself to all of the total.
    pub fn claim_for_renderer(self: &Arc<Self>) -> RendererClaim {
        let taken = std::mem::replace(&mut self.state().claimed, true);
        assert!(
            !taken,
            "this GpuLedger already has a renderer: a ledger is one renderer's, and a \
             second one on the device needs a ledger of its own"
        );
        RendererClaim {
            ledger: Arc::clone(self),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        // Nothing a panic can leave half done: each change is one statement.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Note what the driver says is left of this process's GPU memory now
    /// (`None`: it cannot say), and return the [capacity](Self::capacity) it
    /// makes: that, plus what the ledger holds. Until the next ask the
    /// capacity stands, whatever is leased and given back meanwhile.
    ///
    /// The ledger cannot ask the driver itself, nor does noting its word
    /// change the [total](Self::total): the host asks
    /// ([`ImageRenderer::gpu_headroom`](crate::ImageRenderer::gpu_headroom))
    /// when it is about to size something, notes the answer here, and sets
    /// the total it makes ([`set_total`](Self::set_total)). FastTIFF's viewer
    /// does both when it opens a document and when it plans a volume.
    pub fn observe_driver(&self, headroom: Option<u64>) -> Option<u64> {
        let mut state = self.state();
        state.capacity = headroom.map(|headroom| headroom.saturating_add(state.held()));
        state.capacity
    }

    /// What the driver said this process could have in all when it was
    /// last asked ([`observe_driver`](Self::observe_driver)): what it said
    /// was left, plus what the ledger held then. `None` when it could not
    /// say, or was never asked.
    pub fn capacity(&self) -> Option<u64> {
        self.state().capacity
    }

    /// Hold everything leased to `total` bytes from now on: what
    /// [`free`](Self::free), [`grantable`](Self::grantable) and
    /// [`try_lease`](Self::try_lease) answer by. Leases already taken are
    /// kept, even past it; nothing is taken back.
    pub fn set_total(&self, total: u64) {
        self.state().total = total;
    }

    /// What everything leased is held to (see [`set_total`](Self::set_total)).
    pub fn total(&self) -> u64 {
        self.state().total
    }

    /// Record an allocation already decided on: never refused. For what a
    /// renderer has to make — the textures of the frame it was asked to
    /// show, a volume sized from [`grantable`](Self::grantable) — where the
    /// driver, not the ledger, says whether there was room.
    pub fn lease(self: &Arc<Self>, class: Class, bytes: u64) -> Lease {
        let mut state = self.state();
        let used = &mut state.used[class.index()];
        *used = used.saturating_add(bytes);
        state.changes += 1;
        drop(state);
        Lease {
            ledger: Arc::clone(self),
            class,
            bytes,
        }
    }

    /// A lease of `bytes` under `class` if that much is free, else what
    /// stood in the way. For a user that sizes itself from the ledger and
    /// would rather be refused than crowd the others out: an atlas, a
    /// registration's batch.
    pub fn try_lease(self: &Arc<Self>, class: Class, bytes: u64) -> Result<Lease, Shortfall> {
        let mut state = self.state();
        let free = state.free();
        if bytes > free {
            let reclaimable = state.held() - state.used[class.index()];
            return Err(Shortfall {
                class,
                wanted: bytes,
                free,
                reclaimable,
            });
        }
        state.used[class.index()] += bytes;
        state.changes += 1;
        drop(state);
        Ok(Lease {
            ledger: Arc::clone(self),
            class,
            bytes,
        })
    }

    fn give_back(&self, class: Class, bytes: u64) {
        let mut state = self.state();
        let used = &mut state.used[class.index()];
        *used = used.saturating_sub(bytes);
        state.changes += 1;
    }

    /// Bytes leased under `class`.
    pub fn used(&self, class: Class) -> u64 {
        self.state().used[class.index()]
    }

    /// Bytes leased in all.
    pub fn held(&self) -> u64 {
        self.state().held()
    }

    /// Bytes of the [total](Self::total) not leased to anyone.
    pub fn free(&self) -> u64 {
        self.state().free()
    }

    /// The most `class` could hold in all: the [total](Self::total), less
    /// what every other class holds; what is free plus what it holds
    /// already, while the ledger is within its total, and less once a lower
    /// total leaves it holding past it. What a user that replaces what it
    /// holds — the 2D view's textures, a volume, an atlas — sizes the
    /// replacement from; one that adds to it can have
    /// [`free`](Self::free) more.
    pub fn grantable(&self, class: Class) -> u64 {
        let state = self.state();
        let others = state.held() - state.used[class.index()];
        state.total.saturating_sub(others)
    }

    /// The most `class` could hold in all once `other` has given back what
    /// it holds: [`grantable`](Self::grantable), with what `other` holds
    /// not counted. For a class shown in another's place: FastTIFF's viewer
    /// gives the 2D frame's textures back when it shows the 3D view where the
    /// VRAM limit would reduce the volume beside them, so the volume is sized
    /// in their place, and keeps the volume for a quick return when it shows
    /// the 2D view, which is sized in the volume's, until the GPU refuses
    /// the 2D textures beside it.
    ///
    /// Like every grant here, by class: what `class` and `other` hold is
    /// taken for the caller's, which a ledger with one renderer makes so
    /// ([`claim_for_renderer`](Self::claim_for_renderer)).
    pub fn grantable_in_place_of(&self, class: Class, other: Class) -> u64 {
        let state = self.state();
        let mut others = state.held() - state.used[class.index()];
        if other != class {
            others -= state.used[other.index()];
        }
        state.total.saturating_sub(others)
    }

    /// Everything the ledger knows, at once.
    pub fn report(&self) -> LedgerReport {
        let state = *self.state();
        LedgerReport {
            used: state.used,
            total: state.total,
            capacity: state.capacity,
            changes: state.changes,
        }
    }
}

/// A renderer's claim on the [`GpuLedger`] it leases from, held for its life
/// and given up when dropped ([`GpuLedger::claim_for_renderer`]).
#[must_use = "the claim is given up as soon as it is dropped"]
pub struct RendererClaim {
    ledger: Arc<GpuLedger>,
}

impl Drop for RendererClaim {
    fn drop(&mut self) {
        self.ledger.state().claimed = false;
    }
}

impl fmt::Debug for RendererClaim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RendererClaim").finish_non_exhaustive()
    }
}

/// GPU memory leased from a [`GpuLedger`]: held beside the texture or buffer
/// it covers, and given back when dropped.
#[must_use = "the bytes are given back as soon as the lease is dropped"]
pub struct Lease {
    ledger: Arc<GpuLedger>,
    class: Class,
    bytes: u64,
}

impl Lease {
    /// The bytes it holds.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// What it is held for.
    pub fn class(&self) -> Class {
        self.class
    }

    /// The allocation it covers was made again at another size, or let go
    /// of (`0`) ahead of its successor: hold `bytes` instead. Never refused,
    /// as [`GpuLedger::lease`]. Takes no lock when the size is unchanged, as
    /// on a 4D refill of a volume in place.
    pub fn resize(&mut self, bytes: u64) {
        if bytes == self.bytes {
            return;
        }
        let mut state = self.ledger.state();
        let used = &mut state.used[self.class.index()];
        *used = used.saturating_sub(self.bytes).saturating_add(bytes);
        state.changes += 1;
        self.bytes = bytes;
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.ledger.give_back(self.class, self.bytes);
    }
}

impl fmt::Debug for Lease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lease")
            .field("class", &self.class)
            .field("bytes", &self.bytes)
            .finish()
    }
}

/// Why [`GpuLedger::try_lease`] refused: `wanted` bytes under `class`, with
/// only `free` free.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shortfall {
    pub class: Class,
    pub wanted: u64,
    pub free: u64,
    /// What the other classes hold, which their owners could give back —
    /// the 2D view's textures while the view is 3D, a volume while it is
    /// not shown — for more to be free.
    pub reclaimable: u64,
}

impl fmt::Display for Shortfall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} of GPU memory wanted for {}, {} free ({} held elsewhere)",
            Mib(self.wanted),
            self.class.name(),
            Mib(self.free),
            Mib(self.reclaimable)
        )
    }
}

impl std::error::Error for Shortfall {}

/// What a [`GpuLedger`] knows, as [`GpuLedger::report`] found it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LedgerReport {
    /// Bytes leased, by class, in [`Class::ALL`]'s order.
    pub used: [u64; Class::COUNT],
    /// What everything leased is held to ([`GpuLedger::total`]).
    pub total: u64,
    /// What the driver said this process could have in all
    /// ([`GpuLedger::capacity`]); `None` when it could not say, or was never
    /// asked.
    pub capacity: Option<u64>,
    /// How many times a lease was taken, resized or given back: a count
    /// that moves only when GPU memory is allocated or freed, never on a
    /// frame that keeps what it has.
    pub changes: u64,
}

impl LedgerReport {
    /// Bytes leased under `class`.
    pub fn used(&self, class: Class) -> u64 {
        self.used[class.index()]
    }

    /// Bytes leased in all.
    pub fn held(&self) -> u64 {
        self.used.iter().fold(0, |all, &u| all.saturating_add(u))
    }

    /// Bytes of the total not leased to anyone.
    pub fn free(&self) -> u64 {
        self.total.saturating_sub(self.held())
    }
}

impl fmt::Display for LedgerReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, class) in Class::ALL.iter().enumerate() {
            let sep = if i == 0 { "" } else { ", " };
            write!(f, "{sep}{} {}", class.name(), Mib(self.used(*class)))?;
        }
        write!(
            f,
            "; {} held of {}, {} free",
            Mib(self.held()),
            Mib(self.total),
            Mib(self.free())
        )?;
        match self.capacity {
            Some(c) => write!(f, " (the driver said this process could have {})", Mib(c)),
            None => write!(f, " (the driver cannot say how much there is)"),
        }
    }
}

/// Bytes, said in MiB.
struct Mib(u64);

impl fmt::Display for Mib {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.1} MiB", self.0 as f64 / (1u64 << 20) as f64)
    }
}

#[cfg(test)]
#[path = "budget_tests.rs"]
mod tests;
