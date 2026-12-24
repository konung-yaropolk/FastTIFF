use super::*;

const MIB: u64 = 1 << 20;

/// A lease holds its bytes under its class until it is dropped, and a
/// resize moves them; what is free is what the total less all of it leaves.
#[test]
fn a_lease_holds_its_bytes_until_dropped() {
    let ledger = Arc::new(GpuLedger::new(1024 * MIB));
    let mut frame = ledger.lease(Class::Frame2d, 100 * MIB);
    let volume = ledger.lease(Class::Volume, 300 * MIB);
    assert_eq!(ledger.used(Class::Frame2d), 100 * MIB);
    assert_eq!(ledger.used(Class::Volume), 300 * MIB);
    assert_eq!(ledger.held(), 400 * MIB);
    assert_eq!(ledger.free(), 624 * MIB);
    frame.resize(40 * MIB);
    assert_eq!((frame.bytes(), frame.class()), (40 * MIB, Class::Frame2d));
    assert_eq!(ledger.used(Class::Frame2d), 40 * MIB);
    assert_eq!(ledger.free(), 684 * MIB);
    drop(volume);
    assert_eq!(ledger.used(Class::Volume), 0);
    assert_eq!(ledger.free(), 984 * MIB);
    drop(frame);
    assert_eq!(ledger.report().held(), 0);
    assert_eq!(ledger.free(), 1024 * MIB);
}

/// What a class could hold in all is the total less what the others hold,
/// what is free plus what it holds: the 2D view's textures and a volume are
/// sized as replacements of their own. Shown in another's place, a class
/// may have that one's too; what every view needs stays off all of them.
#[test]
fn a_class_may_hold_what_is_free_and_what_it_has() {
    let ledger = Arc::new(GpuLedger::default());
    assert_eq!(ledger.total(), 768 * MIB);
    assert_eq!(ledger.grantable(Class::Volume), 768 * MIB);
    let _frame = ledger.lease(Class::Frame2d, 256 * MIB);
    let _volume = ledger.lease(Class::Volume, 200 * MIB);
    let _lut = ledger.lease(Class::Shared, 6 * 1024);
    let shared = 6 * 1024;
    assert_eq!(ledger.free(), (768 - 256 - 200) * MIB - shared);
    assert_eq!(ledger.grantable(Class::Volume), (768 - 256) * MIB - shared);
    assert_eq!(ledger.grantable(Class::Frame2d), (768 - 200) * MIB - shared);
    assert_eq!(ledger.grantable(Class::Compute), (768 - 456) * MIB - shared);
    for (class, other) in [
        (Class::Volume, Class::Frame2d),
        (Class::Frame2d, Class::Volume),
    ] {
        assert_eq!(
            ledger.grantable_in_place_of(class, other),
            768 * MIB - shared,
            "{class:?} in place of {other:?}"
        );
    }
    assert_eq!(
        ledger.grantable_in_place_of(Class::Volume, Class::Volume),
        ledger.grantable(Class::Volume),
        "a class in its own place is counted once"
    );
}

/// The capacity is the driver's word plus what was held when it said it,
/// and stands between asks; the total is the host's, and moves only when
/// it is set. Asked again, the driver's new word stands; a driver that
/// cannot say leaves none.
#[test]
fn the_capacity_is_the_drivers_word_and_the_total_the_hosts() {
    let ledger = Arc::new(GpuLedger::default());
    let frame = ledger.lease(Class::Frame2d, 64 * MIB);
    assert_eq!(ledger.capacity(), None, "never asked");
    assert_eq!(ledger.observe_driver(Some(1000 * MIB)), Some(1064 * MIB));
    assert_eq!(ledger.capacity(), Some(1064 * MIB));
    assert_eq!(ledger.total(), 768 * MIB, "noting it sets no total");
    ledger.set_total(1064 * MIB / 2);
    assert_eq!(ledger.free(), 532 * MIB - 64 * MIB);
    let volume = ledger.lease(Class::Volume, 300 * MIB);
    drop(frame);
    assert_eq!(
        ledger.capacity(),
        Some(1064 * MIB),
        "leases move no capacity"
    );
    assert_eq!(ledger.free(), 232 * MIB);
    // The driver rounds up and has its own: its word wins.
    assert_eq!(ledger.observe_driver(Some(600 * MIB)), Some(900 * MIB));
    // Leased past the total: nothing is free, nothing wraps, and a class
    // may hold the total at most, less what the others hold.
    ledger.set_total(100 * MIB);
    assert_eq!(ledger.free(), 0);
    assert_eq!(ledger.grantable(Class::Volume), 100 * MIB);
    assert_eq!(ledger.grantable(Class::Frame2d), 0);
    let frame = ledger.lease(Class::Frame2d, 30 * MIB);
    assert_eq!(ledger.grantable(Class::Volume), 70 * MIB);
    assert_eq!(ledger.grantable(Class::Frame2d), 0);
    assert_eq!(
        ledger.grantable_in_place_of(Class::Frame2d, Class::Volume),
        100 * MIB
    );
    drop(frame);
    assert_eq!(ledger.observe_driver(None), None);
    assert_eq!(ledger.capacity(), None);
    drop(volume);
}

/// The report says what each class holds, the total and capacity, and how
/// often a lease changed; and reads as a sentence.
#[test]
fn the_report_says_everything_at_once() {
    let ledger = Arc::new(GpuLedger::default());
    assert_eq!(
        ledger.report(),
        LedgerReport {
            used: [0; Class::COUNT],
            total: GpuLedger::DEFAULT_TOTAL,
            capacity: None,
            changes: 0,
        }
    );
    let mut capture = ledger.lease(Class::Capture, 4 * MIB);
    capture.resize(4 * MIB);
    let _atlas = ledger.lease(Class::Atlas, 3 * MIB / 2);
    let report = ledger.report();
    assert_eq!(report.used(Class::Capture), 4 * MIB);
    assert_eq!(report.used(Class::Atlas), 3 * MIB / 2);
    assert_eq!(report.held(), 11 * MIB / 2);
    assert_eq!(report.free(), 768 * MIB - 11 * MIB / 2);
    assert_eq!(report.changes, 2, "a resize to the same size is no change");
    assert_eq!(
        report.to_string(),
        "2D 0.0 MiB, volume 0.0 MiB, atlas 1.5 MiB, compute 0.0 MiB, capture 4.0 MiB, \
         shared 0.0 MiB; 5.5 MiB held of 768.0 MiB, 762.5 MiB free (the driver cannot \
         say how much there is)"
    );
    ledger.observe_driver(Some(100 * MIB));
    assert!(ledger
        .report()
        .to_string()
        .ends_with("(the driver said this process could have 105.5 MiB)"));
    drop(capture);
    assert_eq!(ledger.report().changes, 3);
}

/// A lease is held to what is free only when asked to be: refused, it says
/// what was wanted, what was free and what the other classes hold.
#[test]
fn try_lease_refuses_past_what_is_free() {
    let ledger = Arc::new(GpuLedger::new(100 * MIB));
    let _frame = ledger.lease(Class::Frame2d, 30 * MIB);
    let _volume = ledger.lease(Class::Volume, 50 * MIB);
    let refused = ledger.try_lease(Class::Atlas, 21 * MIB).unwrap_err();
    assert_eq!(
        refused,
        Shortfall {
            class: Class::Atlas,
            wanted: 21 * MIB,
            free: 20 * MIB,
            reclaimable: 80 * MIB,
        }
    );
    assert_eq!(
        refused.to_string(),
        "21.0 MiB of GPU memory wanted for atlas, 20.0 MiB free (80.0 MiB held elsewhere)"
    );
    // What a class holds itself is not someone else's to give back.
    let refused = ledger.try_lease(Class::Volume, 21 * MIB).unwrap_err();
    assert_eq!(refused.reclaimable, 30 * MIB);
    assert_eq!(ledger.report().changes, 2, "a refusal changes nothing");
    let atlas = ledger
        .try_lease(Class::Atlas, 20 * MIB)
        .expect("exactly fits");
    assert_eq!(ledger.free(), 0);
    drop(atlas);
    assert_eq!(ledger.free(), 20 * MIB);
}

/// A ledger is one renderer's: a second one's claim is refused, as its
/// grants by class would take the first one's 2D textures and volume for
/// its own (two renderers each sized to all of the total, as the probe that
/// found it had it, held 4096 bytes of a 2918-byte total). Other users of
/// the device lease beside the renderer, under classes of their own, and
/// come off its grants. Given up with the first, the claim is another's.
#[test]
fn a_ledger_is_one_renderers() {
    let ledger = Arc::new(GpuLedger::new(1024 * MIB));
    let claim = ledger.claim_for_renderer();
    let second = std::panic::catch_unwind(|| ledger.claim_for_renderer());
    assert!(second.is_err(), "a second renderer's claim");
    let _frame = ledger.lease(Class::Frame2d, 300 * MIB);
    let _batch = ledger.try_lease(Class::Compute, 200 * MIB).expect("room");
    assert_eq!(
        ledger.grantable_in_place_of(Class::Volume, Class::Frame2d),
        824 * MIB,
        "the renderer's volume, in its 2D textures' place, beside the batch"
    );
    drop(claim);
    let _again = ledger.claim_for_renderer();
    assert!(format!("{_again:?}").starts_with("RendererClaim"));
}

/// The ledger is shared with whatever else allocates on the device, on any
/// thread, and a lease is handed to it to hold.
#[test]
fn the_ledger_and_its_leases_go_between_threads() {
    fn shared<T: Send + Sync + 'static>() {}
    shared::<GpuLedger>();
    shared::<Lease>();
    let ledger = Arc::new(GpuLedger::default());
    let leases: Vec<Lease> = std::thread::scope(|s| {
        let spawned: Vec<_> = (0..4)
            .map(|_| s.spawn(|| ledger.lease(Class::Compute, MIB)))
            .collect();
        spawned.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert_eq!(ledger.used(Class::Compute), 4 * MIB);
    drop(leases);
    assert_eq!(ledger.used(Class::Compute), 0);
}

/// Random leases, resizes, drops, driver asks and totals, checked at every
/// step: what try_lease grants never takes the ledger past its total, every
/// class holds exactly what its live leases hold (so a dropped lease gave
/// back exactly its bytes), a refusal reports what was wanted, what was free
/// and what the other classes hold, and the capacity is the driver's last
/// word plus what was held when it said it.
#[test]
fn random_leases_keep_the_books() {
    // xorshift64*, seeded: the same run every time.
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move |n: u64| {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        seed.wrapping_mul(0x2545_F491_4F6C_DD1D) % n
    };
    let ledger = Arc::new(GpuLedger::new(2048 * MIB));
    let mut total = 2048 * MIB;
    let mut capacity = None;
    let mut live: Vec<Lease> = Vec::new();
    for step in 0..20_000 {
        let class = Class::ALL[next(Class::COUNT as u64) as usize];
        match next(11) {
            0..=3 => {
                let bytes = next(600 * MIB);
                let free = ledger.free();
                match ledger.try_lease(class, bytes) {
                    Ok(lease) => {
                        assert!(bytes <= free, "step {step}: granted {bytes} of {free}");
                        assert_eq!(ledger.free(), free - bytes, "step {step}");
                        assert!(ledger.held() <= total, "step {step}: past the total");
                        live.push(lease);
                    }
                    Err(short) => {
                        let held: u64 = live
                            .iter()
                            .filter(|l| l.class() != class)
                            .map(Lease::bytes)
                            .sum();
                        assert_eq!(
                            short,
                            Shortfall {
                                class,
                                wanted: bytes,
                                free,
                                reclaimable: held,
                            },
                            "step {step}"
                        );
                        assert!(bytes > free);
                    }
                }
            }
            4..=6 if !live.is_empty() => {
                let lease = live.swap_remove(next(live.len() as u64) as usize);
                let (class, bytes) = (lease.class(), lease.bytes());
                let (before, all) = (ledger.used(class), ledger.held());
                drop(lease);
                assert_eq!(ledger.used(class), before - bytes, "step {step}");
                assert_eq!(ledger.held(), all - bytes, "step {step}");
            }
            7 if !live.is_empty() => {
                // Shrunk only: a resize is never refused, and growing past
                // what is free is not what this checks.
                let i = next(live.len() as u64) as usize;
                let to = next(live[i].bytes() + 1);
                let (class, from) = (live[i].class(), live[i].bytes());
                let before = ledger.used(class);
                live[i].resize(to);
                assert_eq!(ledger.used(class), before - (from - to), "step {step}");
            }
            8 => {
                let headroom = next(2048 * MIB);
                capacity = Some(headroom + ledger.held());
                assert_eq!(ledger.observe_driver(Some(headroom)), capacity);
            }
            9 => {
                capacity = None;
                assert_eq!(ledger.observe_driver(None), None);
            }
            10 => {
                // The host's total: a share of the capacity, or a fixed one.
                total = match capacity {
                    Some(c) => c / 100 * (25 + next(76)),
                    None => next(2048 * MIB),
                };
                ledger.set_total(total);
            }
            _ => {}
        }
        let report = ledger.report();
        for class in Class::ALL {
            let held: u64 = live
                .iter()
                .filter(|l| l.class() == class)
                .map(Lease::bytes)
                .sum();
            assert_eq!(report.used(class), held, "step {step}: {class:?}");
            let others = report.held() - held;
            assert_eq!(
                ledger.grantable(class),
                total.saturating_sub(others),
                "step {step}: {class:?}"
            );
            if report.held() <= total {
                assert_eq!(ledger.grantable(class), report.free() + held);
            }
            for other in Class::ALL {
                let both = if other == class {
                    held
                } else {
                    held + report.used(other)
                };
                assert_eq!(
                    ledger.grantable_in_place_of(class, other),
                    total.saturating_sub(report.held() - both),
                    "step {step}: {class:?} in place of {other:?}"
                );
            }
        }
        assert_eq!(report.capacity, capacity, "step {step}");
        assert_eq!(report.total, total, "step {step}");
        // Free is what the total leaves: more as leases are given back, none
        // (and no wrap) once the total is set below what is held.
        assert_eq!(
            report.free(),
            total.saturating_sub(report.held()),
            "step {step}"
        );
    }
    drop(live);
    assert_eq!(ledger.report().held(), 0);
}
