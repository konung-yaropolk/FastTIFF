use super::*;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// What the limits of the open accounts come to.
fn granted(memory: &MemoryBudget) -> u128 {
    let report = memory.report();
    report.iter().map(|a| u128::from(a.limit)).sum()
}

#[test]
fn a_budget_is_shared_between_threads() {
    fn send_sync_static<T: Send + Sync + 'static>() {}
    send_sync_static::<MemoryBudget>();
    send_sync_static::<Account>();
}

/// While the shares fit in the total, each account has the whole of its own,
/// and how much is left over makes no difference to it.
#[test]
fn an_account_holds_its_whole_share_while_the_shares_fit() {
    let memory = MemoryBudget::new(GIB);
    let a = memory.register("a", 384 * MIB);
    assert_eq!(a.limit(), 384 * MIB);
    let b = memory.register("b", 640 * MIB);
    assert_eq!((a.limit(), b.limit()), (384 * MIB, 640 * MIB));
    // Anything at all is within a budget with no total.
    let any = MemoryBudget::default();
    let c = any.register("c", 384 * MIB);
    assert_eq!(c.limit(), 384 * MIB);
}

/// Where they do not, each is cut in proportion, whoever came first, and has
/// its whole share again once there is room.
#[test]
fn shares_past_the_total_are_cut_in_proportion() {
    let memory = MemoryBudget::new(600);
    let a = memory.register("a", 400);
    let b = memory.register("b", 800);
    assert_eq!((a.limit(), b.limit()), (200, 400));
    b.set_share(400);
    assert_eq!((a.limit(), b.limit()), (300, 300));
    b.set_share(200);
    assert_eq!((a.limit(), b.limit()), (400, 200));
    memory.set_total(60);
    assert_eq!((a.limit(), b.limit()), (40, 20));
    drop(b);
    assert_eq!(a.limit(), 60);
    memory.set_total(0);
    assert_eq!(a.limit(), 0);
}

/// A leftover account has what the others' shares leave, at most its own,
/// and cuts none of them: they keep their whole shares, or the cut the total
/// makes among them alone. Two leftover accounts share the rest in
/// proportion.
#[test]
fn a_leftover_account_has_what_the_others_leave() {
    let memory = MemoryBudget::new(GIB);
    let rest = memory.register_leftover("rest", GIB);
    assert_eq!(rest.limit(), GIB, "alone");
    let bands = memory.register("bands", 384 * MIB);
    assert_eq!((bands.limit(), rest.limit()), (384 * MIB, 640 * MIB));
    let idle = memory.register("idle", 32 * MIB);
    assert_eq!(rest.limit(), 608 * MIB);
    assert_eq!(bands.limit(), 384 * MIB, "not cut by the leftover");
    // At most its own share.
    rest.set_share(100 * MIB);
    assert_eq!(rest.limit(), 100 * MIB);
    rest.set_share(GIB);
    // Two of them split the rest in proportion.
    let more = memory.register_leftover("more", 608 * MIB);
    assert_eq!(rest.limit() + more.limit(), 608 * MIB - 1);
    assert_eq!(rest.limit(), 400_021_463);
    drop(more);
    // The others past the total: they are cut among themselves, and nothing
    // is left.
    memory.set_total(200 * MIB);
    assert_eq!(rest.limit(), 0);
    assert_eq!(bands.limit() + idle.limit(), 200 * MIB - 1, "rounded down");
    assert!(bands.limit() > 0 && idle.limit() > 0);
    drop((bands, idle));
    assert_eq!(rest.limit(), 200 * MIB);
}

/// Whatever is registered, resized and dropped, in whatever order, the limits
/// never come to more than the total: what the budget is for.
#[test]
fn limits_never_add_up_to_more_than_the_total() {
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut random = |below: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % below
    };
    let memory = MemoryBudget::new(0);
    let mut open: Vec<Account> = Vec::new();
    for step in 0..2_000 {
        // Sizes from bytes to terabytes, and now and then "any amount".
        let bits = random(42);
        let size = random(2 << bits);
        let share = match random(8) {
            0 => u64::MAX - random(3),
            _ => size,
        };
        match random(5) {
            0 if open.len() < 12 => open.push(memory.register("x", share)),
            1 if open.len() < 12 => open.push(memory.register_leftover("y", share)),
            2 if !open.is_empty() => drop(open.swap_remove(random(open.len() as u64) as usize)),
            3 if !open.is_empty() => open[random(open.len() as u64) as usize].set_share(share),
            _ => memory.set_total(size),
        }
        let total = memory.total();
        assert!(
            granted(&memory) <= u128::from(total),
            "step {step}: {:?}",
            memory
        );
        assert_eq!(memory.report().len(), open.len(), "step {step}");
    }
}

/// Totals past 4 GiB are exact: nothing of them goes through a `usize`, which
/// on wasm32 would make one of 6 GiB 2 GiB and one of 4 GiB nothing, and the
/// product a cut is worked out from does not fit in a `u64` either.
#[test]
fn a_total_past_4_gib_does_not_wrap() {
    let memory = MemoryBudget::new(6 * GIB);
    assert_eq!(memory.total(), 6_442_450_944);
    let a = memory.register("a", 4 * GIB);
    assert_eq!(a.limit(), 4 * GIB);
    // 4 GiB x 6 GiB is 2^64 and half as much again.
    let b = memory.register("b", 4 * GIB);
    assert_eq!((a.limit(), b.limit()), (3 * GIB, 3 * GIB));

    a.charge(3 * GIB);
    assert!(!a.over_budget());
    a.charge(1);
    assert!(a.over_budget(), "one byte past 3 GiB");
    assert_eq!(a.used(), 3 * GIB + 1);
}

/// An account is over past its limit, not at it, and one account's charges
/// are nothing to another: a cache evicts for what it holds itself.
#[test]
fn an_account_is_over_budget_for_its_own_charges_alone() {
    let memory = MemoryBudget::new(200);
    let a = memory.register("a", 100);
    let b = memory.register("b", 100);
    a.charge(60);
    a.charge(40);
    assert!(!a.over_budget());
    a.charge(1);
    assert!(a.over_budget() && !b.over_budget());
    a.release(41);
    assert!(!a.over_budget());
    assert_eq!((a.used(), b.used()), (60, 0));

    // A limit that moved is found out about by asking.
    memory.set_total(80);
    assert_eq!(a.limit(), 40);
    assert!(a.over_budget());
}

/// What is dropped with something still charged to it, as a cache is with its
/// entries, leaves the books.
#[test]
fn dropping_an_account_gives_everything_back() {
    let memory = MemoryBudget::new(100);
    let kept = memory.register("kept", 100);
    let gone = memory.clone().register("gone", 100);
    gone.charge(50);
    kept.charge(7);
    let report = memory.report();
    let line = |name, limit, used| AccountReport { name, limit, used };
    assert_eq!(report, [line("kept", 50, 7), line("gone", 50, 50)]);
    drop(gone);
    assert_eq!(memory.report(), [line("kept", 100, 7)]);
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "5 bytes released of 3 held")]
fn releasing_what_was_never_charged_is_a_bug() {
    let account = MemoryBudget::default().register("a", 10);
    account.charge(3);
    account.release(5);
}

/// A cache of things of one size asks in whole ones: alone, for the whole
/// ones its claim holds; beside another, for the least share that gives it
/// as many as its claim would, the part of one over going to the other.
#[test]
fn a_share_in_units_holds_back_no_part_of_one() {
    let memory = MemoryBudget::new(1000);
    let volumes = memory.register_leftover("volumes", 0);
    // Alone: 3 of 300 in a claim of 1000.
    assert_eq!(volumes.set_share_in_units(1000, 300), 900);
    assert_eq!(volumes.limit(), 900);

    // Beside planes asking for 1000: a claim of 4000 is four fifths of the
    // 1000, 800, two units; the planes have the 400 left, not 200.
    let planes = memory.register_leftover("planes", 1000);
    assert_eq!(volumes.set_share_in_units(4000, 300), 600);
    let (v, p) = (volumes.limit(), planes.limit());
    assert!((600..900).contains(&v), "{v}");
    assert_eq!(p, 1000 - 600, "the part of a unit is theirs");
    assert!(u128::from(v + p) <= 1000);

    // A claim with no whole unit in it asks for nothing.
    assert_eq!(volumes.set_share_in_units(4000, 900), 0);
    assert_eq!((volumes.limit(), planes.limit()), (0, 1000));

    // Units of a byte: the claim's limit itself.
    assert_eq!(volumes.set_share_in_units(4000, 0), 800);
    assert_eq!(volumes.limit(), 800);
}

/// What a share in units gives is what the limit then is, for ordinary
/// accounts and leftover ones, cut or not, and never more than the total.
#[test]
fn a_share_in_units_gives_the_units_it_says() {
    for total in [0, 1, 999, 1000, 4096, GIB, 5 * GIB] {
        for unit in [1, 7, 300, 293 * MIB] {
            for claim in [0, 1, 1000, 4 * GIB] {
                let memory = MemoryBudget::new(total);
                let _bands = memory.register("bands", total / 3);
                let planes = memory.register_leftover("planes", GIB);
                for leftover in [true, false] {
                    let account = match leftover {
                        true => memory.register_leftover("units", 0),
                        false => memory.register("units", 0),
                    };
                    let whole = account.set_share_in_units(claim, unit);
                    let limit = account.limit();
                    assert_eq!(whole % unit, 0);
                    assert!(
                        whole <= limit && limit < whole + unit,
                        "{total} {unit} {claim} {leftover}: {whole} {limit}"
                    );
                    account.set_share(claim);
                    assert_eq!(whole, account.limit() / unit * unit, "as the claim");
                    assert!(granted(&memory) <= u128::from(total));
                    let _ = planes.limit();
                }
            }
        }
    }
}
