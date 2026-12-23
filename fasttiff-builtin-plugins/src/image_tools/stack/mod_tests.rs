//! The stack tools move planes and compute nothing: each plane is read once,
//! in the stack's own type, and handed on as it was read. Held here against
//! a host that counts its reads and whose every plane is its own; the
//! selection arithmetic is in `slices_tests.rs`, and the runs on real stacks,
//! through the C boundary, are in `tests/it`.

use super::*;
use crate::image_tools::test_host::{signed, Mock, Reads};
use fasttiff_plugin_api::{ParamValue, Params, PixelType, Plane, PlaneData, Plugin};

const TYPES: [PixelType; 7] = [
    PixelType::U8,
    PixelType::U16,
    PixelType::I16,
    PixelType::F32,
    PixelType::U32,
    PixelType::I32,
    PixelType::F64,
];

/// Two channels, five slices, three frames.
const CZT: [usize; 3] = [2, 5, 3];

fn params(values: &[(&str, ParamValue)]) -> Params {
    let mut p = Params::new();
    for (key, value) in values {
        p.set(*key, value.clone());
    }
    p
}

/// Run `tool` with `params` on a stack of each type, taking the result
/// whole and as it is made, and hold every document it made to `want` — the
/// planes, by their coordinates in the source, of each document — as the
/// host handed them over, in the stack's own type, with each read once and
/// none as `f32` or for display.
fn moves_planes_as_read(tool: &mut dyn Plugin, params: &Params, want: &[Vec<Plane>], what: &str) {
    for ty in TYPES {
        for streams in [false, true] {
            let mut host = Mock::new(ty, (6, 4), CZT);
            if streams {
                host = host.streaming();
            }
            let out = tool.run(&mut host, params).unwrap();
            let results = host.results(out);
            assert_eq!(results.len(), want.len(), "{what}: documents");
            for (d, ((kind, planes), coords)) in results.iter().zip(want).enumerate() {
                assert_eq!(*kind, ty, "{what}: document {d} keeps the stack's type");
                let expected: Vec<PlaneData> = coords.iter().map(|&p| host.plane(p)).collect();
                assert!(
                    planes == &expected,
                    "{what} {ty:?} streamed {streams}: document {d} is not the planes \
                     {coords:?} as read"
                );
            }
            let read = want.iter().map(Vec::len).sum();
            assert_eq!(
                host.reads,
                Reads {
                    native: read,
                    f32: 0,
                    u16: 0
                },
                "{what} {ty:?}"
            );
        }
    }
}

/// The planes of every channel at each `(z, t)`, in order: a result's
/// `xyczt` order when `pairs` walk z within t.
fn every_channel(pairs: impl IntoIterator<Item = (usize, usize)>) -> Vec<Plane> {
    pairs
        .into_iter()
        .flat_map(|(z, t)| (0..CZT[0]).map(move |c| Plane::new(c, z, t)))
        .collect()
}

fn z_within_t(zs: &[usize], ts: &[usize]) -> Vec<(usize, usize)> {
    ts.iter()
        .flat_map(|&t| zs.iter().map(move |&z| (z, t)))
        .collect()
}

#[test]
fn slice_keeper_keeps_the_planes_as_read() {
    // Slices 2 to 5 in the dialog, every other one: indices 1 and 3.
    let p = params(&[
        ("axis", ParamValue::Choice(0)),
        ("first", ParamValue::Int(2)),
        ("last", ParamValue::Int(5)),
        ("increment", ParamValue::Int(2)),
    ]);
    let want = every_channel(z_within_t(&[1, 3], &[0, 1, 2]));
    moves_planes_as_read(&mut SliceKeeper, &p, &[want], "keep");
}

#[test]
fn slice_remover_keeps_the_rest_as_read() {
    let p = params(&[
        ("axis", ParamValue::Choice(0)),
        ("first", ParamValue::Int(2)),
        ("last", ParamValue::Int(5)),
        ("increment", ParamValue::Int(2)),
    ]);
    let want = every_channel(z_within_t(&[0, 2, 4], &[0, 1, 2]));
    moves_planes_as_read(&mut SliceRemover, &p, &[want], "remove");
}

#[test]
fn slice_order_invert_reverses_the_planes_as_read() {
    // Along T, the second axis on offer.
    let p = params(&[("axis", ParamValue::Choice(1))]);
    let want = every_channel(z_within_t(&[0, 1, 2, 3, 4], &[2, 1, 0]));
    moves_planes_as_read(&mut SliceOrderInvert, &p, &[want], "reverse");
}

#[test]
fn split_channels_hands_on_each_channels_planes_as_read() {
    let want: Vec<Vec<Plane>> = (0..CZT[0])
        .map(|c| {
            z_within_t(&[0, 1, 2, 3, 4], &[0, 1, 2])
                .into_iter()
                .map(|(z, t)| Plane::new(c, z, t))
                .collect()
        })
        .collect();
    moves_planes_as_read(&mut SplitChannels, &Params::new(), &want, "split channels");
}

#[test]
fn split_stack_hands_on_both_parts_as_read() {
    // Along Z, before the third slice.
    let p = params(&[
        ("axis", ParamValue::Choice(1)),
        ("first", ParamValue::Int(3)),
    ]);
    let want = [
        every_channel(z_within_t(&[0, 1], &[0, 1, 2])),
        every_channel(z_within_t(&[2, 3, 4], &[0, 1, 2])),
    ];
    moves_planes_as_read(&mut SplitStack, &p, &want, "split stack");
}

/// Keeping slices of a signed 16-bit stack keeps its samples' bits, the
/// most negative, -1 and the most positive among them: what a tool that
/// read `f32` and rounded it back also gave, but here nothing was rounded.
#[test]
fn keeping_slices_of_a_signed_stack_keeps_its_negatives_bit_for_bit() {
    let mut host = Mock::new(PixelType::I16, (6, 4), CZT);
    let p = params(&[
        ("axis", ParamValue::Choice(0)),
        ("first", ParamValue::Int(1)),
        ("last", ParamValue::Int(1)),
    ]);
    let out = SliceKeeper.run(&mut host, &p).unwrap();
    let (_, planes) = host.results(out).remove(0);
    for (plane, at) in planes
        .iter()
        .zip(every_channel(z_within_t(&[0], &[0, 1, 2])))
    {
        let got = signed(plane);
        assert_eq!(got, signed(&host.plane(at)), "{at:?}");
        for extreme in [i16::MIN, -1, i16::MAX] {
            assert!(got.contains(&extreme), "{at:?}: {extreme} kept");
        }
    }
    assert_eq!(host.reads.f32, 0);
}
