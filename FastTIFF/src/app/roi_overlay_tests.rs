use super::*;
use crate::app::{
    headless::{stack, Headless},
    Target,
};
use fast_tiff_viewer::save::{save_to_bytes, SaveSource};

fn rectangle() -> Vec<u8> {
    let mut b = vec![0; 64];
    b[..4].copy_from_slice(b"Iout");
    b[4..6].copy_from_slice(&228u16.to_be_bytes());
    b[6] = 1;
    b[12..14].copy_from_slice(&8u16.to_be_bytes());
    b[14..16].copy_from_slice(&10u16.to_be_bytes());
    b
}

#[test]
fn roi_requires_an_image_and_a_compatible_space() {
    let mut h = Headless::new(Target::Desktop);
    let open = |h: &mut Headless| h.open(Opened::Bytes(rectangle().into(), "outside.roi".into()));
    open(&mut h);
    assert!(h.app.status.as_deref().unwrap().contains("Open an image"));
    h.open_bytes(stack(4, 4, 2), "small.tif");
    let original = h.app.document_generation();
    open(&mut h);
    h.run_until("incompatible ROI rejected", |app| {
        app.status
            .as_deref()
            .is_some_and(|s| s.contains("outside this document"))
    });
    assert_eq!(h.app.document_generation(), original);
    assert!(h.app.core.document().unwrap().overlay_records().is_empty());
}

#[test]
fn imported_points_and_shapes_survive_counter_and_save_as() {
    let mut h = Headless::new(Target::Desktop);
    h.open_bytes(stack(16, 12, 3), "original.tif");
    h.app.roi_action(Action::PointCounter, &h.ctx);
    h.open(Opened::Bytes(rectangle().into(), "area.roi".into()));
    h.run_until("area attached", |app| app.regions.shapes.len() == 1);
    let point = PointRoi {
        name: "cells".into(),
        color: [4, 5, 6],
        hyperstack_position: [0; 3],
        points: vec![fast_tiff_lib::RoiPoint {
            x: 4.5,
            y: 5.5,
            position: 2,
        }],
    };
    let mut point_bytes = point.to_imagej_bytes();
    point_bytes[52] = 3; // ImageJ circle marker
    h.open(Opened::Bytes(
        point_bytes.clone().into(),
        "markers.roi".into(),
    ));
    h.run_until("points added to active counter", |app| {
        app.tools
            .point_counter
            .as_ref()
            .unwrap()
            .counter
            .points
            .len()
            == 1
    });
    let doc = h.app.core.document().unwrap();
    let bytes = save_to_bytes(&SaveSource::of(doc), &mut |_| true).unwrap();
    h.open_bytes(bytes, "saved.tif");
    assert!(!h.app.regions.visible);
    h.app.roi_action(Action::Show, &h.ctx);
    assert_eq!(h.app.regions.shapes.len(), 2);
    assert_eq!(h.app.regions.shapes[0].name, "area");
    assert_eq!(h.app.core.document().unwrap().overlay(), &[point]);
    assert_eq!(
        h.app.core.document().unwrap().overlay_records()[1].as_ref(),
        point_bytes
    );
}

#[test]
fn plane_positions_match_channels_and_zero_axes_are_global() {
    let planes = [(6, [2, 1, 3])];
    assert!(on_plane(6, [0; 3], &planes));
    assert!(on_plane(0, [0, 0, 3], &planes));
    assert!(!on_plane(0, [1, 0, 3], &planes));
    assert!(!on_plane(5, [0; 3], &planes));
}

#[test]
fn labelled_roi_is_painted_only_on_its_assigned_plane() {
    let mut h = Headless::new(Target::Desktop);
    h.open_bytes(stack(64, 48, 8), "time.tif");
    let mut bytes = rectangle();
    bytes[50..52].copy_from_slice(&24u16.to_be_bytes()); // overlay labels and names
    bytes[56..60].copy_from_slice(&2u32.to_be_bytes());
    h.open(Opened::Bytes(bytes.into(), "my-marker.roi".into()));
    h.run_until("ROI attached", |app| app.regions.visible);
    assert!(!h.drew("my-marker"));
    h.app.core.document_mut().unwrap().set_frame(1);
    h.frame();
    assert!(h.drew("my-marker"));
    h.app.core.document_mut().unwrap().set_frame(2);
    h.frame();
    assert!(!h.drew("my-marker"));
}

#[test]
#[ignore = "set FASTTIFF_ROI_IMAGE and FASTTIFF_ROI_SET to a matching local pair"]
fn real_roi_fixture() {
    let image = std::env::var_os("FASTTIFF_ROI_IMAGE").unwrap();
    let rois = std::env::var_os("FASTTIFF_ROI_SET").unwrap();
    let mut h = Headless::new(Target::Desktop);
    h.open(Opened::Path(image.into()));
    h.run_until("local TIFF loaded", |app| app.core.document().is_some());
    let generation = h.app.document_generation();
    h.drop_file(Path::new(&rois));
    h.run_until("ROI drop handled", |app| {
        app.status
            .as_deref()
            .is_some_and(|s| s.starts_with("Imported") || s.starts_with("Could not import"))
    });
    assert_eq!(generation, h.app.document_generation());
    assert!(h.app.regions.visible, "{:?}", h.app.status);
    eprintln!(
        "{:?} on {:?}, first bounds {:?}",
        h.app.status,
        space(h.app.core.document().unwrap()).size,
        h.app.regions.shapes.first().map(|s| s.bounds)
    );
}
