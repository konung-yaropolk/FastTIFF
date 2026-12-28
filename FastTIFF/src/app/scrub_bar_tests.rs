use super::*;
use crate::app::headless::{Headless, DT};
use crate::app::platform::Target;

#[test]
fn mib_distinguishes_small_allocations_from_zero() {
    assert_eq!(mib(0), "0.00 MiB");
    assert_eq!(mib(1024), "<0.01 MiB");
    assert_eq!(mib(1 << 19), "0.50 MiB");
    assert_eq!(mib(6 << 30), "6144.00 MiB");
}

#[test]
fn hovering_the_selector_shows_live_usage_and_the_active_limit() {
    let mut h = Headless::new(Target::Desktop);
    let mut share = VramShare::default();
    let mut at = None;
    let mut reads = 0;
    for frame in 0..65 {
        let input = egui::RawInput {
            time: Some(f64::from(frame) * DT),
            events: at
                .take()
                .map(egui::Event::PointerMoved)
                .into_iter()
                .collect(),
            ..Default::default()
        };
        let (view, used, kept, limit) = if frame < 60 {
            (ViewMode::Movie, 3 << 19, 0, Some(512 << 20))
        } else {
            (ViewMode::Volume, 201 << 20, 256 << 20, Some(768 << 20))
        };
        let queried = std::cell::Cell::new(false);
        h.output = h.ctx.run_ui(input, |ui| {
            ui.horizontal(|ui| {
                vram_selector(ui, &mut share, view, limit, || {
                    queried.set(true);
                    Some(VramUsage { used, kept })
                });
            });
        });
        reads += usize::from(queried.get());
        if frame == 2 {
            assert_eq!(reads, 0);
            at = Some(h.text_rect("95%").center());
        }
        if frame == 59 {
            assert!(h.drew("2D image textures"), "{:?}", h.texts());
            assert!(h.drew("1.50 MiB") && h.drew("512.00 MiB"));
            assert!(!h.drew("3D volume kept"), "no volume kept");
        }
    }
    assert!(h.drew("3D volume textures"), "{:?}", h.texts());
    assert!(h.drew("201.00 MiB") && h.drew("768.00 MiB"));
    // The 2D textures the 3D view keeps, which its limit leaves room for.
    assert!(h.drew("2D image kept") && h.drew("256.00 MiB"));
    assert!(h.shows("instant switch back to 2D"));
    assert!(!h.drew("1.50 MiB"));
    assert!(h.shows("other apps or FastTIFF windows"));
}
