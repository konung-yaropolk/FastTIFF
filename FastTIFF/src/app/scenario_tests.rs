//! Whole frames of the app, run headless (see `headless`): what the frame
//! does with what arrives, in the order `command::FRAME` takes its steps —
//! which no test of a helper the frame calls can see.

use super::headless::{
    palette_stack, stack, Headless, Manager, TempFile, CTRL, DT, MAC_CMD, MAC_CTRL,
};
use super::platform::Target;
use super::screen::Egui as _;
use super::windows::WindowId;
use egui::{pos2, vec2, Key, Modifiers, PointerButton, Pos2};
use fast_tiff_viewer::roi::VramShare;
use fast_tiff_viewer::{PhysicalPx, ViewMode};
use std::time::Duration;

/// An image too large for its window at 100%, in a maximized window, which
/// the desktop leaves the size of: the picture overflows the canvas both
/// ways, so a drag has somewhere to pan it.
fn pannable(frames: u8) -> Headless {
    let mut h = Headless::new(Target::Desktop)
        .sized(vec2(800.0, 600.0), 1.0)
        .maximized(true);
    h.open_bytes(stack(1000, 800, frames), "large.tif");
    h.settle();
    assert_eq!(h.app.view.model.zoom(), 1.0, "opened at 100%");
    h
}

/// Somewhere on the canvas, clear of the bars and of a tool window at the
/// top left.
const ON_CANVAS: Pos2 = pos2(600.0, 420.0);

/// How far the picture is panned, in points.
fn pan(h: &Headless) -> egui::Vec2 {
    h.app.view.model.pan().egui()
}

/// The middle of the canvas.
fn on_picture(h: &Headless) -> Pos2 {
    h.app.view.model.panel().egui().center()
}

/// The middle of the bottom bar's painted triangle whose first two corners
/// are level (`level`: the panel toggle) or plumb (the play button).
fn icon(h: &Headless, level: bool) -> Pos2 {
    let [a, b, c] = h
        .triangles()
        .into_iter()
        .find(|[a, b, _]| if level { a.y == b.y } else { a.x == b.x })
        .unwrap_or_else(|| panic!("no such icon: {:?}", h.triangles()));
    pos2((a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0)
}

/// Open the channels panel, and wait for it to be laid out.
fn open_panel(h: &mut Headless) {
    h.settle();
    h.click(icon(h, true));
    h.hover(on_picture(h));
    h.settle();
    assert!(h.app.panel.expanded);
}

#[test]
fn the_vram_limit_is_shared_across_3d_and_2d() {
    let mut h = Headless::new(Target::Desktop)
        .sized(vec2(960.0, 700.0), 1.0)
        .maximized(true);
    h.open_bytes(stack(64, 48, 3), "volume.tif");
    open_panel(&mut h);
    h.click_text("3D");
    // A headless canvas has no GPU to finish loading the volume, so
    // it keeps requesting repaints while we interact with the panel.
    h.frames(5);
    assert_eq!(h.app.core.view_mode, ViewMode::Volume);
    assert!(h.drew("VRAM limit:"));
    h.click_text("95%");
    h.frames(5);
    assert!(h.shows("2D images and 3D volumes"));
    h.click_text("50%");
    h.frames(5);
    assert_eq!(h.app.core.vram_share, VramShare::Percent50);
    h.click_text("2D");
    h.settle();
    assert_eq!(h.app.core.view_mode, ViewMode::Movie);
    assert!(h.drew("50%"));
}

#[test]
fn the_vram_limit_is_available_even_for_a_small_image() {
    let mut h = Headless::new(Target::Desktop)
        .sized(vec2(800.0, 600.0), 1.0)
        .maximized(true);
    h.open_bytes(stack(64, 48, 1), "small.tif");
    open_panel(&mut h);
    assert!(h.drew("VRAM limit:"));
    assert!(!h.drew("Large image:"));
    assert_eq!(h.app.core.vram_share, VramShare::Percent95);
    h.click_text("95%");
    h.settle();
    for label in ["95%", "75%", "50%", "25%"] {
        assert!(h.drew(label), "{label} missing from {:?}", h.texts());
    }
    assert!(h.shows("other apps or FastTIFF windows"));
    h.click_text("25%");
    h.settle();
    assert_eq!(h.app.core.vram_share, VramShare::Percent25);
    assert!(h.drew("25%"));
    assert!(!h.drew("95%"));
}

/// Choose `path` from the menus, a click at a time, each menu opening on
/// the frame after the click that opened it.
fn choose(h: &mut Headless, path: &[&str]) {
    for item in path {
        h.click_text(item);
        h.frame();
    }
}

#[cfg(all(feature = "plugin-oir", not(target_arch = "wasm32")))]
#[test]
fn exporting_oir_metadata_requires_an_open_oir() {
    let mut h = Headless::new(Target::Desktop);
    h.open_bytes(stack(64, 48, 1), "example.tif");
    h.settle();
    choose(&mut h, &[super::ICON_PLUGINS, "Export"]);
    choose(&mut h, &["Export OIR metadata"]);
    assert_eq!(
        h.app.status.as_deref(),
        Some("No OIR file is open. There is nothing to export.")
    );

    let mut empty = Headless::new(Target::Desktop);
    empty.settle();
    choose(
        &mut empty,
        &[super::ICON_PLUGINS, "Export", "Export OIR metadata"],
    );
    assert_eq!(empty.app.status, h.app.status);
}

/// A TIFF whose ImageDescription is OME-XML with `creator` on its root.
fn ome_stack(creator: &str) -> Vec<u8> {
    use fast_tiff_lib::{SampleType, TiffWriter, WriterOptions};
    let opts = WriterOptions::new(64, 48, SampleType::U8).description(format!(
        r#"<?xml version="1.0"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" Creator="{creator}"/>"#
    ));
    let mut writer = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    writer.write_frame_u8(&[7; 64 * 48]).unwrap();
    writer.finish().unwrap().into_inner()
}

// ------------------------------------------------------------- opening

#[cfg(all(feature = "plugin-hdf5", not(target_arch = "wasm32")))]
#[test]
fn hdf5_picker_waits_for_selection_and_cancel_keeps_the_document() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../fasttiff-builtin-plugins/tests/fixtures/hdf5-selection.h5");
    let file = TempFile::new("cells.custom", &std::fs::read(path).unwrap());
    let mut h = Headless::new(Target::Desktop).maximized(true);
    h.open_bytes(stack(64, 48, 1), "original.tif");
    let original = h.app.document_generation();
    for button in ["Cancel", "Import"] {
        h.open(super::Opened::Path(file.path().to_owned()));
        h.run_until("the dataset picker", |app| app.import_prompt.is_some());
        h.frames(3);
        assert_eq!(h.app.document_generation(), original);
        if button == "Import" {
            h.click_text("/images/bytes   (embedded TIFF)");
            h.frames(2);
            h.click_text("/images/color   [2, 3, 3] (YXC)");
            h.frames(2);
        }
        h.click_text(button);
        h.run_until("the importer to return", |app| {
            app.job.is_none() && app.plugins.is_some()
        });
        if button == "Cancel" {
            assert_eq!(h.app.document_generation(), original);
        }
    }
    h.run_until("the chosen RGB image", |app| {
        app.document_generation() != original
    });
    let doc = h.app.core.document().unwrap();
    assert_eq!(
        (doc.tiff().frames[0].width, doc.tiff().frames[0].height),
        (3, 2)
    );
    assert_eq!(doc.tiff().meta.channels, 3);
}

/// A file dropped on the desktop's window opens in it: the window is titled
/// after it once, sized around the picture at 100%, and the first frame is
/// planned for exactly the picture, in the device's pixels.
#[test]
fn a_dropped_file_is_titled_sized_and_planned() {
    let file = TempFile::new("dropped.tif", &stack(320, 200, 3));
    let mut h = Headless::new(Target::Desktop).sized(vec2(400.0, 300.0), 2.0);
    h.frame();
    assert_eq!(h.titles(), ["FastTIFF"], "an empty window is the app's");

    h.drop_file(file.path());
    h.run_until("the dropped file to land", |app| {
        app.core.document().is_some()
    });
    // What the frame it landed on planned: the picture, whole, at 100%.
    let image = h.app.sync_inputs.image;
    assert_eq!((image.uv_offset, image.uv_scale), ([0.0; 2], [1.0; 2]));
    assert_eq!(
        image.viewport,
        PhysicalPx::new(640.0, 400.0),
        "two pixels a point"
    );
    // The window takes the size it was asked for, and the next frame is laid
    // out in it.
    h.settle();
    let name = file.path().file_name().unwrap().to_string_lossy();
    assert_eq!(
        h.titles(),
        ["FastTIFF".to_string(), format!("{name} • FastTIFF")]
    );
    assert_eq!(h.size().x, 320.0, "as wide as the picture");
    assert!(h.shows("100%"), "{:?}", h.texts());
    assert_eq!(
        h.app.sync_inputs.image, image,
        "and every frame after plans the same"
    );

    // A file that is not a TIFF leaves the picture up, says why on the status
    // line, and does not retitle the window: the title is worked out again
    // for the landing, and is the same.
    let broken = TempFile::new("broken.tif", b"not a TIFF at all");
    h.drop_file(broken.path());
    h.run_until("the broken file to land", |app| {
        app.core.notices().next().is_some()
    });
    h.frame();
    assert!(h.shows("Failed to open file"), "{:?}", h.texts());
    assert_eq!(h.titles().len(), 2, "{:?}", h.titles());
    assert!(h.app.core.document().is_some(), "the last picture stays up");
}

/// In a browser a picture is fitted to the canvas the page gave it, exactly,
/// before it is first drawn — and the window is not touched.
///
/// Not maximized, unlike the harness's browser window: the desktop's sizing,
/// which is what runs here, would then size the window around the picture if
/// the fit had left the opening to it, so a window left alone says the fit
/// took the opening on the frame it landed.
#[test]
fn the_browser_fits_an_opened_picture_to_its_canvas() {
    let mut h = Headless::new(Target::Browser)
        .sized(vec2(800.0, 600.0), 1.0)
        .maximized(false);
    h.open_bytes(stack(1000, 500, 2), "wide.tif");
    let image = h.app.sync_inputs.image;
    assert_eq!((image.uv_offset, image.uv_scale), ([0.0; 2], [1.0; 2]));
    assert_eq!(
        image.viewport,
        PhysicalPx::new(800.0, 400.0),
        "fitted across the canvas, on the frame it landed"
    );
    assert_eq!(h.app.view.model.zoom(), 0.8);
    h.settle();
    assert!(h.shows("80%"), "{:?}", h.texts());
    assert!(h.resizes().is_empty(), "{:?}", h.resizes());
}

/// A pop-up open over one document stays up over the next on the desktop,
/// where it is a window of its own, and closes in a browser, where it lies
/// over the canvas sized for the document that went.
#[test]
fn a_new_document_closes_the_browsers_pop_ups_and_not_the_desktops() {
    for (target, stays) in [(Target::Desktop, true), (Target::Browser, false)] {
        let mut h = Headless::new(target)
            .sized(vec2(800.0, 600.0), 1.0)
            .maximized(true);
        h.open_bytes(stack(64, 48, 1), "first.tif");
        open_panel(&mut h);
        h.click_text("( i )");
        assert!(h.app.windows.is_open(WindowId::METADATA), "{target:?}");
        h.open_bytes(stack(64, 48, 1), "second.tif");
        assert_eq!(
            h.app.windows.is_open(WindowId::METADATA),
            stays,
            "{target:?}"
        );
    }
}

/// The metadata window shows the OME tree of the document on show: parsed
/// for the first, and again for the next, rather than kept from the last.
#[test]
fn the_metadata_window_reads_each_documents_own_ome() {
    let mut h = Headless::new(Target::Desktop)
        .sized(vec2(800.0, 900.0), 1.0)
        .maximized(true);
    h.open_bytes(ome_stack("first-file"), "first.ome.tif");
    open_panel(&mut h);
    h.click_text("( i )");
    h.frame();
    // In the ImageDescription's text, and not yet as a value of its own.
    assert!(h.shows("first-file") && !h.drew("first-file"));
    h.click_text("OME-TIFF metadata");
    h.frames(2);
    assert!(h.drew("first-file"), "{:?}", h.texts());

    h.open_bytes(ome_stack("second-file"), "second.ome.tif");
    h.frames(2);
    assert!(h.drew("second-file"), "{:?}", h.texts());
    assert!(!h.drew("first-file"));
}

// ------------------------------------------------------- the canvas tools

/// The primary button pans the picture until a tool is armed, and then it
/// is the tool's — the canvas does not pan under it — while the middle
/// button still pans. The point counter's click places a point where it
/// lands, and Ctrl+Z takes it back.
#[test]
fn an_armed_tool_has_the_primary_button_and_the_middle_one_still_pans() {
    let mut h = pannable(2);
    h.drag(ON_CANVAS, ON_CANVAS - vec2(100.0, 80.0));
    assert_eq!(pan(&h), vec2(100.0, 80.0), "nothing armed: it pans");

    #[cfg(feature = "plugin-roi-overlay")]
    {
        choose(&mut h, &["☰"]);
        for submenu in ["Analysis", "ROI and Overlay"] {
            h.hover(h.text_rect(submenu).center());
            h.frames(3);
        }
        choose(&mut h, &["Point counter"]);
    }
    #[cfg(not(feature = "plugin-roi-overlay"))]
    choose(&mut h, &["☰", "Analysis", "Point counter"]);
    assert!(h.app.tools.point_counter.is_some(), "the menu armed it");
    let before = pan(&h);
    h.drag(ON_CANVAS, ON_CANVAS - vec2(100.0, 80.0));
    assert_eq!(pan(&h), before, "the counter has the primary button");
    h.drag_with(
        PointerButton::Middle,
        ON_CANVAS,
        ON_CANVAS - vec2(50.0, 40.0),
        5,
    );
    assert_eq!(pan(&h), before + vec2(50.0, 40.0), "the middle one pans");

    let origin = h.app.view.model.image_origin().egui();
    h.click(ON_CANVAS);
    let points = |h: &Headless| {
        let counter = &h.app.tools.point_counter.as_ref().unwrap().counter;
        counter
            .points
            .iter()
            .map(|p| (p.x, p.y))
            .collect::<Vec<_>>()
    };
    // Continuous coordinates, at 100%: the point under the pointer.
    let under = ON_CANVAS - origin;
    assert_eq!(points(&h), [(under.x, under.y)]);
    h.key(Key::Z, CTRL);
    assert_eq!(points(&h), []);
}

/// A plugin that asks for a rectangle gets the drag ahead of everything:
/// the drag draws it and the status line says what was drawn, and Escape
/// gives it back — the plugin is not run again, and the drag pans again.
#[test]
fn a_rectangle_a_plugin_asks_for_takes_the_drag_until_escape() {
    let mut h = pannable(1);
    choose(&mut h, &["☰", "Image", "Crop"]);
    h.run_until("Crop to ask for a rectangle", |app| {
        app.tools.region_pick.is_some()
    });
    h.frame();
    assert!(
        h.shows("Crop: drag a rectangle"),
        "its prompt is up: {:?}",
        h.texts()
    );

    let before = pan(&h);
    h.drag(ON_CANVAS, ON_CANVAS + vec2(60.0, 40.0));
    assert_eq!(pan(&h), before, "the drag drew instead");
    let roi = h
        .app
        .tools
        .region_pick
        .as_ref()
        .unwrap()
        .roi
        .clone()
        .expect("drawn");
    assert_eq!(
        (roi.bounds().width(), roi.bounds().height()),
        (61, 41),
        "from the pixel pressed to the one released, both in"
    );
    h.frame();
    assert!(h.shows("61 x 41 pixels"), "{:?}", h.texts());

    h.key(Key::Escape, Modifiers::NONE);
    assert!(h.app.tools.region_pick.is_none());
    assert!(h.app.job.is_none(), "nothing was run");
    assert!(h.shows("Crop: cancelled"), "{:?}", h.texts());
    h.drag(ON_CANVAS, ON_CANVAS - vec2(30.0, 20.0));
    assert_eq!(pan(&h), before + vec2(30.0, 20.0), "it pans again");
}

// ------------------------------------------------------------------ tables

/// A thousand rows of each kind of column, with a unit, an empty cell and one
/// that needs quoting in CSV.
fn measurements() -> fasttiff_plugin_api::Table {
    use fasttiff_plugin_api::{Column, Table};
    Table::new("Areas")
        .column(Column::str(
            "Label",
            (0..1000)
                .map(|i| match i {
                    1 => String::new(),
                    2 => "a, \"quoted\" one".into(),
                    i => format!("cell {i}"),
                })
                .collect(),
        ))
        .column(Column::i64("Count", (0..1000).map(|i| i * 7 - 3).collect()))
        .column(Column::f64("Area", (0..1000).map(|i| i as f64 / 3.0).collect()).unit("micron^2"))
}

/// Returns [`measurements`], from a menu of its own.
#[derive(Default)]
struct Tabulates;

impl fasttiff_plugin_api::Plugin for Tabulates {
    fn info(&self) -> fasttiff_plugin_api::PluginInfo {
        fasttiff_plugin_api::PluginInfo::new("dev.test.tabulates", "Tabulate").menu_path("Tables")
    }
    fn run(
        &mut self,
        _host: &mut dyn fasttiff_plugin_api::HostContext,
        _params: &fasttiff_plugin_api::Params,
    ) -> Result<fasttiff_plugin_api::Outcome, fasttiff_plugin_api::PluginError> {
        Ok(fasttiff_plugin_api::Outcome::Table(measurements()))
    }
}

/// A table a plugin returns — through the C boundary, as every plugin's
/// result comes — opens in a window of its own, laying out only the rows in
/// view, and Save CSV writes exactly the table's CSV, on a worker, with the
/// extension added to a name typed without one. Running the plugin again
/// refreshes that window rather than opening another, and opening another
/// file leaves it up.
#[test]
fn a_table_a_plugin_returns_is_shown_and_saved_as_its_csv() {
    // Maximized, so the window keeps its 800 x 600 rather than shrinking to
    // the small picture, and the table's window has room for every column.
    let mut h = Headless::with_plugins(Target::Desktop, |reg| {
        fasttiff_builtin_plugins::register(reg);
        reg.add::<Tabulates>(fast_tiff_viewer::plugins::Origin::BuiltIn);
    })
    .maximized(true);
    h.open_bytes(stack(64, 48, 1), "cells.tif");
    h.settle();
    choose(&mut h, &["☰", "Tables", "Tabulate"]);
    h.run_until("the table to arrive", |app| !app.tables.is_empty());
    h.frames(2);
    for text in [
        "Areas",
        "Label",
        "Count",
        "Area (micron^2)",
        "1,000 rows × 3 columns",
    ] {
        assert!(h.drew(text), "no {text:?} in {:?}", h.texts());
    }
    assert!(
        h.drew("cell 0"),
        "the first row is in view: {:?}",
        h.texts()
    );
    // Row 2's area, 1/3: shown to six digits, the file keeps every one.
    assert!(
        h.drew("0.333333"),
        "a number to six digits: {:?}",
        h.texts()
    );
    // What was laid out, not what was painted: a row laid out below the
    // window is clipped and paints nothing, so only a count tells.
    let laid_out = h.app.tables[0].laid_out;
    assert!(
        (10..60).contains(&laid_out.rows),
        "the rows in view, of 1,000: {laid_out:?}"
    );
    assert_eq!(laid_out.cells, 3 * laid_out.rows, "{laid_out:?}");

    let dir = std::env::temp_dir().join(format!("fasttiff-table-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    h.answer_file_dialog(dir.join("areas"));
    h.click_text("Save CSV…");
    h.run_until("the CSV to be written", |app| app.job.is_none());
    let saved = std::fs::read_to_string(dir.join("areas.csv")).expect("saved, as .csv");
    assert_eq!(saved, measurements().to_csv().unwrap());
    h.frame();
    assert!(h.shows("Saved areas.csv"), "{:?}", h.app.status);

    // No answer is a cancel: nothing written, nothing said, no job.
    h.app.status = None;
    h.click_text("Save CSV…");
    h.frame();
    assert_eq!(h.app.status, None);
    assert!(h.app.job.is_none());

    choose(&mut h, &["☰", "Tables", "Tabulate"]);
    h.run_until("the second run to finish", |app| app.job.is_none());
    h.frames(2);
    assert_eq!(h.app.tables.len(), 1, "the same table took its window");

    // A result, not a tool on the picture: the next file leaves it up.
    h.open_bytes(stack(32, 32, 1), "other.tif");
    h.settle();
    assert!(h.drew("1,000 rows × 3 columns"), "{:?}", h.texts());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The grid lays out the rows and the columns in view, not the table: as
/// many rows for a hundred thousand as for a thousand, and a dozen-odd of
/// the most columns a plugin may return. Scrolled sideways, the columns in
/// view are laid out where the whole table would put them, under their
/// headings.
#[test]
fn a_table_window_lays_out_only_what_is_in_view() {
    use fasttiff_plugin_api::{Column, Table};
    let mut h = Headless::new(Target::Desktop).maximized(true);
    h.open_bytes(stack(64, 48, 1), "cells.tif");
    h.settle();
    let laid_out = |h: &mut Headless, table: Table| {
        h.app.tables.clear();
        h.app.show_table(0, table);
        h.frames(3);
        h.app.tables[0].laid_out
    };
    let tall = |rows: i64| {
        Table::new("Tall")
            .column(Column::i64("Count", (0..rows).collect()))
            .column(Column::f64(
                "Area",
                (0..rows).map(|i| i as f64 / 3.0).collect(),
            ))
            .column(Column::str(
                "Label",
                (0..rows).map(|i| format!("cell {i}")).collect(),
            ))
    };
    let thousand = laid_out(&mut h, tall(1_000));
    let hundred_thousand = laid_out(&mut h, tall(100_000));
    assert!((10..60).contains(&thousand.rows), "{thousand:?}");
    assert_eq!(thousand.rows, hundred_thousand.rows);
    assert_eq!(hundred_thousand.cells, 3 * hundred_thousand.rows);

    // A column a region, at the most columns a plugin may return; each
    // value says where it is, `column * 1,000,000 + row`.
    let columns = 4096;
    let wide = (0..columns as i64).fold(Table::new("Traces"), |t, c| {
        t.column(Column::i64(
            format!("ROI {c}"),
            (0..100).map(|r| c * 1_000_000 + r).collect(),
        ))
    });
    let at_start = laid_out(&mut h, wide);
    let per_row = at_start.cells / at_start.rows;
    assert!((1..30).contains(&per_row), "{at_start:?}");
    assert!(h.drew("ROI 0") && h.drew("0"), "{:?}", h.texts());

    // Sideways, far along.
    let body = h.text_rect("ROI 0").center() + egui::vec2(0.0, 60.0);
    h.wheel_with(body, -400.0, Modifiers::SHIFT);
    h.frames(30);
    let scrolled = h.app.tables[0].laid_out;
    assert!(
        scrolled.cells / scrolled.rows <= per_row + 1,
        "{at_start:?} -> {scrolled:?}"
    );
    assert!(!h.drew("ROI 0"), "still at the start: {:?}", h.texts());
    let heading = h
        .texts()
        .into_iter()
        .find_map(|(t, r)| {
            let c: i64 = t.strip_prefix("ROI ")?.parse().ok()?;
            (c > 20).then_some((c, r))
        })
        .unwrap_or_else(|| panic!("no column far along: {:?}", h.texts()));
    let (column, heading_rect) = heading;
    // Numbers to the right, headings too: row 0 of that column ends where
    // its heading does.
    let value = h.text_rect(&(column * 1_000_000).to_string());
    assert!(
        (value.max.x - heading_rect.max.x).abs() < 1.0,
        "column {column}: heading {heading_rect:?}, value {value:?}"
    );
}

// --------------------------------------------------------------- repaints

/// A movie playing asks for the next frame at its own rate, and nothing
/// else; paused, and with the pointer at rest, the window asks for none.
#[test]
fn playing_asks_for_frames_at_the_movie_rate_and_an_idle_window_for_none() {
    let mut h = Headless::new(Target::Desktop).sized(vec2(800.0, 600.0), 1.0);
    h.open_bytes(stack(320, 200, 4), "movie.tif");
    h.settle();

    let play = icon(&h, false);
    h.click(play);
    h.hover(ON_CANVAS);
    assert!(h.app.core.playback.playing());
    // egui asks for frames of its own while the pointer is still moving.
    h.frames(30);
    let rate = Duration::from_secs_f64(1.0 / h.app.core.playback.fps());
    // What egui reports for a request at the movie's rate, which it brings
    // forward by a frame time; anything asked for sooner would be less.
    let at_rate = rate.saturating_sub(Duration::from_secs_f32(DT as f32));
    assert!(
        at_rate > Duration::from_millis(5),
        "a frame time short of it"
    );
    let mut frame = h.app.core.document().unwrap().frame();
    let mut moved = 0;
    for _ in 0..60 {
        h.frame();
        let after = h.repaint_after();
        assert!(
            after.abs_diff(at_rate) < Duration::from_millis(1),
            "asked after {after:?}, a request at the movie's rate ({rate:?}) being \
             reported as {at_rate:?}"
        );
        let now = h.app.core.document().unwrap().frame();
        moved += usize::from(now != frame);
        frame = now;
    }
    assert!(moved > 0, "a second of playing shows more than one frame");

    h.click(play);
    h.hover(ON_CANVAS);
    assert!(!h.app.core.playback.playing());
    h.settle();
    let paused_on = h.app.core.document().unwrap().frame();
    h.frames(30);
    assert_eq!(h.app.core.document().unwrap().frame(), paused_on);
}

// ------------------------------------------------------ the 2D/3D switch

/// Over to 3D and back leaves the 2D view where it was: the frame, the
/// zoom and the pan. And the switch reaches the canvas on the frame it was
/// clicked on (it is applied at `Phase::CopyPoll`, before the canvas).
#[test]
fn the_2d_3d_switch_keeps_the_frame_and_the_view() {
    let mut h = pannable(3);
    h.wheel(ON_CANVAS, -1.0);
    h.drag_with(
        PointerButton::Middle,
        ON_CANVAS,
        ON_CANVAS - vec2(40.0, 30.0),
        4,
    );
    h.settle();
    let (zoom, panned) = (h.app.view.model.zoom(), pan(&h));
    let image = h.app.sync_inputs.image;
    assert_eq!(h.app.core.document().unwrap().frame(), 1);
    assert_eq!(panned, vec2(40.0, 30.0));

    h.click_text("3D");
    assert_eq!(h.app.core.view_mode, ViewMode::Volume);
    assert!(
        h.shows("Loading 3D"),
        "drawn on the click frame: {:?}",
        h.texts()
    );
    assert!(!h.shows("100%"), "and no 2D zoom in the toolbar");
    h.frames(5);

    h.click_text("2D");
    h.frame();
    assert_eq!(h.app.core.view_mode, ViewMode::Movie);
    assert_eq!(h.app.core.document().unwrap().frame(), 1);
    assert_eq!((h.app.view.model.zoom(), pan(&h)), (zoom, panned));
    assert_eq!(
        h.app.sync_inputs.image, image,
        "the same part of the same frame"
    );
    assert!(h.shows("Frame 2 / 3") && h.shows("100%"), "{:?}", h.texts());
}

/// A 3D view that shows less of the stack than the screen could, because the
/// device's 3D textures are smaller, says so on the status line — how large
/// the volume is and why — as soon as the switch is synced, and for as long
/// as the volume is on show. Not over the 2D view, which it says nothing
/// about.
#[test]
fn a_subsampled_volume_is_said_on_the_status_line() {
    use fast_tiff_viewer::scivis_render::VolumeCaps;
    let caps = VolumeCaps {
        max_3d_size: 64,
        unorm16: true,
        float32: false,
        half_floats: true,
    };
    // Maximized, so the window keeps its size, with room for the line.
    let mut h = Headless::new(Target::Desktop)
        .maximized(true)
        .with_gpu(caps, None);
    h.open_bytes(stack(200, 100, 3), "wide.tif");
    h.settle();
    let said = "3D: showing the stack at 50 × 50 × 3 voxels, each the average of 4 × 2 × 1, \
                to fit the GPU's largest 3D texture";
    assert!(!h.shows("3D: showing"), "{:?}", h.texts());

    // The sync that ends the click's frame plans the volume; the frame after
    // draws the line, under a bar laid out the height it was, and the one
    // after that has the bar grown around it.
    h.click_text("3D");
    h.frames(2);
    assert!(h.shows(said), "planned, and said: {:?}", h.texts());
    h.run_until("the volume", |app| app.core.volume_built());
    h.frame();
    assert!(h.shows(said), "built, and still said: {:?}", h.texts());

    h.click_text("2D");
    h.frame();
    assert!(!h.shows("3D: showing"), "{:?}", h.texts());
}

/// A volume that cannot be built — a plane of the stack does not decode —
/// is said to have failed, over the 3D view and on the status line, with
/// the decoder's reason, and the view stops asking for frames: it is not
/// loading, and waiting for it would spin for ever.
#[test]
fn a_volume_that_cannot_be_built_is_said_and_not_waited_for() {
    use fast_tiff_lib::{Compression, SampleType, TiffStack, TiffWriter, WriterOptions};
    use fast_tiff_viewer::scivis_render::VolumeCaps;
    let opts = WriterOptions::new(64, 48, SampleType::U16).compression(Compression::Lzw);
    let mut writer = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    for f in 0..4u16 {
        let plane: Vec<u16> = (0..64 * 48).map(|i| f * 1000 + i as u16).collect();
        writer.write_frame_u16(&plane).unwrap();
    }
    let mut bytes = writer.finish().unwrap().into_inner();
    // Frame 2's strips made garbage: the file opens and shows frame 1 in
    // 2D, and no volume of it can be built.
    let clean = TiffStack::from_bytes(bytes.clone()).unwrap();
    let f = &clean.frames[2];
    for s in 0..f.strip_offsets.len() {
        let at = f.strip_offsets[s] as usize;
        bytes[at..at + f.strip_byte_counts[s] as usize].fill(0xFF);
    }
    let caps = VolumeCaps {
        max_3d_size: 2048,
        unorm16: true,
        float32: false,
        half_floats: true,
    };
    let mut h = Headless::new(Target::Desktop)
        .maximized(true)
        .with_gpu(caps, None);
    h.open_bytes(bytes, "garbled.tif");
    h.settle();
    h.click_text("3D");
    h.run_until("the build to fail", |app| app.core.volume_failed());
    h.settle();
    assert!(
        h.shows("The 3D volume could not be built"),
        "{:?}",
        h.texts()
    );
    assert!(
        h.shows("3D: the volume could not be built"),
        "{:?}",
        h.texts()
    );
    assert!(!h.shows("Loading 3D"), "{:?}", h.texts());
    assert!(!h.app.core.volume_built() && !h.app.core.volume_building());
}

// ----------------------------------------------------- the commands' order

/// A wheel notch over the picture is queued by the canvas and applied at
/// `Phase::Canvas`: after the toolbar has said which frame it is on, and
/// before the frame ends — so the sync at its end shows the new frame, and
/// the toolbar says so on the next.
#[test]
fn a_wheel_notch_is_applied_after_the_canvas_and_before_the_frame_ends() {
    let mut h = Headless::new(Target::Desktop)
        .sized(vec2(800.0, 600.0), 1.0)
        .maximized(true);
    h.open_bytes(stack(320, 200, 3), "notched.tif");
    h.settle();
    h.wheel(on_picture(&h), -1.0);
    assert!(
        h.shows("Frame 1 / 3"),
        "the toolbar was drawn first: {:?}",
        h.texts()
    );
    assert_eq!(
        h.app.core.document().unwrap().frame(),
        1,
        "applied within the frame"
    );
    h.frame();
    assert!(h.shows("Frame 2 / 3"), "{:?}", h.texts());
}

// ------------------------------------------------------------ the zoom keys

/// Ctrl with Plus, Equals or Minus steps the picture's zoom a rung, and the
/// interface stays at the scale its host draws it at; Ctrl+0 leaves that
/// scale alone too. egui's own keyboard zoom takes the same chords to scale
/// the whole interface, and a press used to do both.
#[test]
fn the_zoom_keys_zoom_the_picture_and_not_the_interface() {
    for target in [Target::Desktop, Target::Browser] {
        let mut h = Headless::new(target)
            .sized(vec2(800.0, 600.0), 1.0)
            .maximized(true);
        // The scale the target's host draws its chrome at, as its
        // `install_chrome` sets it: this build's is the desktop's.
        h.ctx.set_zoom_factor(target.ui_scale());
        h.open_bytes(stack(320, 200, 2), "zoomed.tif");
        h.settle();
        let scale = h.ctx.zoom_factor();
        assert_eq!(scale, target.ui_scale(), "{target:?}");
        let zoom = |h: &Headless| h.app.view.model.zoom_settled();
        let opened = zoom(&h);

        h.key(Key::Plus, CTRL);
        let up = zoom(&h);
        assert!(up > opened, "{target:?}: {opened} -> {up}");
        assert_eq!(h.ctx.zoom_factor(), scale, "{target:?}: Ctrl+Plus");
        h.key(Key::Minus, CTRL);
        assert_eq!(zoom(&h), opened, "{target:?}: a rung down again");
        assert_eq!(h.ctx.zoom_factor(), scale, "{target:?}: Ctrl+Minus");
        h.key(Key::Equals, CTRL);
        assert_eq!(zoom(&h), up, "{target:?}: Ctrl+= is Ctrl+Plus");
        assert_eq!(h.ctx.zoom_factor(), scale, "{target:?}: Ctrl+=");

        h.key(Key::Num0, CTRL);
        assert_eq!(h.ctx.zoom_factor(), scale, "{target:?}: Ctrl+0");
        assert_eq!(zoom(&h), up, "{target:?}: and no zoom of the picture's");
    }
}

/// Ctrl and Cmd as each platform reports them: Ctrl on Windows and Linux,
/// and in a browser anywhere; a Mac's Cmd, natively or in a browser, which
/// has no `ctrl`; a Mac's Ctrl, which has no `command`.
const CTRL_OR_CMD: [(&str, Modifiers); 3] = [
    ("Ctrl", CTRL),
    ("a Mac's Cmd", MAC_CMD),
    ("a Mac's Ctrl", MAC_CTRL),
];

/// The zoom keys take Ctrl or Cmd on every platform, and leave the interface
/// at its scale with either. Before, they took `ctrl` alone, which a Mac's
/// Cmd is not. Without either, Plus and Minus are characters, and zoom
/// nothing.
#[test]
fn the_zoom_keys_take_ctrl_or_cmd_on_every_platform() {
    for (held, modifiers) in CTRL_OR_CMD {
        for target in [Target::Desktop, Target::Browser] {
            let mut h = Headless::new(target)
                .sized(vec2(800.0, 600.0), 1.0)
                .maximized(true);
            h.ctx.set_zoom_factor(target.ui_scale());
            h.open_bytes(stack(320, 200, 2), "zoomed.tif");
            h.settle();
            let scale = h.ctx.zoom_factor();
            let zoom = |h: &Headless| h.app.view.model.zoom_settled();
            let opened = zoom(&h);

            h.key(Key::Plus, modifiers);
            let up = zoom(&h);
            assert!(up > opened, "{held}, {target:?}: {opened} -> {up}");
            h.key(Key::Minus, modifiers);
            assert_eq!(zoom(&h), opened, "{held}, {target:?}: Minus");
            h.key(Key::Equals, modifiers);
            assert_eq!(zoom(&h), up, "{held}, {target:?}: Equals");
            h.key(Key::Num0, modifiers);
            assert_eq!(zoom(&h), up, "{held}, {target:?}: 0 is not a chord");
            assert_eq!(h.ctx.zoom_factor(), scale, "{held}, {target:?}");

            for typed in [Modifiers::NONE, Modifiers::SHIFT, Modifiers::ALT] {
                h.key(Key::Plus, typed);
                h.key(Key::Minus, typed);
                assert_eq!(zoom(&h), up, "{held}, {target:?}: with {typed:?}");
            }
        }
    }
}

/// The wheel with Ctrl or Cmd held zooms the picture a rung a notch and
/// steps no frame, on every platform; without them a notch steps a frame and
/// zooms nothing. On a Mac, Cmd+scroll did both: egui zooms on it, and the
/// canvas, which left out of its scrubbing only a scroll with `ctrl`,
/// scrubbed on it as well.
#[test]
fn the_wheel_with_ctrl_or_cmd_zooms_and_steps_no_frame() {
    for (held, modifiers) in CTRL_OR_CMD {
        for target in [Target::Desktop, Target::Browser] {
            let mut h = Headless::new(target)
                .sized(vec2(800.0, 600.0), 1.0)
                .maximized(true);
            h.open_bytes(stack(320, 200, 3), "wheeled.tif");
            h.settle();
            let at = on_picture(&h);
            let zoom = |h: &Headless| h.app.view.model.zoom_settled();
            let frame = |h: &Headless| h.app.core.document().unwrap().frame();
            let opened = zoom(&h);

            // A notch towards the user, on to the middle frame, so that a
            // scrub either way would show.
            h.wheel(at, -1.0);
            h.settle();
            assert_eq!((frame(&h), zoom(&h)), (1, opened), "{held}, {target:?}");

            h.wheel_with(at, 1.0, modifiers);
            h.settle();
            let up = zoom(&h);
            assert!(up > opened, "{held}, {target:?}: {opened} -> {up}");
            assert_eq!(frame(&h), 1, "{held}, {target:?}: no frame back");
            h.wheel_with(at, -1.0, modifiers);
            h.settle();
            assert_eq!(zoom(&h), opened, "{held}, {target:?}: a rung out");
            assert_eq!(frame(&h), 1, "{held}, {target:?}: no frame on");
        }
    }
}

// ----------------------------------------------------------- the toolbar

#[test]
fn a_narrow_window_keeps_the_toolbar_on_one_row() {
    for target in [Target::Desktop, Target::Browser] {
        let mut h = Headless::new(target)
            .sized(vec2(800.0, 600.0), 1.0)
            .maximized(true);
        h.open_bytes(stack(320, 200, 3), "narrow.tif");
        h.settle();
        assert!(h.drew("Frame 1 / 3"));
        let canvas_top = h.app.view.model.panel().egui().min.y;
        for width in [320.0, 256.0] {
            h = h.sized(vec2(width, 600.0), 1.0);
            h.settle();
            assert_eq!(
                h.app.view.model.panel().egui().min.y,
                canvas_top,
                "{target:?} at {width}"
            );
            assert!(h.drew(super::ICON_OPEN));
        }
    }
}

#[test]
fn a_resize_the_window_does_not_take_is_let_go() {
    for manager in [Manager::Refusing, Manager::AtMost(vec2(300.0, 240.0))] {
        let mut h = Headless::new(Target::Desktop).sized(vec2(800.0, 600.0), 1.0);
        h.manager = manager;
        h.open_bytes(stack(320, 200, 3), "refused.tif");
        h.settle();
        assert_eq!(h.resizes().len(), 1, "{:?}", h.resizes());
        assert_ne!(h.size(), h.resizes()[0]);
    }
}

// ------------------------------------------------------------- the panel

/// Opening the channels panel on the desktop grows the window by the
/// panel's height, so the picture keeps its size and the panel drops down
/// below it; closing it gives the height back.
#[test]
fn the_desktop_window_grows_by_the_panel_it_opens() {
    let mut h = Headless::new(Target::Desktop).sized(vec2(400.0, 300.0), 1.0);
    h.open_bytes(stack(320, 200, 2), "panel.tif");
    h.settle();
    let closed = h.size();
    let image = h.app.sync_inputs.image;
    assert_eq!(image.viewport, PhysicalPx::new(320.0, 200.0));

    let toggle = icon(&h, true);
    h.click(toggle);
    h.hover(on_picture(&h));
    h.settle();
    assert!(h.app.panel.expanded);
    assert_eq!(h.size().x, closed.x);
    assert!(h.size().y > closed.y, "{:?} -> {:?}", closed, h.size());
    assert_eq!(h.app.sync_inputs.image, image, "the picture keeps its size");

    h.click(toggle);
    h.hover(on_picture(&h));
    h.settle();
    assert!(!h.app.panel.expanded);
    assert_eq!(h.size(), closed);
    assert_eq!(h.app.sync_inputs.image, image);
}

#[test]
fn four_d_scrubbers_share_horizontal_bounds_and_move_independently() {
    use fast_tiff_lib::{SampleType, StackMetaWrite, TiffWriter, WriterOptions};
    let opts = WriterOptions::new(4, 4, SampleType::U8).metadata(StackMetaWrite::new(1, 3));
    let mut writer = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    for plane in 0..12 {
        writer.write_frame_u8(&[plane; 16]).unwrap();
    }
    let mut h = Headless::new(Target::Desktop).maximized(true);
    h.open_bytes(
        writer.finish().unwrap().into_inner(),
        "volume-over-time.tif",
    );
    h.settle();

    let rail_at = |y: f32| {
        h.output
            .shapes
            .iter()
            .filter_map(|clipped| match &clipped.shape {
                egui::Shape::Rect(r)
                    if (r.rect.center().y - y).abs() < 2.0
                        && r.rect.height() < 10.0
                        && r.rect.width() > 200.0 =>
                {
                    Some(r.rect)
                }
                _ => None,
            })
            .max_by(|a, b| a.width().total_cmp(&b.width()))
            .expect("painted slider rail")
    };
    let z = rail_at(h.text_rect("Z 1 / 3").center().y);
    let time = rail_at(h.text_rect("|<").center().y);
    assert!(z.bottom() < time.top());
    assert_eq!(z.x_range(), time.x_range());

    h.click(z.right_center() - vec2(3.0, 0.0));
    let doc = h.app.core.document().unwrap();
    assert_eq!((doc.slice(), doc.frame()), (2, 0));
    h.click(time.right_center() - vec2(3.0, 0.0));
    let doc = h.app.core.document().unwrap();
    assert_eq!((doc.slice(), doc.frame()), (2, 3));
    h.open_bytes(stack(4, 4, 4), "movie.tif");
    h.settle();
    assert!(!h.shows("Z 1 /"));
}

/// A stack of several channels has a row each in the panel, which edits a
/// copy of the channel settings and writes it back: a row's switch reaches
/// its own channel and no other, and the others' windows are as they were.
#[test]
fn each_channel_has_a_row_in_the_panel_and_its_switch_is_its_own() {
    use fast_tiff_lib::{SampleType, StackMetaWrite, TiffWriter, WriterOptions};
    let (w, h_px, channels) = (64, 48, 3);
    let opts =
        WriterOptions::new(w, h_px, SampleType::U16).metadata(StackMetaWrite::new(channels, 1));
    let mut writer = TiffWriter::new(std::io::Cursor::new(Vec::new()), opts).unwrap();
    for plane in 0..channels as u16 * 2 {
        let px: Vec<u16> = (0..w * h_px)
            .map(|i| (plane + 1) * 1000 + i as u16)
            .collect();
        writer.write_frame_u16(&px).unwrap();
    }
    let bytes = writer.finish().unwrap().into_inner();

    let mut h = Headless::new(Target::Desktop)
        .sized(vec2(800.0, 900.0), 1.0)
        .maximized(true);
    h.open_bytes(bytes, "channels.tif");
    open_panel(&mut h);
    let display = |h: &Headless| h.app.core.document().unwrap().display().settings().to_vec();
    let before = display(&h);
    assert_eq!(before.len(), channels);
    for c in 1..=channels {
        assert!(h.drew(&format!("Ch {c}")), "{:?}", h.texts());
    }

    h.click_text("Ch 2");
    let after = display(&h);
    let enabled: Vec<bool> = after.iter().map(|s| s.enabled).collect();
    assert_eq!(enabled, [true, false, true]);
    for (c, (was, is)) in before.iter().zip(&after).enumerate() {
        assert_eq!(was.window, is.window, "channel {}", c + 1);
    }
}

/// A palette stack's channels have a switch each in the panel and nothing
/// else: their pixels are ColorMap indices, so there is no window to drag
/// (the display refuses one) and no pseudocolor to tint them with.
#[test]
fn a_palette_stack_has_switches_and_no_sliders_in_the_panel() {
    let mut h = Headless::new(Target::Desktop)
        .sized(vec2(800.0, 900.0), 1.0)
        .maximized(true);
    h.open_bytes(palette_stack(64, 48, 4, 2), "palette.tif");
    open_panel(&mut h);
    let display = h.app.core.document().unwrap().display();
    assert_eq!(display.layout(), fast_tiff_viewer::ChannelLayout::Palette);
    assert_eq!(display.channel_count(), 2);
    for c in 1..=2 {
        assert!(h.drew(&format!("Ch {c}")), "{:?}", h.texts());
    }
    for absent in ["Hold Shift", "Apply pseudocolor", " – "] {
        assert!(!h.shows(absent), "{absent:?} in {:?}", h.texts());
    }

    h.click_text("Ch 2");
    let enabled: Vec<bool> = (h.app.core.document().unwrap().display().settings().iter())
        .map(|s| s.enabled)
        .collect();
    assert_eq!(enabled, [true, false]);
}
