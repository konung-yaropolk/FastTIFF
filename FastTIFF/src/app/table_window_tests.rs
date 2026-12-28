use super::*;
use fasttiff_plugin_api::Column;

/// Six significant digits, whole numbers whole, an exponent only far from
/// one, and the words the CSV uses for what is not a number.
#[test]
fn a_number_is_shown_to_six_significant_digits() {
    for (v, shown) in [
        (0.0, "0"),
        (-0.0, "0"),
        (3.0, "3"),
        (-12.0, "-12"),
        (0.1 + 0.2, "0.3"),
        (std::f64::consts::PI, "3.14159"),
        (123456.789, "123457"),
        (999999.5, "1000000"),
        (123456789.0, "123456789"),
        (0.000123456789, "0.000123457"),
        (1.5e-7, "1.5e-7"),
        (6.02214076e23, "6.02214e23"),
        (-2.5e12, "-2.5e12"),
        (f64::NAN, "NaN"),
        (f64::INFINITY, "Infinity"),
        (f64::NEG_INFINITY, "-Infinity"),
    ] {
        assert_eq!(shown_f64(v), shown, "{v:?}");
    }
}

/// A title is a file name once what no file system takes is made safe.
#[test]
fn a_table_is_saved_under_its_title() {
    assert_eq!(csv_name("Results"), "Results.csv");
    assert_eq!(
        csv_name("Area: per region / frame?"),
        "Area_ per region _ frame_.csv"
    );
    assert_eq!(csv_name("  trailing dots... "), "trailing dots.csv");
    assert_eq!(csv_name(""), "table.csv");
    assert_eq!(csv_name("..."), "table.csv");
    assert_eq!(csv_name("tab\there"), "tab_here.csv");
    assert!(csv_name(&"x".repeat(500)).len() <= 124);
}

#[test]
fn the_shape_is_counted_in_words() {
    let t = Table::new("t")
        .column(Column::i64("a", vec![0; 1234]))
        .column(Column::i64("b", vec![0; 1234]));
    assert_eq!(shape(&t), "1,234 rows × 2 columns");
    let one = Table::new("t").column(Column::i64("a", vec![0]));
    assert_eq!(shape(&one), "1 row × 1 column");
    assert_eq!(shape(&Table::new("t")), "0 rows × 0 columns");
    assert_eq!(thousands(999), "999");
    assert_eq!(thousands(1_000_000), "1,000,000");
}

/// A row is a line high, so text with line breaks is shown on one.
#[test]
fn text_is_shown_on_one_line() {
    assert_eq!(one_line("a\r\nb\nc\rd"), "a b c d");
    assert_eq!(one_line("plain"), "plain");
}

/// A window opens big enough to read and small enough to sit beside the
/// picture, however many rows and columns there are.
#[test]
fn a_window_opens_within_bounds() {
    let small = opening_size(&Table::new("t").column(Column::i64("n", vec![1])));
    let huge = opening_size(&(0..200).fold(Table::new("t"), |t, i| {
        t.column(Column::f64(format!("column {i}"), vec![0.0; 100_000]))
    }));
    let scale = super::super::scale::UI_SCALE;
    for size in [small, huge] {
        let native = size * scale;
        assert!((320.0..=900.0).contains(&native.x), "{native:?}");
        assert!((180.0..=640.0).contains(&native.y), "{native:?}");
    }
    assert!(huge.x > small.x && huge.y > small.y);
}

/// The columns in view are those that overlap it, and the blanks either side
/// are as wide as what they stand in for, gaps included, so the grid is as
/// wide as with every column laid out.
#[test]
fn a_span_is_the_columns_in_view() {
    let widths = [50.0, 60.0, 70.0, 80.0, 90.0];
    let gap = 10.0;
    // Columns start at 0, 60, 130, 210, 300; the last ends at 390.
    let span = |min: f32, max: f32| Span::of(&widths, 0.0, gap, egui::Rangef::new(min, max));

    let all = span(0.0, 1000.0);
    assert_eq!(
        (all.columns.clone(), all.before, all.after),
        (0..5, None, None)
    );

    // 140..250 meets the third column (130..200) and the fourth (210..290).
    let middle = span(140.0, 250.0);
    assert_eq!(middle.columns, 2..4);
    assert_eq!(middle.x, 130.0);
    assert_eq!(middle.before, Some(50.0 + 10.0 + 60.0));
    assert_eq!(middle.after, Some(90.0));
    // In a gap, the column after it starts the span.
    assert_eq!(span(205.0, 207.0).columns, 3..3);
    assert_eq!(span(195.0, 207.0).columns, 2..3);

    // Each blank and its gap is as wide as what it stands for.
    let laid_out = |s: &Span| {
        let shown: f32 = widths[s.columns.clone()].iter().map(|w| w + gap).sum();
        s.before.map_or(0.0, |b| b + gap) + shown + s.after.map_or(0.0, |a| a + gap)
    };
    let whole: f32 = widths.iter().map(|w| w + gap).sum();
    for s in [all, middle, span(0.0, 10.0), span(380.0, 2000.0)] {
        assert_eq!(laid_out(&s), whole, "{s:?}");
    }

    // A view that is not one — a sizing pass — lays out no column.
    let none = Span::of(&widths, 0.0, gap, egui::Rangef::NOTHING);
    assert!(none.columns.is_empty(), "{none:?}");
    assert_eq!(laid_out(&none), whole);
    assert_eq!(
        Span::of(&[], 0.0, gap, egui::Rangef::new(0.0, 100.0)).columns,
        0..0
    );
}

/// A table in a headless app, its window open and drawn.
fn showing(table: Table) -> super::super::headless::Headless {
    use super::super::headless::{stack, Headless};
    use super::super::platform::Target;
    let mut h = Headless::new(Target::Desktop)
        .sized(egui::vec2(1200.0, 900.0), 1.0)
        .maximized(true);
    h.open_bytes(stack(16, 16, 1), "cells.tif");
    h.settle();
    h.app.show_table(0, table);
    h.frames(3);
    h
}

/// Hover `at` long enough for a tooltip, and say how many times each of
/// `texts` was drawn then.
fn drawn_on_hover(
    h: &mut super::super::headless::Headless,
    at: egui::Pos2,
    texts: &[&str],
) -> Vec<usize> {
    h.hover(at);
    h.frames(60);
    let drawn = h.texts();
    texts
        .iter()
        .map(|t| drawn.iter().filter(|(d, _)| d == t).count())
        .collect()
}

/// One tooltip where a cell does not say it all, and none where it does: a
/// rounded number gets the CSV's digits, text cut short its whole, once; a
/// short text nothing.
#[test]
fn a_cell_has_a_tooltip_only_when_it_does_not_say_it_all() {
    let long = format!(
        "{} does not fit in its column at all {}",
        "x".repeat(40),
        "y".repeat(80)
    );
    // The numbers first: the long text's column opens at its widest, as wide
    // as the window, and a column right of the window is not laid out.
    let table = Table::new("t")
        .column(Column::f64("Area", vec![1.0 / 3.0, 2.5]))
        .column(Column::str("Label", vec![long.clone(), "short".into()]));

    let mut h = showing(table.clone());
    let at = h.text_rect("0.333333").center();
    let exact = CsvF64(1.0 / 3.0).to_string();
    assert_eq!(
        drawn_on_hover(&mut h, at, &["0.333333", &exact]),
        [1, 1],
        "the shown digits, and the exact ones once: {:?}",
        h.texts()
    );

    let mut h = showing(table.clone());
    let at = h.text_rect("2.5").center();
    assert_eq!(drawn_on_hover(&mut h, at, &["2.5"]), [1], "{:?}", h.texts());

    let mut h = showing(table.clone());
    let at = h.text_rect("short").center();
    assert_eq!(
        drawn_on_hover(&mut h, at, &["short"]),
        [1],
        "{:?}",
        h.texts()
    );

    // The cut-short cell's galley holds the whole text, so it is drawn
    // twice: the cell and one tooltip.
    let mut h = showing(table);
    let at = h.text_rect(&long).center();
    assert_eq!(drawn_on_hover(&mut h, at, &[&long]), [2], "{:?}", h.texts());
}

/// Text with a line break is shown on one line, and whole, breaks and all,
/// on hover, though it fits.
#[test]
fn text_put_on_one_line_is_whole_on_hover() {
    let table = Table::new("t").column(Column::str("Label", vec!["two\nlines".into()]));
    let mut h = showing(table);
    let at = h.text_rect("two lines").center();
    assert_eq!(
        drawn_on_hover(&mut h, at, &["two lines", "two\nlines"]),
        [1, 1],
        "{:?}",
        h.texts()
    );
}

/// A replacement table's columns are measured again, for its values; a
/// column the user dragged keeps that width when the new table has a column
/// of its name in its place.
#[test]
fn a_replacement_is_measured_again_but_keeps_what_the_user_dragged() {
    let labels = |label: &str| {
        Table::new("Areas")
            .column(Column::str("Label", vec![label.to_string(); 5]))
            .column(Column::str("Group", vec![label.to_string(); 5]))
    };
    let mut h = showing(labels("a"));
    let narrow = h.app.tables[0].widths.clone().expect("measured");

    h.app
        .show_table(0, labels("a label of some thirty letters"));
    h.frames(3);
    assert_eq!(h.app.tables.len(), 1, "the same window");
    let wide = h.app.tables[0].widths.clone().expect("measured");
    assert!(wide[0] > narrow[0] + 100.0, "{narrow:?} -> {wide:?}");
    assert!(
        h.drew("a label of some thirty letters"),
        "drawn, at the width measured: {:?}",
        h.texts()
    );

    // The user drags the first column's handle — on the gap after it — 40
    // points wider.
    let gap = h.ctx.global_style().spacing.item_spacing.x;
    let label = h.text_rect("Label");
    let handle = egui::pos2(label.min.x + wide[0] + gap / 2.0, label.center().y);
    h.drag(handle, handle + egui::vec2(40.0, 0.0));
    h.frames(2);
    let dragged = h.app.tables[0].widths.clone().unwrap()[0];
    assert!(
        (dragged - (wide[0] + 40.0)).abs() < 2.0,
        "{} -> {dragged}",
        wide[0]
    );
    assert_eq!(h.app.tables[0].dragged[0], Some(dragged));

    // Narrow values again: the dragged column keeps its width, the other is
    // measured again.
    h.app.show_table(0, labels("a"));
    h.frames(3);
    let after = h.app.tables[0].widths.clone().unwrap();
    assert_eq!(after[0], dragged);
    assert_eq!(after[1], narrow[1]);

    // A column of another name in that place is measured afresh.
    h.app.show_table(
        0,
        Table::new("Areas")
            .column(Column::str("Name", vec!["a".to_string(); 5]))
            .column(Column::str("Group", vec!["a".to_string(); 5])),
    );
    h.frames(3);
    let renamed = h.app.tables[0].widths.clone().unwrap();
    assert!(renamed[0] < dragged - 40.0, "{renamed:?}");
}
