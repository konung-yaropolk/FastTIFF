//! A [`Table`] a plugin returned, in a window of its own, and saved as CSV.
//!
//! A table is a result, not a view of the picture: a measurement's row per
//! region and plane, a count per group. So its window is an ordinary one the
//! user can put behind the app, it stays when another file is opened, and
//! there may be several — one per table, until the plugin that made one makes
//! it again, when the new table takes the old one's window.
//!
//! The grid lays out only the rows and the columns in view, so a table of a
//! hundred thousand rows, or of four thousand columns, draws as quickly as
//! one of ten. Save CSV writes exactly [`Table::write_csv`] — the file a
//! plugin author can test against — asked where and written on a worker on
//! the desktop, handed to the downloads in a browser.

use super::dialog;
use super::platform::{Current, Destination, Placement, Platform as _, Purpose, TARGET};
use super::*;
use egui::RichText;
use fasttiff_plugin_api::table::CsvF64;
use fasttiff_plugin_api::{ColumnData, Table};
use std::borrow::Cow;
use std::sync::Arc;

/// The rows a window opens tall enough for; more scroll.
const OPENING_ROWS: usize = 20;

/// What a character is wide, in points, near enough to size a window before
/// it has been drawn: egui's body text is about this wide in its digits.
const CHAR_WIDTH: f32 = 7.0;

/// The narrowest and widest a column opens at. Wider text is cut short with
/// an ellipsis and shown whole on hover; the user can drag a column wider.
const COLUMN_WIDTH: std::ops::RangeInclusive<f32> = 40.0..=320.0;

/// The narrowest the user can drag a column to.
const NARROWEST: f32 = *COLUMN_WIDTH.start() / 2.0;

/// Rows at each end of a column looked at for how wide it opens: enough to
/// see the widths its values come in without reading a long table through.
const MEASURED_ROWS: usize = 100;

/// Cells looked at across every column for how wide they open, which takes
/// fewer rows of each column of a wide table: the first frame of 4096
/// columns, at 200 rows each, took 0.3 s in a release build.
const MEASURED_CELLS: usize = 1 << 15;

/// One table on screen.
pub(super) struct TableWindow {
    /// The plugin that returned it. Its next table of the same title replaces
    /// this one, in this window.
    pub plugin: usize,
    /// Shared with a save on a worker, which writes it while it is shown.
    pub table: Arc<Table>,
    /// The window's identity: unique in the session and fixed while it is
    /// open, as a [`dialog::Dialog`]'s must be.
    id: String,
    /// The size it opens at, worked out once. On the desktop a size handed
    /// over each frame is a live one (see `dialog::show_own_window`), and one
    /// worked out again from a replacement table would undo a resize the user
    /// made.
    size: egui::Vec2,
    /// How wide each column is drawn: measured on the frame the table is
    /// first drawn, in the fonts it is drawn with, then as the user drags;
    /// `None` until then.
    widths: Option<Vec<f32>>,
    /// The width the user dragged each column to, `None` for one left alone.
    /// It outlasts a replacement table, for the column of the same name in
    /// the same place.
    dragged: Vec<Option<f32>>,
    /// Bring the window to the front on its next frame: a replacement table
    /// arrived in it.
    raise: bool,
    /// What the last frame laid out, for the tests to hold the grid to
    /// laying out only what is in view.
    #[cfg(test)]
    pub laid_out: LaidOut,
}

/// What one frame of a grid laid out.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct LaidOut {
    /// Rows of the body.
    pub rows: usize,
    /// Cells of the table's own columns in those rows: no row numbers, no
    /// blanks.
    pub cells: usize,
}

impl TableWindow {
    /// A window for `table`, which `plugin` returned; `serial` makes its id
    /// unique.
    pub fn new(plugin: usize, table: Table, serial: u64) -> Self {
        let size = opening_size(&table);
        TableWindow {
            plugin,
            dragged: vec![None; table.columns.len()],
            table: Arc::new(table),
            id: format!("plugin_table_{serial}"),
            size,
            widths: None,
            raise: false,
            #[cfg(test)]
            laid_out: LaidOut::default(),
        }
    }

    /// Show `table` here in place of the one shown: a plugin's newer answer
    /// to the same question. The window stays where the user put it, at the
    /// size they gave it. The columns are measured again, for the new values,
    /// except that one the user dragged keeps its width when the new table
    /// has a column of the same name in the same place.
    pub fn replace(&mut self, table: Table) {
        self.dragged = table
            .columns
            .iter()
            .enumerate()
            .map(
                |(i, c)| match (self.table.columns.get(i), self.dragged.get(i)) {
                    (Some(old), Some(&Some(w))) if old.name == c.name => Some(w),
                    _ => None,
                },
            )
            .collect();
        self.table = Arc::new(table);
        self.widths = None;
        self.raise = true;
    }

    /// What the window is titled: the table's title, or what it is when it
    /// has none.
    fn title(&self) -> &str {
        match self.table.title.trim() {
            "" => "Table",
            t => t,
        }
    }
}

/// What the window asks the app to do next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TableAction {
    None,
    Close,
    Save,
}

/// Draw `win`, and say what the user asked of it.
pub(super) fn table_window(ctx: &egui::Context, win: &mut TableWindow) -> TableAction {
    if std::mem::take(&mut win.raise) {
        dialog::raise(ctx, &win.id);
    }
    let mut action = TableAction::None;
    let mut open = true;
    // Cloned: the body below borrows the window mutably for its widths.
    let (id, title) = (win.id.clone(), win.title().to_string());
    let spec = dialog::Dialog {
        id: &id,
        title: &title,
        size: win.size,
        // The grid scrolls itself, and claims the height left below the
        // bar: a window that fitted its height to its content would have
        // nothing to divide.
        scroll: false,
        fit_height: false,
        resizable: true,
        // Read beside the picture, not a control acting on it.
        always_on_top: false,
    };
    dialog::show(ctx, spec, &mut open, |ui| {
        // One row, never wrapped: the save, and what there is to save.
        ui.horizontal(|ui| {
            if ui
                .button(TARGET.save_label("CSV"))
                .on_hover_text("The table as comma-separated values, for a spreadsheet")
                .clicked()
            {
                action = TableAction::Save;
            }
            ui.label(RichText::new(shape(&win.table)).weak());
        });
        ui.separator();
        grid(ui, win, egui::Id::new(&id));
    });
    if !open {
        return TableAction::Close;
    }
    action
}

/// "1,000 rows × 3 columns".
fn shape(t: &Table) -> String {
    let rows = t.rows();
    let cols = t.columns.len();
    format!(
        "{} row{} × {cols} column{}",
        thousands(rows),
        if rows == 1 { "" } else { "s" },
        if cols == 1 { "" } else { "s" },
    )
}

/// `1234567` -> `"1,234,567"`.
fn thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, d) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(d);
    }
    out
}

/// A column's heading: its name, and its unit when it has one.
fn heading(name: &str, unit: &str) -> String {
    match unit {
        "" => name.to_string(),
        unit => format!("{name} ({unit})"),
    }
}

/// The grid: a header that stays put, and only the rows and the columns in
/// view laid out.
///
/// egui_extras' table lays out only the rows in view, but every column of
/// each, a child `Ui` a cell whether it is on screen or not, so a frame cost
/// as much as the table had columns: 28 ms at 300 columns and 425 ms at
/// 4096, the most a plugin may return, with about ten of them on screen. So
/// the table is handed only the columns in view ([`Span`]), with a blank as
/// wide as the columns either side standing in for them, which keeps the
/// sideways scroll the whole table's width; a frame then takes about 1 ms
/// at any number of columns (a 900 x 640 window, release build). Every
/// column is exact, at the width kept in the window, and the handles that
/// resize them are this grid's own: egui_extras would keep a dragged width
/// by the column's place among those it is handed, and that place moves as
/// the view does.
fn grid(ui: &mut egui::Ui, win: &mut TableWindow, id: egui::Id) {
    use egui_extras::{Column, TableBuilder};

    let table = &*win.table;
    let dragged = &mut win.dragged;
    let widths = win.widths.get_or_insert_with(|| {
        let mut measured = widths(ui, table);
        for (w, d) in measured.iter_mut().zip(dragged.iter()) {
            if let Some(d) = d {
                *w = *d;
            }
        }
        measured
    });
    let rows = table.rows();
    let row_height = ui.spacing().interact_size.y;
    let gap = ui.spacing().item_spacing.x;
    let numbers = egui::Layout::right_to_left(egui::Align::Center);
    let row_number_width = char_width(ui) * thousands(rows).len().max(1) as f32;
    let (mut rows_laid_out, mut cells_laid_out) = (0, 0);
    egui::ScrollArea::horizontal()
        .id_salt(id.with("sideways"))
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let top = ui.cursor().top();
            let first_x = ui.cursor().left() + row_number_width + gap;
            let span = Span::of(widths, first_x, gap, ui.clip_rect().x_range());
            let shown = &table.columns[span.columns.clone()];
            let mut builder = TableBuilder::new(ui)
                .id_salt(id.with("grid"))
                .striped(true)
                .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
                // All the height the window has left, however tall the user
                // makes it.
                .auto_shrink([false, false])
                .min_scrolled_height(0.0)
                .max_scroll_height(f32::INFINITY)
                .column(Column::exact(row_number_width));
            let blanks = |w: Option<f32>| w.map(Column::exact);
            for column in blanks(span.before)
                .into_iter()
                .chain(
                    widths[span.columns.clone()]
                        .iter()
                        .map(|&w| Column::exact(w)),
                )
                .chain(blanks(span.after))
            {
                builder = builder.column(column);
            }
            builder
                .header(row_height, |mut header| {
                    header.col(|ui| {
                        ui.with_layout(numbers, |ui| ui.strong("#"));
                    });
                    if span.before.is_some() {
                        header.col(|_| {});
                    }
                    for c in shown {
                        header.col(|ui| {
                            let text = heading(&c.name, &c.unit);
                            let layout = match c.data {
                                ColumnData::Str(_) => {
                                    egui::Layout::left_to_right(egui::Align::Center)
                                }
                                _ => numbers,
                            };
                            ui.with_layout(layout, |ui| {
                                ui.add(egui::Label::new(RichText::new(text).strong()).truncate());
                            });
                        });
                    }
                    if span.after.is_some() {
                        header.col(|_| {});
                    }
                })
                .body(|body| {
                    body.rows(row_height, rows, |mut row| {
                        let r = row.index();
                        row.col(|ui| {
                            ui.with_layout(numbers, |ui| {
                                ui.label(RichText::new((r + 1).to_string()).weak());
                            });
                        });
                        if span.before.is_some() {
                            row.col(|_| {});
                        }
                        for c in shown {
                            row.col(|ui| cell(ui, &c.data, r, numbers));
                        }
                        if span.after.is_some() {
                            row.col(|_| {});
                        }
                        rows_laid_out += 1;
                        cells_laid_out += shown.len();
                    });
                });
            resize_handles(ui, id, &span, widths, dragged, top);
        });
    #[cfg(test)]
    {
        win.laid_out = LaidOut {
            rows: rows_laid_out,
            cells: cells_laid_out,
        };
    }
    #[cfg(not(test))]
    let _ = (rows_laid_out, cells_laid_out);
}

/// Which columns of a grid are in view, and the blanks that stand in for the
/// rest.
#[derive(Clone, Debug, PartialEq)]
struct Span {
    /// The columns that overlap the view.
    columns: std::ops::Range<usize>,
    /// Where the first of them starts.
    x: f32,
    /// How wide a blank stands in for the columns left of the view: their
    /// widths and the gaps between them. `None` when there are none.
    before: Option<f32>,
    /// The same for the columns right of the view.
    after: Option<f32>,
}

impl Span {
    /// The columns of `widths` that overlap `view`, the first starting at `x`
    /// and each followed by `gap`, as the grid lays them out.
    fn of(widths: &[f32], x: f32, gap: f32, view: egui::Rangef) -> Span {
        let n = widths.len();
        let (mut first, mut end, mut first_x) = (n, n, x);
        let mut left = x;
        for (i, &w) in widths.iter().enumerate() {
            if left > view.max {
                end = i;
                break;
            }
            if first == n && left + w >= view.min {
                (first, first_x) = (i, left);
            }
            left += w + gap;
        }
        // None overlaps — the view is in a gap, or is none, in a sizing
        // pass: an empty span where the next column would start.
        if first == n {
            (first, first_x) = (end, left);
        }
        let blank = |skipped: &[f32]| {
            (!skipped.is_empty())
                .then(|| skipped.iter().sum::<f32>() + gap * (skipped.len() - 1) as f32)
        };
        Span {
            columns: first..end,
            x: first_x,
            before: blank(&widths[..first]),
            after: blank(&widths[end..]),
        }
    }
}

/// A handle on the gap after each column in view, the height of the grid
/// from `top`, that drags the column wider or narrower, drawn as
/// egui_extras draws its own. A dragged width is kept in `dragged` too, so
/// a replacement table keeps it.
fn resize_handles(
    ui: &mut egui::Ui,
    id: egui::Id,
    span: &Span,
    widths: &mut [f32],
    dragged: &mut [Option<f32>],
    top: f32,
) {
    let bottom = ui.min_rect().bottom();
    let gap = ui.spacing().item_spacing.x;
    let grab = ui.style().interaction.resize_grab_radius_side;
    let busy = ui.input(|i| i.pointer.any_down() || i.pointer.any_pressed());
    let mut x = span.x;
    for i in span.columns.clone() {
        let line = x + widths[i] + gap / 2.0;
        x += widths[i] + gap;
        let rect = egui::Rect::from_x_y_ranges(line..=line, top..=bottom).expand(grab);
        let handle = ui.interact(rect, id.with(("resize", i)), egui::Sense::click_and_drag());
        let mut drawn = line;
        let pointer = ui.ctx().pointer_latest_pos();
        if let Some(pointer) = pointer.filter(|_| handle.dragged()) {
            let w = (widths[i] + pointer.x - line).max(NARROWEST);
            drawn = line - widths[i] + w;
            widths[i] = w;
            dragged[i] = Some(w);
        }
        let hovered = handle.hovered() && !busy;
        if hovered || handle.dragged() {
            ui.set_cursor_icon(egui::CursorIcon::ResizeColumn);
        }
        let visuals = &ui.style().visuals.widgets;
        let stroke = if handle.dragged() {
            visuals.active.bg_stroke
        } else if hovered {
            visuals.hovered.bg_stroke
        } else {
            visuals.noninteractive.bg_stroke
        };
        ui.painter()
            .line_segment([egui::pos2(drawn, top), egui::pos2(drawn, bottom)], stroke);
    }
}

/// One cell: a number to the right, text to the left, on one line. A
/// tooltip only where the cell does not say it all — a number rounded or
/// cut short gets the exact digits the CSV holds, text cut short or put on
/// one line the whole of it — and worked out only under the pointer.
fn cell(ui: &mut egui::Ui, data: &ColumnData, row: usize, numbers: egui::Layout) {
    match data {
        ColumnData::F64(v) => {
            let v = v[row];
            let shown = shown_f64(v);
            ui.with_layout(numbers, |ui| {
                let r = ui.add(
                    egui::Label::new(&shown)
                        .truncate()
                        .show_tooltip_when_elided(false),
                );
                if r.hovered() {
                    let exact = CsvF64(v).to_string();
                    if exact != shown || elided(&r) {
                        r.on_hover_text(exact);
                    }
                }
            });
        }
        // Cut short, egui's own tooltip has the whole number, which is the
        // CSV's.
        ColumnData::I64(v) => {
            ui.with_layout(numbers, |ui| {
                ui.add(egui::Label::new(v[row].to_string()).truncate());
            });
        }
        ColumnData::Str(v) => {
            let text = &v[row];
            let line = one_line(text);
            let r = ui.add(
                egui::Label::new(line.as_ref())
                    .truncate()
                    .show_tooltip_when_elided(false),
            );
            if r.hovered() && (matches!(line, Cow::Owned(_)) || elided(&r)) {
                r.on_hover_text(text);
            }
        }
    }
}

/// Whether a label was cut short to fit its cell. The text's own width
/// and the label's differ by rounding, up to 0.6 pt for "2.5"; cutting
/// short takes at least an ellipsis, several points.
fn elided(r: &egui::Response) -> bool {
    r.intrinsic_size()
        .is_some_and(|size| size.x > r.rect.width() + 2.0)
}

/// Text on one line: a row is one line high, so a line break in a label
/// would draw into the row below.
fn one_line(s: &str) -> Cow<'_, str> {
    if s.contains(['\r', '\n']) {
        Cow::Owned(s.replace("\r\n", " ").replace(['\r', '\n'], " "))
    } else {
        Cow::Borrowed(s)
    }
}

/// A number as the grid shows it: to six significant digits — past what any
/// measurement here is good for, short enough to scan a column of — with a
/// whole number shown whole, and an exponent only far from one.
pub(super) fn shown_f64(v: f64) -> String {
    if v.is_nan() {
        return "NaN".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    if v == 0.0 {
        return "0".into();
    }
    let a = v.abs();
    if (1e-4..1e9).contains(&a) {
        let decimals = (5 - a.log10().floor() as i32).max(0) as usize;
        trim_zeros(format!("{v:.decimals$}"))
    } else {
        let s = format!("{v:.5e}");
        match s.split_once('e') {
            Some((mantissa, exp)) => format!("{}e{exp}", trim_zeros(mantissa.to_string())),
            None => s,
        }
    }
}

/// `"1.50000"` -> `"1.5"`, `"2.000"` -> `"2"`; a number with no point is
/// left alone.
fn trim_zeros(s: String) -> String {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

/// How wide a digit is drawn here, in points.
fn char_width(ui: &egui::Ui) -> f32 {
    let galley = egui::WidgetText::from("0000000000").into_galley(
        ui,
        Some(egui::TextWrapMode::Extend),
        f32::INFINITY,
        egui::TextStyle::Body,
    );
    galley.size().x / 10.0
}

/// How wide each column opens: as wide as its heading or the widest value
/// among the rows at either end, within [`COLUMN_WIDTH`]: up to
/// [`MEASURED_ROWS`] at each, fewer when [`MEASURED_CELLS`] runs out.
fn widths(ui: &egui::Ui, table: &Table) -> Vec<f32> {
    let ch = char_width(ui);
    let pad = 2.0 * ui.spacing().item_spacing.x + ch;
    let rows = table.rows();
    let each_end = (MEASURED_CELLS / (2 * table.columns.len().max(1))).clamp(1, MEASURED_ROWS);
    let sample: Vec<usize> = if rows <= 2 * each_end {
        (0..rows).collect()
    } else {
        (0..each_end).chain(rows - each_end..rows).collect()
    };
    table
        .columns
        .iter()
        .map(|c| {
            let widest = sample
                .iter()
                .map(|&r| match &c.data {
                    ColumnData::F64(v) => shown_f64(v[r]).chars().count(),
                    ColumnData::I64(v) => v[r].to_string().len(),
                    ColumnData::Str(v) => v[r].chars().count(),
                })
                .max()
                .unwrap_or(0);
            let chars = widest.max(heading(&c.name, &c.unit).chars().count());
            (chars as f32 * ch + pad).clamp(*COLUMN_WIDTH.start(), *COLUMN_WIDTH.end())
        })
        .collect()
}

/// The size a window for `table` opens at: wide enough for its columns and
/// tall enough for [`OPENING_ROWS`] of its rows, within what a laptop's
/// screen leaves beside the picture. In points, before the browser's scale
/// ([`super::scale::UI_SCALE`]), which a pop-up is drawn without.
fn opening_size(table: &Table) -> egui::Vec2 {
    let columns: f32 = table
        .columns
        .iter()
        .map(|c| {
            let chars = heading(&c.name, &c.unit).chars().count().max(match c.data {
                ColumnData::F64(_) => 10,
                ColumnData::I64(_) => 8,
                ColumnData::Str(_) => 12,
            });
            (chars as f32 * CHAR_WIDTH + 16.0).clamp(*COLUMN_WIDTH.start(), *COLUMN_WIDTH.end())
        })
        .sum();
    let row_numbers = CHAR_WIDTH * thousands(table.rows()).len() as f32 + 16.0;
    let width = (columns + row_numbers + 40.0).clamp(320.0, 900.0);
    // The bar, the header, the rows, and the window's margins.
    let rows = table.rows().clamp(1, OPENING_ROWS) as f32;
    let height = (30.0 + 22.0 + rows * 22.0 + 24.0).clamp(180.0, 640.0);
    egui::vec2(width, height) / super::scale::UI_SCALE
}

/// The name a table is saved under: its title, with what no file system takes
/// in a name made safe, and `.csv`.
pub(super) fn csv_name(title: &str) -> String {
    let safe: String = title
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => '_',
            c if c.is_control() => '_',
            c => c,
        })
        .take(120)
        .collect();
    // Windows refuses a name ending in a dot or a space.
    let safe = safe.trim().trim_end_matches(['.', ' ']);
    if safe.is_empty() {
        "table.csv".to_string()
    } else {
        format!("{safe}.csv")
    }
}

impl ViewerApp {
    /// Show `table`, which plugin `index` returned: in the window of its last
    /// table of the same title, or in a new one.
    pub(super) fn show_table(&mut self, index: usize, table: Table) {
        match self
            .tables
            .iter_mut()
            .find(|w| w.plugin == index && w.table.title == table.title)
        {
            Some(open) => open.replace(table),
            None => {
                self.table_serial += 1;
                self.tables
                    .push(TableWindow::new(index, table, self.table_serial));
            }
        }
    }

    /// Draw every table window, and do what was asked of them.
    pub(super) fn poll_tables(&mut self, ctx: &egui::Context) {
        let mut save = None;
        let mut closed = Vec::new();
        for (i, win) in self.tables.iter_mut().enumerate() {
            match table_window(ctx, win) {
                TableAction::None => {}
                TableAction::Close => closed.push(i),
                TableAction::Save => save = Some(i),
            }
        }
        // Saved first: a close of another window in the same frame moves the
        // indices after it.
        if let Some(i) = save {
            self.save_table(i);
        }
        for i in closed.into_iter().rev() {
            self.tables.remove(i);
        }
    }

    /// Save CSV: the table at `i` as [`Table::write_csv`] writes it. Asked
    /// where on the desktop, beside the document's file, and written there on
    /// a worker with Stop, as a TIFF is: a table at the most cells a plugin
    /// may return is seconds of writing (a million rows of ten columns took
    /// 0.88 s in a release build), which the interface, and every window it
    /// draws, would otherwise stand still for. Handed to the downloads in a
    /// browser, where a job runs on the frame that asked.
    fn save_table(&mut self, i: usize) {
        if self.job.is_some() {
            self.say(self.busy_message());
            return;
        }
        let suggested = csv_name(&self.tables[i].table.title);
        let destination = match TARGET.place("", suggested) {
            Placement::At(destination) => destination,
            Placement::Ask(name) => {
                let filters = [fasttiff_plugin_api::FileType::new("CSV (*.csv)", &["csv"])];
                let dir = self.core.document().and_then(|d| d.save_dir());
                match Current::ask_path(Purpose::Save, Some(&name), dir.as_deref(), &filters) {
                    Some(path) => Destination::File(path),
                    // Cancelled: not a failure, and not worth a status line.
                    None => return,
                }
            }
        };
        let (destination, name) = match destination {
            Destination::File(path) => {
                // A spreadsheet tells CSV by its extension, so a name typed
                // without one gets it.
                let path = if path.extension().is_none() {
                    path.with_extension("csv")
                } else {
                    path
                };
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| path.display().to_string());
                (Destination::File(path), name)
            }
            Destination::Download(name) => (Destination::Download(name.clone()), name),
        };
        let table = Arc::clone(&self.tables[i].table);
        let (_, cancel, _) = self.begin_job(Job::new("Saving"));
        let tx = self.open_tx.clone();
        Current::spawn_job(move || {
            let result = contained("the CSV writer", || write_csv(&table, destination, &cancel))
                .unwrap_or_else(Err);
            let outcome = WriteOutcome::of(result, &cancel);
            // The registry was never taken: a CSV is the app's own writing.
            let _ = tx.send(Incoming::Wrote(None, name, outcome));
            wake_ui();
        });
    }
}

/// Write `table` as CSV to `destination`, stopping when `cancel` is set. A
/// file left part-written, by Stop or by a failure, is removed: half a table
/// is no table.
fn write_csv(
    table: &Table,
    destination: Destination,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<(), String> {
    match destination {
        Destination::File(path) => {
            let file = std::fs::File::create(&path).map_err(|e| e.to_string())?;
            let wrote = table.write_csv(Stoppable { file, cancel });
            if wrote.is_err() {
                let _ = std::fs::remove_file(&path);
            }
            wrote.map_err(|e| e.to_string())
        }
        Destination::Download(name) => table
            .to_csv()
            .and_then(|csv| Current::download(csv.as_bytes(), &name, "text/csv")),
    }
}

/// A file that refuses the next write once Stop is pressed, so a long save
/// ends between two of [`Table::write_csv`]'s buffered writes.
struct Stoppable<'a> {
    file: std::fs::File,
    cancel: &'a std::sync::atomic::AtomicBool,
}

impl std::io::Write for Stoppable<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(std::io::Error::other("stopped"));
        }
        self.file.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

#[cfg(test)]
#[path = "table_window_tests.rs"]
mod tests;
