//! The Plugins menu and the dialog a plugin declares.
//!
//! The plugin never draws: it hands over a list of [`ParamDecl`]s and this
//! renders them. That is what lets a `.dll` compiled by someone else's
//! toolchain have a dialog at all — see `fasttiff_plugin_api::params` for why
//! passing an `&mut egui::Ui` across that boundary is not an option.

use super::platform::{Current, Platform as _, Purpose, TARGET};
use egui::RichText;
use fast_tiff_viewer::plugins::Registry;
use fasttiff_plugin_api::{ParamDecl, ParamKind, ParamValue, Params, PluginInfo};

/// What the menu asked for.
pub(super) enum MenuAction {
    /// Run this plugin, showing its dialog first if it declared one.
    Run(usize),
    Export(usize),
    /// Open the point counter, the app's own tool (see `point_counter`).
    PointCounter,
    #[cfg(feature = "plugin-roi-overlay")]
    Regions(super::roi_overlay::Action),
    /// Open the folder plugins are installed into, where there is one to
    /// open — see [`plugins_menu`].
    OpenPluginFolder,
    None,
}

/// The submenu the point counter is listed in.
const ANALYSIS: &str = "Analysis";

/// One entry of the menu: a plugin from the registry, or a tool of the app's
/// own listed among them.
#[derive(Clone, Copy)]
enum Item<'a> {
    Plugin(usize, &'a PluginInfo),
    DocumentTools,
}

impl Item<'_> {
    fn name(&self) -> &str {
        match self {
            Item::Plugin(_, info) => &info.name,
            #[cfg(not(feature = "plugin-roi-overlay"))]
            Item::DocumentTools => super::point_counter::NAME,
            #[cfg(feature = "plugin-roi-overlay")]
            Item::DocumentTools => fasttiff_builtin_plugins::roi_overlay::MENU,
        }
    }
}

/// The registry's groups, as [`Registry::grouped`] gives them, with the app's
/// own tools merged in.
///
/// The point counter is not a plugin — a plugin keeps nothing between runs,
/// and the counter is a session (see `point_counter`) — but it is used like
/// one, so it is listed like one: under "Analysis", in name order among any
/// plugins that chose the same submenu, and in a submenu of its own, in its
/// sorted place, when none did. The registry's own order is by
/// `(menu_path, name)`, compared the same way.
fn with_app_tools<'a>(
    groups: Vec<(&'a str, Vec<(usize, &'a PluginInfo)>)>,
) -> Vec<(&'a str, Vec<Item<'a>>)> {
    let mut groups: Vec<(&str, Vec<Item>)> = groups
        .into_iter()
        .map(|(path, items)| {
            let items = items.into_iter().map(|(i, info)| Item::Plugin(i, info));
            (path, items.collect())
        })
        .collect();
    let at = groups.partition_point(|(path, _)| *path < ANALYSIS);
    if groups.get(at).is_none_or(|(path, _)| *path != ANALYSIS) {
        groups.insert(at, (ANALYSIS, Vec::new()));
    }
    let items = &mut groups[at].1;
    let tool = Item::DocumentTools;
    let at = items.partition_point(|item| item.name() < tool.name());
    items.insert(at, tool);
    groups
}

/// The Plugins menu button and its contents. `has_stack`: whether an image is
/// open, which the app's own tools need. `plugin_folder`: whether there is a
/// folder to install plugins into, to offer to open
/// ([`Target::has_plugin_folder`](super::platform::Target::has_plugin_folder)).
pub(super) fn plugins_menu(
    ui: &mut egui::Ui,
    registry: Option<&Registry>,
    has_stack: bool,
    plugin_folder: bool,
) -> MenuAction {
    // `None` means an import has the registry — see `ViewerApp::plugins`. The
    // button stays, greyed, rather than vanishing: a toolbar that loses an item
    // for the duration of a long read is a toolbar whose other buttons move
    // under the pointer while it is being read.
    let icon = || RichText::new(super::ICON_PLUGINS).size(super::ICON_SIZE);
    let Some(registry) = registry else {
        ui.add_enabled(false, egui::Button::new(icon()))
            .on_disabled_hover_text("Plugins — busy importing a file");
        return MenuAction::None;
    };
    let mut action = MenuAction::None;
    ui.menu_button(icon(), |ui| {
        let mut list = |ui: &mut egui::Ui, items: &[Item]| {
            for item in items {
                let clicked = match *item {
                    Item::Plugin(i, info) => {
                        entry(ui, info).clicked().then_some(MenuAction::Run(i))
                    }
                    #[cfg(feature = "plugin-roi-overlay")]
                    Item::DocumentTools => {
                        let mut chosen = None;
                        ui.menu_button(item.name(), |ui| {
                            for &(title, action) in fasttiff_builtin_plugins::roi_overlay::COMMANDS
                            {
                                if ui
                                    .add_enabled(has_stack, egui::Button::new(title))
                                    .on_disabled_hover_text("Open an image first")
                                    .clicked()
                                {
                                    chosen = Some(match action {
                                        super::roi_overlay::Action::PointCounter => {
                                            MenuAction::PointCounter
                                        }
                                        action => MenuAction::Regions(action),
                                    });
                                }
                            }
                        });
                        chosen
                    }
                    #[cfg(not(feature = "plugin-roi-overlay"))]
                    Item::DocumentTools => ui
                        .add_enabled(has_stack, egui::Button::new(item.name()))
                        .on_hover_text(
                            "Click on the image to count points, in named groups; export \
                             them as ImageJ ROIs",
                        )
                        .on_disabled_hover_text("Open an image first")
                        .clicked()
                        .then_some(MenuAction::PointCounter),
                };
                if let Some(chosen) = clicked {
                    action = chosen;
                    ui.close();
                }
            }
        };
        for (path, group) in with_app_tools(registry.grouped()) {
            if path.is_empty() {
                list(ui, &group);
            } else {
                ui.menu_button(path, |ui| list(ui, &group));
            }
        }
        // Exporters run by registry index and require a filesystem destination.
        // Their ABI descriptor carries the name and formats, but no menu path.
        if TARGET.asks_for_paths() && !registry.exporters().is_empty() {
            ui.menu_button("Export", |ui| {
                for (index, entry) in registry.exporters().iter().enumerate() {
                    let enabled = has_stack;
                    #[cfg(all(feature = "plugin-oir", not(target_arch = "wasm32")))]
                    let enabled =
                        enabled || entry.info.id == fasttiff_builtin_plugins::OirMetadata::ID;
                    if ui
                        .add_enabled(enabled, egui::Button::new(entry.info.name.as_str()))
                        .on_hover_text(&entry.info.description)
                        .clicked()
                    {
                        action = MenuAction::Export(index);
                        ui.close();
                    }
                }
            });
        }
        // Still said with the app's own tools listed above: they are not
        // plugins, and the menu should not suggest that something is installed.
        if registry.is_empty() {
            ui.separator();
            ui.label(RichText::new("No plugins installed").italics());
        }

        // Importers do not appear as menu entries — they run from opening a
        // file — but a user who installed one needs to see that it is there,
        // otherwise a plugin that silently failed to load looks identical to
        // one that is working and simply has not been triggered.
        if !registry.importers().is_empty() {
            ui.separator();
            ui.menu_button("Importable formats", |ui| {
                for e in registry.importers() {
                    let exts: Vec<String> = e
                        .file_types
                        .iter()
                        .flat_map(|t| t.extensions.iter().map(|x| format!(".{x}")))
                        .collect();
                    ui.label(
                        RichText::new(format!("{}  ({})", e.info.name, exts.join(" ")))
                            .weak()
                            .small(),
                    )
                    .on_hover_text(&e.info.description);
                }
            });
        }

        // Save As lists every exporter, including those without a menu shortcut.
        if !registry.exporters().is_empty() {
            ui.separator();
            ui.menu_button("Exportable formats", |ui| {
                for e in registry.exporters() {
                    let exts: Vec<String> = e
                        .file_types
                        .iter()
                        .flat_map(|t| t.extensions.iter().map(|x| format!(".{x}")))
                        .collect();
                    ui.label(
                        RichText::new(format!("{}  ({})", e.info.name, exts.join(" ")))
                            .weak()
                            .small(),
                    )
                    .on_hover_text(&e.info.description);
                }
            });
        }

        // Desktop-only: there is no folder to open in a browser, and nothing
        // to put in one — the web build runs the built-in plugins and cannot
        // load a shared library. The rest of this menu is identical on both.
        if plugin_folder {
            ui.separator();
            if ui
                .button("Open plugin folder…")
                .on_hover_text("Where to put a plugin so FastTIFF finds it")
                .clicked()
            {
                action = MenuAction::OpenPluginFolder;
                ui.close();
            }
        }

        // A plugin the user installed and cannot find is worse than one that
        // says why it will not run, so problems are shown rather than logged.
        if !registry.problems.is_empty() {
            ui.separator();
            ui.label(RichText::new("Problems").color(egui::Color32::from_rgb(220, 120, 60)));
            for p in &registry.problems {
                ui.label(RichText::new(p).small().weak());
            }
        }
    });
    action
}

fn entry(ui: &mut egui::Ui, info: &PluginInfo) -> egui::Response {
    let r = ui.button(&info.name);
    if info.description.is_empty() {
        r
    } else {
        r.on_hover_text(&info.description)
    }
}

/// What the user did with a dialog this frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum DialogAnswer {
    /// Run with the values as they stand, and close.
    Run,
    /// Close without running.
    Cancel,
    /// One of a panel's buttons, by its key: run with the values as they stand
    /// and that key pressed, and stay open.
    Press(String),
}

/// Draw a plugin's declared dialog. `None` while it is still open and nothing
/// has been asked of it.
///
/// A dialog that declares buttons ([`ParamKind::Action`]) is a panel and is
/// drawn as one — see [`panel`]. `busy` greys a panel's buttons out while
/// something else has the plugins, when a press could only be refused.
pub(super) fn dialog(
    ctx: &egui::Context,
    title: &str,
    decls: &[ParamDecl],
    values: &mut Params,
    busy: bool,
) -> Option<DialogAnswer> {
    if decls.iter().any(|d| matches!(d.kind, ParamKind::Action)) {
        return panel(ctx, title, decls, values, busy);
    }
    form(ctx, title, decls, values, "Run").map(|run| {
        if run {
            DialogAnswer::Run
        } else {
            DialogAnswer::Cancel
        }
    })
}

/// A dialog with buttons of its own: a companion window rather than a form.
///
/// A form asks once and goes; a panel is used — Play, then Stop, then Save —
/// while the user watches what it does. So it is drawn the way the 3D settings
/// are, as a window of its own beside the picture that stays on top of it,
/// rather than as a form centred over the very view it controls. On the
/// desktop that also keeps it out of a recording of the 3D view, which is a
/// capture of the main window.
///
/// No Run and no Cancel: every button is a run, and the window's own close is
/// the way out.
///
/// The controls declared before the first button scroll; from the first button
/// on, everything is drawn in the order declared, below them. So a control
/// that belongs to one button (the size a Save writes at) can be declared
/// just before it and is drawn there.
fn panel(
    ctx: &egui::Context,
    title: &str,
    decls: &[ParamDecl],
    values: &mut Params,
    busy: bool,
) -> Option<DialogAnswer> {
    let first_button = decls
        .iter()
        .position(|d| matches!(d.kind, ParamKind::Action))
        .unwrap_or(decls.len());
    let (controls, buttons) = decls.split_at(first_button);
    let mut answer = None;
    let mut open = true;
    super::dialog::show(
        ctx,
        super::dialog::Dialog {
            id: "plugin-panel",
            title,
            size: egui::vec2(260.0, 320.0),
            // The controls scroll on their own, below, rather than the window
            // scrolling: an egui window that scrolls fills every point of
            // height it is allowed, and a three-control panel would stand the
            // height of the canvas over the view it is animating.
            scroll: false,
            fit_height: false,
            // And fixed, for the same reason: a resizable window keeps a size
            // of its own rather than its content's. In the browser only — a
            // desktop window is resizable whatever this says.
            resizable: false,
            always_on_top: true,
        },
        &mut open,
        |ui| {
            egui::ScrollArea::vertical()
                .max_height(ctx.content_rect().height() * 0.6)
                .auto_shrink([false, true])
                .show(ui, |ui| column(ui, controls, values));
            ui.separator();
            // One under another, as wide as the panel: a narrow window beside
            // the picture, read top to bottom, with every button the same size
            // and easy to hit while the eye is on the view.
            let width = ui.available_width();
            for b in buttons {
                if !matches!(b.kind, ParamKind::Action) {
                    column(ui, std::slice::from_ref(b), values);
                    ui.add_space(4.0);
                    continue;
                }
                let r = ui.add_enabled(
                    !busy,
                    egui::Button::new(&b.label).min_size(egui::vec2(width, 0.0)),
                );
                let r = match &b.help {
                    Some(h) => r.on_hover_text(h),
                    None => r,
                };
                let r = r.on_disabled_hover_text("Busy — another plugin is running");
                if r.clicked() {
                    answer = Some(DialogAnswer::Press(b.key.clone()));
                }
            }
        },
    );
    if !open && answer.is_none() {
        answer = Some(DialogAnswer::Cancel);
    }
    answer
}

/// A panel's controls in one column: each label above its control, rather
/// than beside it as a form's grid has them, so the panel can be narrow enough
/// to stand beside the picture it controls.
fn column(ui: &mut egui::Ui, decls: &[ParamDecl], values: &mut Params) {
    for (i, d) in decls.iter().enumerate() {
        if i > 0 {
            ui.add_space(4.0);
        }
        match &d.kind {
            // Text, not a control: one line, with nothing under it.
            ParamKind::Label => {
                ui.label(&d.label);
            }
            ParamKind::Section => {
                let r = ui.strong(&d.label);
                if let Some(h) = &d.help {
                    r.on_hover_text(h);
                }
                ui.separator();
            }
            // In a vertical layout the label `control` draws first lands above
            // the widget it draws second.
            _ => control(ui, d, values),
        }
    }
}

/// A dialog without buttons of its own: a form with Run and Cancel. Returns
/// `Some(true)` to run, `Some(false)` to cancel, `None` while it is still open.
pub(super) fn form(
    ctx: &egui::Context,
    title: &str,
    decls: &[ParamDecl],
    values: &mut Params,
    accept: &str,
) -> Option<bool> {
    let mut outcome = None;
    let mut open = true;
    egui::Window::new(title)
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .show(ctx, |ui| {
            // The controls scroll; the buttons below do not. A plugin decides
            // how many controls it wants and some want twenty — the
            // deconvolution dialog is the union of what ImageJ's
            // deconvolution plugins ask for — and on a laptop screen a column
            // that long pushes Run off the bottom of the display, where the
            // window being centred and not resizable leaves no way to reach
            // it. Keeping the buttons outside the scrolled region is the
            // whole fix: however long the dialog, it can always be answered.
            egui::ScrollArea::vertical()
                .max_height(ctx.content_rect().height() * 0.7)
                .auto_shrink([false, true])
                .show(ui, |ui| groups(ui, decls, values));
            ui.separator();
            ui.horizontal(|ui| {
                if ui.button(accept).clicked() {
                    outcome = Some(true);
                }
                if ui.button("Cancel").clicked() {
                    outcome = Some(false);
                }
            });
        });
    // Closing the window with its X is a cancel.
    if !open && outcome.is_none() {
        outcome = Some(false);
    }
    outcome
}

/// Draw the declarations, split into groups at each
/// [`ParamKind::Section`].
///
/// A grid per group rather than one grid with headings inside it, for two
/// reasons. A rule drawn inside a two-column grid is as wide as the column it
/// lands in, which is not what a heading rule is for; and the label column of
/// a group about the objective has no reason to line up with the label column
/// of a group about sampling — letting each group size its own columns is
/// what stops one long label in one group from indenting every control in the
/// dialog.
fn groups(ui: &mut egui::Ui, decls: &[ParamDecl], values: &mut Params) {
    let mut group = 0usize;
    let mut rest = decls;
    // Anything before the first section heading is a group of its own, so a
    // plugin that declares no sections draws exactly as it did before.
    while !rest.is_empty() {
        let head = match &rest[0].kind {
            ParamKind::Section => {
                let d = &rest[0];
                rest = &rest[1..];
                Some(d)
            }
            _ => None,
        };
        let end = rest
            .iter()
            .position(|d| matches!(d.kind, ParamKind::Section))
            .unwrap_or(rest.len());
        let (here, after) = rest.split_at(end);
        rest = after;

        if let Some(d) = head {
            if group > 0 {
                ui.add_space(10.0);
            }
            let r = ui.strong(&d.label);
            if let Some(h) = &d.help {
                r.on_hover_text(h);
            }
            ui.separator();
        }
        if !here.is_empty() {
            egui::Grid::new(("plugin_params", group))
                .num_columns(2)
                .spacing([12.0, 6.0])
                .show(ui, |ui| {
                    for d in here {
                        control(ui, d, values);
                        ui.end_row();
                    }
                });
        }
        group += 1;
    }
}

/// One declared control.
fn control(ui: &mut egui::Ui, d: &ParamDecl, values: &mut Params) {
    match &d.kind {
        ParamKind::Label => {
            ui.label(&d.label);
            ui.label("");
        }
        // `groups` takes the section headings out before this is reached, so
        // one arriving here is a declaration list that was rendered some
        // other way. Drawing it as a heading is still the right answer.
        ParamKind::Section => {
            ui.strong(&d.label);
            ui.label("");
        }
        // A panel draws its buttons in a row of their own, below the controls
        // — see `panel` — so none reaches the grid. One that did would be a
        // press with nowhere to go, so it is drawn as the label it carries.
        ParamKind::Action => {
            label(ui, d);
            ui.label("");
        }
        ParamKind::Int { default, min, max } => {
            label(ui, d);
            let mut v = values.int(&d.key, *default);
            // The declared range is a contract, so the widget cannot leave it.
            let (lo, hi) = (*min.min(max), *max.max(min));
            if ui
                .add(egui::Slider::new(&mut v, lo..=hi).clamping(egui::SliderClamping::Always))
                .changed()
            {
                values.set(d.key.clone(), ParamValue::Int(v));
            }
        }
        ParamKind::Float { default, min, max } => {
            label(ui, d);
            let mut v = values.float(&d.key, *default);
            let (lo, hi) = (min.min(*max), max.max(*min));
            // A slider over a range that spans orders of magnitude is not a
            // control. A regularisation weight declared `0.000001..=1` with a
            // default of `0.001` sits a thousandth of the way along a linear
            // track: every useful value is in the first pixel of it, and the
            // rest of the track is values nobody wants. Laid out
            // logarithmically the same declaration gives even resolution over
            // every decade.
            //
            // Decided from the declaration rather than added to it: a plugin
            // asking for a positive quantity spanning a thousandfold has said
            // everything that is needed, and a `logarithmic` flag would have
            // to cross the C ABI — where `FtParamDecl` is frozen — to be
            // worth anything to the plugins that are not compiled in.
            let decades = lo > 0.0 && hi / lo >= 1000.0;
            let slider = egui::Slider::new(&mut v, lo..=hi)
                .clamping(egui::SliderClamping::Always)
                .logarithmic(decades);
            if ui.add(slider).changed() {
                values.set(d.key.clone(), ParamValue::Float(v));
            }
        }
        ParamKind::Bool { default } => {
            label(ui, d);
            let mut v = values.bool(&d.key, *default);
            if ui.checkbox(&mut v, "").changed() {
                values.set(d.key.clone(), ParamValue::Bool(v));
            }
        }
        ParamKind::Radio { default, options } => {
            label(ui, d);
            let sel = values
                .choice(&d.key, *default)
                .min(options.len().saturating_sub(1));
            ui.vertical(|ui| {
                for (i, o) in options.iter().enumerate() {
                    if ui.radio(i == sel, o).clicked() {
                        values.set(d.key.clone(), ParamValue::Choice(i));
                    }
                }
            });
        }
        ParamKind::Choice { default, options } => {
            label(ui, d);
            let mut sel = values
                .choice(&d.key, *default)
                .min(options.len().saturating_sub(1));
            let shown = options.get(sel).cloned().unwrap_or_default();
            // A choice of one is not a choice. It is still shown, because the
            // value says what is about to happen — a projection dialog offering
            // only "T (frames)" is telling you the stack has no Z to flatten —
            // but it is not offered, so it cannot read as a decision the user
            // failed to make.
            ui.add_enabled_ui(options.len() > 1, |ui| {
                egui::ComboBox::from_id_salt(&d.key)
                    .selected_text(shown)
                    .show_ui(ui, |ui| {
                        for (i, o) in options.iter().enumerate() {
                            if ui.selectable_label(i == sel, o).clicked() {
                                sel = i;
                                values.set(d.key.clone(), ParamValue::Choice(i));
                            }
                        }
                    });
            });
        }
        ParamKind::Text { default } => {
            label(ui, d);
            let mut v = values.text(&d.key, default).to_string();
            if ui.text_edit_singleline(&mut v).changed() {
                values.set(d.key.clone(), ParamValue::Text(v));
            }
        }
        // The browse button is desktop-only, and so is the control's whole
        // point there. A browser has no filesystem path to produce: its picker
        // hands over *bytes*, and a plugin that asked for a path means to open
        // it itself — which it cannot do in a browser either. So the web build
        // shows the field and no button (`Target::asks_for_paths`). A plugin
        // that needs a file is then visibly unusable rather than invisibly
        // broken, and the ones that offer an alternative (deconvolution's
        // built-in Gaussian PSF) still work. An async picker could not answer
        // inside the synchronous `changed()` of a widget anyway.
        ParamKind::Path { default, save } => {
            label(ui, d);
            if TARGET.asks_for_paths() {
                ui.horizontal(|ui| {
                    path_field(ui, d, values, default);
                    if ui.button("…").clicked() {
                        let purpose = if *save { Purpose::Save } else { Purpose::Open };
                        if let Some(p) = Current::ask_path(purpose, None, None, &[]) {
                            values.set(d.key.clone(), ParamValue::Path(p.display().to_string()));
                        }
                    }
                });
            } else {
                path_field(ui, d, values, default);
            }
        }
    }
}

/// A path parameter's text field.
fn path_field(ui: &mut egui::Ui, d: &ParamDecl, values: &mut Params, default: &str) {
    let mut v = values.text(&d.key, default).to_string();
    if ui.text_edit_singleline(&mut v).changed() {
        values.set(d.key.clone(), ParamValue::Path(v));
    }
}

fn label(ui: &mut egui::Ui, d: &ParamDecl) {
    let r = ui.label(&d.label);
    if let Some(h) = &d.help {
        r.on_hover_text(h);
    }
}

#[cfg(test)]
#[path = "plugins_ui_tests.rs"]
mod tests;
