# fasttiff-plugin

Write a FastTIFF plugin as an ordinary Rust type. This crate generates the
`extern "C"` boundary so you never have to look at it.

```toml
[lib]
crate-type = ["cdylib"]

[dependencies]
fasttiff-plugin = "0.26"
```

```rust
use fasttiff_plugin::api::*;

#[derive(Default)]
struct Invert;

impl Plugin for Invert {
    fn info(&self) -> PluginInfo {
        PluginInfo::new("com.example.invert", "Invert").menu_path("Filters")
    }

    fn run(&mut self, host: &mut dyn HostContext, _p: &Params)
        -> Result<Outcome, PluginError>
    {
        let info = host.image();
        let mut buf = Vec::new();
        host.read_plane_f32(Plane::new(0, 0, host.view().frame_index), &mut buf)?;

        let hi = buf.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let out: Vec<f32> = buf.iter().map(|&v| hi - v).collect();

        Ok(Outcome::NewDocument(Box::new(ImageResult {
            width: info.width,
            height: info.height,
            channels: 1, slices: 1, frames: 1,
            pixel_type: PixelType::F32,
            planes: vec![PlaneData::F32(out)],
            channel_colors: Vec::new(),
            name: format!("{}-inverted", host.stack_info().name),
        })))
    }
}

fasttiff_plugin::export_plugin! { plugins: [Invert] }
```

`cargo build --release`, then drop the resulting `.dll` / `.so` / `.dylib` into
the folder that **Plugins ▸ Open plugin folder…** opens. Restart FastTIFF and it
is in the menu.

A worked example with a filter, an importer, an exporter and a dialog lives in
[`plugins/example`](../plugins/example/src/lib.rs).

## The three kinds of plugin

**`Plugin`** runs against the stack that is open. It gets a `HostContext` —
the image's shape in file coordinates, the viewer's current display state, and
a pull-based plane reader — and returns an `Outcome`: a new document, a file to
write, a chart, an animation of the 3D view, a message, or nothing. A dialog
that declares buttons (`ParamKind::Action`) is a panel that stays open, each
press a run of its own with that button's key set — `params.pressed("play")`.

**`Importer`** reads a file format FastTIFF does not know. It declares the
extensions it handles, which the host adds to the Open dialog and to
drag-and-drop *before your code has ever run*; when such a file is opened, your
importer is called and what it returns becomes an ordinary FastTIFF document.
It is the one plugin type that runs with nothing open, which is why it takes a
path rather than a `HostContext`.

**`Exporter`** writes a file format FastTIFF does not. The formats it declares
become rows in the Save-as dialog, and the extension the user ends up with picks
which exporter runs — a file that does not exist yet cannot be probed, so unlike
opening, the content has no say. It is handed a path and reads the open stack
back through a `HostContext`, so nothing returns but success or a reason.

It is not for saving a stack faithfully — the host does that itself, in TIFF,
and a format that cannot hold a 4D 16-bit hyperstack has no business pretending
to. An exporter is for handing the data to something else: a figure, a movie, a
colleague's software. Losing the axes is usually the point.

## Your plugin runs on a worker thread

You do not have to do anything about that. There is no async trait, no status
to poll and no second entry point — a plugin is the same synchronous function
it always was, and the host runs it off the interface thread.

The one thing worth doing is calling `host.progress(fraction)` as the work goes:

```rust
if !host.progress(done as f32 / total as f32) {
    return Ok(Outcome::Cancelled);
}
```

That gives the window a progress bar with your numbers on it, and its return
value is how the user's Stop button reaches you. Skip it and the window shows an
animated bar with your plugin's name instead, which for anything short is the
right answer. Call it often enough that stopping feels immediate — the flag is
only read when you ask.

All three can declare a dialog by returning `ParamDecl`s. You describe the controls;
the host draws them, clamps the values to the ranges you gave, and hands back a
`Params`. There is no UI toolkit in your dependency tree and no way for a plugin
to draw something the host did not expect.

## Reading pixels

```rust
let info = host.image();          // width, height, channels, slices, frames
for z in 0..info.slices {
    host.read_plane_f32(Plane::new(c, z, t), &mut buf)?;   // sized to plane_len()
    if !host.progress(z as f32 / info.slices as f32) {
        return Ok(Outcome::Cancelled);                     // the user pressed stop
    }
}
```

One plane at a time, into a buffer you own. A 4 GB stack cannot be handed across
a plugin boundary, and lending you a slice of the host's memory map would stop
being sound the moment your library was compiled by a different toolchain.

The host decodes straight into that buffer: no plane is staged on its side and
copied across, and nothing the buffer held is read, so reusing one `Vec` from
plane to plane costs no clearing. `read_plane_f32` resizes it only when it is
not a plane long, so it is allocated and zeroed once per run. When the buffer is
already the right length — a slice of a larger one, say — `read_plane_f32_into`
takes the slice itself, exactly `plane_len()` long; any other length is an error
with nothing written.

`read_plane_f32` gives the file's own values, untouched — that is the one to
process with. `read_plane_u16` gives what the viewer displays: 8-bit widened,
signed offset into unsigned, and a plane drawn as floats — `F32`, `U32`,
`I32` or `F64`: 32- and 64-bit samples, and half floats — rescaled through
the contrast window.

A plugin that keeps samples as they are rather than computing with them — a
crop, a subset of the slices, a split into channels — reads the plane in the
stack's own type, `info.pixel_type`, and pushes it on unchanged:

```rust
let mut buf = NativeBuf::new();                       // kept for the run
let plane = host.read_plane_native_buf(Plane::new(c, z, t), &mut buf)?;
out.push(host, plane)?;    // a result declared with info.pixel_type
```

The values are the ones `read_plane_f32` gives, held in the type itself, so
nothing is rounded and each sample is moved once in and once out at its own
width, where reading float and narrowing back moves it three times. Signed
samples come in the unsigned lane of their width as their bits — `I16` in
`U16`, `I32` in `U32` — as a result's planes carry them. FastTIFF reports a
stack in the type that holds its values: 4- and 8-bit unsigned as `U8` (4-bit palette
indices one to a byte), signed 8-bit as `I16`, which holds every such value,
16-bit integers as `U16` or `I16`, 32-bit integers as `U32` or `I32`, 32-bit
floats as `F32` and doubles as `F64`. 64-bit integers are `F64` too, exact to
2^53. 16-bit (half) floats are `F32`, which holds every one exactly. A plugin
built against a minor before 10, which does not know `U32`, `I32` or `F64`,
is told `F32` for those stacks, as before, and reads them as `f32`; a result
may be declared in any of them, and FastTIFF writes it as it is.

A plugin that computes in the sample type itself — a maximum taken in `u16`,
an inversion of `i32` — reads each plane into a `Vec` of the lane that type
travels in (`Lane`: `u8`, `u16`, `u32`, `f32` or `f64`) instead:

```rust
let mut buf: Vec<u16> = Vec::new();                   // kept for the run
host.read_plane_native_vec(Plane::new(c, z, t), &mut buf)?;  // a U16 or I16 stack
out.push(host, PlaneRef::U16(&buf))?;
```

Match on `info.pixel_type` once and run a loop generic over `T: Lane` in each
arm, pushing with `T::plane_ref(&buf)`; the example's `Invert` is written so.
A `Vec` of another lane than the stack's type is refused before it is grown.
A stack whose later frames are stored in another format than frame 0's is
read in frame 0's type, each value rounded and clamped into it, and FastTIFF
notes in the run's log when that changed one.

`f32` holds integers exactly only up to 2^24, so a 32-bit integer stack's
`read_plane_f32` rounds 16 777 217 to 16 777 216. `read_plane_f64` gives the
same values without that rounding, exact for every integer of 32 bits or fewer
and every double:

```rust
let mut exact: Vec<f64> = Vec::new();
host.read_plane_f64(Plane::new(c, z, t), &mut exact)?;
```

A plugin measuring a region reads just the region's box rather than the
plane: the tight box of the pixels the region covers, `(x, y, width, height)`,
row by row.

```rust
let spans = roi.spans(info.width, info.height);   // the pixels it covers
if let Some(b) = spans.bounds() {                  // none: off the image
    host.read_region_f64(Plane::new(c, z, t), b, &mut buf)?;  // just the box
    let mut stats = RegionStats::<f64>::new();
    stats.add_box(&buf, b, &spans);
}
```

FastTIFF decodes only the strips or tiles under the box, so tracing a small
region through a thousand large planes costs about the region a thousand
times, not the planes. A stripped file decodes its strips' full rows, so there
the cost follows the box's height; a tiled one's follows its area.
`read_region_f32` and `read_region_native_vec` read the box as `read_plane_f32`
and `read_plane_native_vec` read a plane, and the values are the same at every
pixel. A box with no pixel, or reaching past the plane, is `OutOfRange`.

Plane coordinates are **file** coordinates. `info.channels` is what the file
has, not what the viewer is compositing — the renderer only has six texture
slots, so a 12-channel stack shows six, and a plugin that could only reach those
six would be useless on exactly the data that most needs processing.

## Reading the file's scale

```rust
let info = host.stack_info();
let microns_per_px = info.spacing.x;          // Option<f64> — None means the
let seconds_per_frame = info.frame_interval_s; //   file did not say
let value = match info.calibration {
    Some((c0, c1)) => c0 + c1 * raw as f64,   // the file's own units
    None => raw as f64,
};
```

Every one of these is an `Option`, and that is load-bearing: a plugin that
cannot tell "the file states 0" from "the file states nothing" will silently
report measurements in the wrong units. `unit` names what the spacing is in
(`"micron"`, usually); `channel_names` and `description` carry what the file
said about itself.

## What the host guarantees

For the whole of one run:

* `image()` and `view()` do not change. The user can drag a contrast slider
  while you work; you will not see it, so a long run cannot produce a result
  computed from two different states.
* A plane that was in range stays in range.
* Every `read_*` either writes every sample of a buffer exactly `plane_len()`
  long or returns `Err` — never a short read — and never reads what the buffer
  held.
* A plane whose header claims more samples than the file holds is refused
  before a `Vec` read grows a buffer for it (`check_plane`).

And for every call: **your plugin is treated exactly as a built-in one is.**
FastTIFF registers its own plugins through this same crate and this same C
boundary, in its own process, so there is no second set of rules to learn and
nothing a built-in can see or return that you cannot. Your plugin gets the
channels' colour tables in `view().luts`, the file's calibration and channel
names in `stack_info()`, and the selection and pending dialog values; it can
return pixels, channel colours and names, metadata, a plot, a table, an
animation of the 3D view, or a message. A
panic, a result that does not validate, or a dialog that cannot be built is
reported with your plugin's name on it — for a built-in, the same way.

## What you must not assume

* **Nothing you allocate crosses the boundary.** The host copies every string,
  descriptor and plane during the call that supplies it. Your allocator and the
  host's never meet, so linking against a different `malloc` is fine.
* **Your panics are yours to contain.** `export_plugin!` wraps every entry point
  in `catch_unwind` for you — this is not optional politeness. Since Rust 1.81
  an `extern "C"` function aborts the process on unwind, so a panic escaping
  your entry point would kill FastTIFF from inside your library, before any host
  code could react. The generated guard is what turns it into an error message
  with your plugin's name on it.
* **The vtable is stateless.** An instance of your type is built per call and
  dropped inside it, which is why `Default` is required. Keep state in your own
  statics if you need it, where your own allocator owns it. The built-ins live
  by the same rule.
* **Calls are not serialised for you across plugins.** One plugin is called
  from one thread at a time, but two different plugins — two in your library
  included — may run at once. Your statics must be `Sync`, as Rust already
  insists they are.
* **The library is never unloaded.** Reinstalling a plugin needs a restart.

## Versions

`fasttiff-plugin-abi` is the frozen binary contract; this crate is the
convenience layer that generates it. Only the ABI crate's layout is permanent —
this crate compiles *into* your plugin and may change freely between releases.

The ABI's major version is part of the exported symbol name
(`ft_plugin_v1_query`), so a host of a different major version simply does not
find your plugin and says so, rather than the two sides disagreeing about a
struct layout halfway through a call. Within a major version, every struct
carries its own size and fields are only ever appended, so an older plugin runs
on a newer host and a newer plugin runs on an older one — each side reads only
the fields both agree exist.

The current minor is **1.12**, which carries tables of results.
`FtSink::begin_table` declares one, `push_column_f64`, `push_column_i64` and
`push_column_str` hand it over a whole column a call (a name, a unit and the
column's values, which the host copies), `end_table` closes it, and
`FtOutcomeKind::Table` asks the host to show it: behind
`Outcome::Table(Table)`. FastTIFF shows it in a window of its own, a row per
line, and saves it as CSV, exactly `Table::write_csv`. On an older host this
crate refuses the run with a message saying the host is too old to show a
table; everything else the plugin does still works there.

Minor 1.11 added a selection's vertices and reads of part of a plane. A
region record may be a polygon, a polyline or points,
with its line width and vertex count appended to `FtRoi` and the vertices
behind `FtHost::selection_vertices`, so a plugin built on this crate gets the
shapes the user drew. An ellipse reaching above or left of the image, which
the record's unsigned corner cannot hold, comes as itself too, its two
vertices the corners of its box. FastTIFF sends these only to a plugin
registered at 1.11 or later; one built before is sent each as the tight box
of the pixels it covers, a rectangle, as it always was. `read_region_native`,
`read_region_f32` and `read_region_f64`, at the end of `FtHost`, read a box
of a plane, the host decoding only the strips or tiles under it, behind
`HostContext::read_region_native`, `read_region_f32_into` and
`read_region_f64_into`; on an older host this crate reads the whole plane,
into a buffer it keeps for the run, and copies the box out.

Minor 1.10 added 32-bit integer and double samples:
`FtPixelType` `U32`, `I32` and `F64` for results and stacks, and two calls at
the end of `FtHost`. `read_plane_f64` reads a plane in the file's units
without `f32`'s rounding, behind `HostContext::read_plane_f64_into` and
`read_plane_f64`; on an older host this crate reads `f32` and widens it, which
is all such a host can give. `check_plane` asks whether a plane can be read
before a buffer is allocated for it, behind `HostContext::check_plane`; an
older host cannot tell, and the read itself refuses. An older host refuses a
result declared in one of the new types, naming it. FastTIFF reports a stack
in the new types only to a plugin registered at 1.10 or later; one built
before is told `F32`, as it always was, and its native read is `f32`. A
plugin of 1.10 that computes in `f32` should declare its result `F32` for
such a stack: `f32` has rounded what an `I32` would promise.

Minor 1.9 added `FtHost::read_plane_native`: a plane
in the stack's own sample type, behind `HostContext::read_plane_native` and
`read_plane_native_buf` (see [Reading pixels](#reading-pixels)). On an older
host this crate reads the plane as `f32` and narrows it to the type, which
gives the same values, so a plugin calls it the same way on every host.

Minor 1.8 added the option to open a rendered animation in a new viewer
window at full detail or at the resolution of the 3D view.

Minor 1.7 added results of several documents: `Outcome::NewDocuments`, each ended
with `ImageStream::finish_document`, with its own colour tables through
`HostContext::set_result_luts`; an older host refuses such a run.

Minor 1.6 added `Outcome::SelectRegion`: return it
with a prompt and the host has the user drag a rectangle and press Enter, then
runs the plugin again with the rectangle as its `selection()`. An older host
refuses it as an outcome it does not know. Also `ParamKind::Radio`, a choice
drawn as radio buttons (an older host draws a label instead), and
`Animation::resolution`, the size a saved movie is rendered at
(`MovieResolution::Max` or `Window`; an older host refuses a `Window` save).
Use `StackInfo::stem()` (the file name without its extension) to name a
result.

Minor 1.5 added animations of the 3D view
(`Outcome::Animate`, `Outcome::StopAnimation`, `HostContext::animating`) and
dialog buttons (`ParamKind::Action`). On an older host an animation is refused
with a message naming the version it needs, a Stop has nothing to stop, and a
button is drawn as a label saying it needs a newer FastTIFF; everything else
works. Minor 1.4 added the colour tables (`view().luts`) and a result's channel
names, which an older host simply does not send.

### What changed for plugin authors

What changed in the code a plugin, or a host written for one, is made of,
newest first. The minor above says what a host can do; this says what to
change in yours. The first entry is `fasttiff-plugin-api` 1.10, the second
1.9, the third 1.8, the fourth 1.7, the last two 1.6 (`API_VERSION_MINOR`).

* **Tables of results (ABI minor 12).** `Outcome` gains `Table(Table)`, so a
  `match` on it needs an arm for it. Return one for a table of results — a
  measurement's row per region and plane, a count per group — and the host
  shows it in a window of its own and saves it as CSV: what `write_csv`
  writes, so a test of a plugin can compare against that. Every column must
  be as long as the first: a ragged table is refused, with the column named,
  before it crosses (`Table::validate`). A table crosses the C table a column
  a call, so one of a hundred thousand rows is a handful of calls:
  `FtSink` gains `begin_table`, `push_column_f64`, `push_column_i64`,
  `push_column_str` and `end_table`, and `FtOutcomeKind` the value `Table`
  (10). A host copies each column before the call returns, and refuses a
  column of another length than the first, one pushed outside
  `begin_table`/`end_table`, a second table in a run, and a table of more
  than 4096 columns, 2^25 cells or 256 MiB of text, naming the limit. On a
  host older than 1.12 the run fails with a message saying the host is too
  old to show a table. `table::CsvF64` writes a number as the CSV does, for
  a host or a test that shows one.

* **Vertex selections across the C table, and reads of part of a plane (ABI
  minor 11).** A plugin built on this crate is now handed a polygon, a
  polyline or points as itself, every vertex and a polyline's width, where it
  was handed the tight box of the pixels the region covered: a measurement
  over `spans` now counts the pixels the user drew around, and a plugin that
  read every region as a rectangle sees the other shapes (`Roi::bounding_rect`
  is its box). An ellipse reaching above or left of the image is handed over
  as that ellipse, where it was the rectangle around the pixels it covers. `HostContext` gains `read_region_f32_into`,
  `read_region_f64_into` and `read_region_native`, which read a box
  `(x, y, width, height)` of a plane row by row, and `HostContextExt` their
  `Vec` forms `read_region_f32`, `read_region_f64` and
  `read_region_native_vec`, which size the buffer to the box. They are
  provided from the whole-plane reads, so an implementor of `HostContext`
  has them already — a plane per call, fine for a test host — and one reading
  a file overrides them to decode just the box, as FastTIFF's does. A box
  with no pixel or reaching past the plane is `OutOfRange` with nothing
  written; `ImageInfo::region_len`, `ImageInfo::fits_region` and
  `NativeMut::fits_region` check one — a host's override checks with
  `fits_region` before it writes, as the provided ones do — and
  `ImageInfo::copy_region` cuts one out of a plane already held whole.
  Across the C table, `FtRoi` gains `line_width` and `vertex_count` (32
  bytes, from 24) and the shapes `FT_SHAPE_POLYGON`, `FT_SHAPE_POLYLINE` and
  `FT_SHAPE_POINTS`, and `FtHost` gains `selection_vertices`,
  `read_region_native`, `read_region_f32` and `read_region_f64`, each buffer
  under `read_plane_f32`'s rules with the box's samples for the plane's.

* **Selections with vertices; row spans, region statistics and tables (no
  ABI change).**
  `Shape` gains `Polygon`, `Polyline { width }` and `Points`, so a `match` on
  it needs arms for them, or a `_` arm that uses `Roi::bounding_rect`. `Roi`
  carries the vertices, as pixel corners shared behind an `Arc`, and is no
  longer `Copy`: clone it where it was copied. Its fields are private. Build
  one with `Roi::rect`, `ellipse`, `polygon`, `polyline`, `points` or
  `from_corners`, each `None` for what is not a shape (a box of no extent, a
  polygon of fewer than three vertices), and read it with `shape()`,
  `bounds()` and `vertices()`. A region can still cover no pixel, off the
  image or as a polygon too thin to hold a pixel centre, so expect empty
  spans. `bounds()` is in `i32` pixel corners, so a region may reach above or
  left of the image, and around a polyline it leaves room for the stroke:
  crop to or read `spans(w, h).bounds()`, the tight box.
  `with_shape(Shape::Ellipse)` is now `inscribed_ellipse()`. Which pixels a
  region covers is ImageJ's rule: a pixel is inside when its centre is,
  polygons fill even-odd, a point covers its own pixel, and a polyline covers
  its stroke, `width` pixels wide (ImageJ's polyline *Line to Area*; a vertex
  repeating the one before it is dropped, where ImageJ loses a cap or a bevel
  there). `Roi::spans(w, h)` answers it as a `RowSpans` of per-row runs, and
  `indices` reads the same spans. `contains` is for one pixel: a loop asks
  `spans` once. Lay a region on the whole image and offset its spans to read
  part of it; never move the region, because a polyline moved by whole pixels
  can cover slightly different pixels, as in ImageJ. `pixel_count()` and
  `pixels()` are now `spans(w, h).pixel_count()` and `spans(w, h).spans()`.
  `RegionStats` measures the samples under the spans in any sample type, with
  exact sums for every integer type and an exact spread up to 32 bits: a
  `u32` mean near 2^31 is right to the last bit, where reading through `f32`
  is off by up to 128. `add_box` measures from a region read of any box
  holding the spans. Its `Summary` is ImageJ's *Measure* (`Area`, `Mean`,
  `StdDev`, `Min`, `Max`, `X`, `Y`, `IntDen`, `RawIntDen`), calibrated by
  `Calibration::of(stack_info)`; `RawIntDen` is the raw sum on every image,
  where ImageJ gives a calibrated 16-bit image's calibrated sum. A `Table` of
  named, typed columns writes RFC 4180 CSV whose numbers read back to the
  same bits. Nothing changed
  across the C table: FastTIFF hands a plugin built against it a polygon, a
  polyline or points as the tight box of the pixels it covers on the image, a
  rectangle, as it still hands one registered before ABI minor 11, which
  carries the vertices. A region with no pixel on the image still crosses, as
  a 1x1 box just past the image's bottom-right corner, so the plugin's regions
  keep the host's numbering.
* **32-bit integer and double samples (ABI minor 10).** `PixelType` gains
  `U32`, `I32` and `F64`, and `PlaneData`, `PlaneRef`, `NativeMut` and
  `NativeBuf` gain the `U32` and `F64` lanes they travel in, an `I32`'s
  samples as their bits in `U32` (`v as u32`) as an `I16`'s are in `U16`. A
  `match` over any of them needs the new arms. `NativeMut::narrow_from_f64`
  stores doubles in any lane, exact for every 32-bit integer: rounded half
  away from zero, clamped, `NaN` to the bottom of the range. `HostContext`
  gains `read_plane_f64_into` (and `HostContextExt` the `Vec` form
  `read_plane_f64`): provided as the `f32` read widened, which is lossy past
  2^24 — right for a test host whose planes are `f32` — and overridden by a
  host holding wider samples, as FastTIFF's is. The provided
  `read_plane_native` fills the wide lanes from it. `HostContext::plane_len`
  is renamed `check_plane`, and is now asked across the C table too
  (`FtHost::check_plane`), so a damaged file's plane is refused before a
  plugin across it allocates for it. Its provided body now refuses a plane
  outside `image()` as `OutOfRange`, where it answered the plane's length
  for any plane. Pushing a plane misaligned for its type is refused.
* **Planes in the stack's own type (ABI minor 9).** `HostContext` gains
  `read_plane_native`, which writes a plane in the stack's `pixel_type` into
  a `NativeMut` — the `U8`, `U16` or `F32` lane, an `I16` stack's samples as
  their bits in `U16` — and `HostContextExt` gains `read_plane_native_buf`,
  which reads into a `NativeBuf` kept for the run and lends the plane back to
  push. An implementor of `HostContext` has it provided, as the `f32` read
  narrowed by `NativeMut::narrow_from` — which makes a plane of `f32` on
  every call, fine for a test host — and overrides it to write the samples
  straight in. FastTIFF now reports signed 8-bit stacks as `I16`, where they
  were `U8`, which has no room for their negatives — a tool keeping the
  stack's type clamped them to 0 — and 4-bit palette stacks as `U8` indices,
  where they were `U16`. A result kept in the stack's type is `I16` or `U8`
  accordingly, and so is the range a tool computes within: Invert on a 4-bit
  stack now inverts about 0..255, where it inverted about 0..65535, and on a
  signed 8-bit one about the `i16` range, giving `-1 - v`. Across the C
  table, `FtHost::read_plane_native` takes the buffer's capacity in bytes,
  and the buffer's rules are those of `read_plane_f32`, aligned for the
  stack's type.
* **`HostContext`'s plane reads take a slice.** What an implementor of
  `HostContext` provides — a test host, an embedding — is now
  `read_plane_u16_into` and `read_plane_f32_into`, over `&mut [T]` exactly
  `image().plane_len()` long: every sample written, or `Err` with a
  wrong-length slice untouched. The `Vec` forms a plugin calls,
  `read_plane_f32(plane, &mut buf)` and `read_plane_u16`, moved to
  `HostContextExt`; `use fasttiff_plugin::api::*` brings it in, a narrower
  import names it. They resize the buffer only when its length differs, to
  what the host's `plane_len(plane)` answers (a provided method, `check_plane`
  since 1.7: a Rust host that can tell a damaged file's plane is unreadable
  refuses it there, before the buffer grows), and the host decodes
  straight into it, where it used to decode into a buffer of its own and copy
  across, after the plugin's side had zeroed yours. A plugin written against
  the C table directly must pass a buffer aligned for its sample type and
  initialised (`FtHost::read_plane_f32` says why); a null, misaligned or short
  one is `BadArgument` with nothing written.

### Changing the boundary itself

This is for work on the boundary rather than on a plugin: `fasttiff-plugin-abi`,
this crate's `src/marshal.rs` and `src/host.rs`, and the host's side in
`fast-tiff-viewer/src/plugins/library.rs`. Each side copies only as many bytes
of a table as the other declared, and a slip there, such as copying a whole
table out of an older host's smaller one, passes every ordinary test, reading
whatever lies next to the table. Miri fails it. CI runs the tests of all three
under Miri; run them before pushing such a change (nightly with its `miri` and
`rust-src` components):

```sh
scripts/ci-local.sh plugin-abi-miri
```

A test of this kind allocates the table to exactly its declared size, as
`Exactly` in `src/marshal_tests.rs` does: a larger allocation hides the
over-read from Miri as well.

## Where plugins live

There is no single folder — `plugins/` beside the executable is the Windows
habit and the wrong answer on macOS (writing into a signed bundle breaks the
signature) and Linux (a packaged binary lands in `/usr/bin`). FastTIFF searches,
in order:

| | for |
|---|---|
| `$FASTTIFF_PLUGIN_PATH` | development, CI, a lab pointing every workstation at one shared folder |
| the user's data directory | the only place a normal user can always write, and it survives reinstalling |
| beside the executable | portable installs — the unzipped folder on a USB stick that instrument PCs run from |
| the system directory | what a `.deb`/`.rpm` writes to, shared by every user |

Earlier entries win, so a user can override an administrator-installed plugin
without needing an administrator. **Plugins ▸ Open plugin folder…** opens the
first writable one.

Native only: there is no `dlopen` in a browser, so the wasm build has no plugin
interface at all rather than a disabled one.

## Compiled into a host instead

A set of plugins can also be built into an application rather than loaded
from a library — FastTIFF's own built-ins are, from the
`fasttiff-builtin-plugins` crate. Such a set has no query function for a host
to look up, so it says what it has to a `Registrar` the host hands it, one type
at a time, the same lists `export_plugin!` takes:

```rust,ignore
pub fn register(reg: &mut impl fasttiff_plugin::Registrar) {
    reg.plugin::<Invert>();
    reg.exporter::<Csv>();
}
```

FastTIFF's registry installs each through the same C boundary a library's
plugins cross, so a plugin written once runs the same either way.

## Licence

MPL-2.0, deliberately — the same as `fasttiff-plugin-api` and
`fasttiff-plugin-abi`. The FastTIFF application is GPL-3.0-only; an SDK under
that licence would set the terms of every plugin written against it, which is
not a decision this project gets to make for you.
