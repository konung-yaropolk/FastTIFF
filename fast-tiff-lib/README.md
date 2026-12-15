# fast-tiff-lib

[![Crates.io](https://img.shields.io/crates/v/fast-tiff-lib?color=green)](https://crates.io/crates/fast-tiff-lib)
[![Downloads](https://img.shields.io/crates/d/fast-tiff-lib)](https://crates.io/crates/fast-tiff-lib)
[![License](https://img.shields.io/badge/License-MPL--2.0-green)](https://github.com/konung-yaropolk/FastTIFF/blob/main/fast-tiff-lib/LICENSE)
[![Tests](https://img.shields.io/github/actions/workflow/status/konung-yaropolk/FastTIFF/ci.yml?branch=main&label=tests)](https://github.com/konung-yaropolk/FastTIFF/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/docsrs/fast-tiff-lib?label=docs.rs)](https://docs.rs/fast-tiff-lib)

A lazy, memory-mapped reader — and a streaming writer — for multi-frame
scientific TIFF files: IFD-chain indexing, ImageJ + OME-TIFF metadata parsing,
and per-frame strip decoding, with a zero-copy fast path for the common
uncompressed case. It also reads from a plain byte buffer, so it works with no
filesystem at all — including on `wasm32-unknown-unknown`. The [writer](#writing) emits exactly that fast-path layout by
default, so files it produces scrub back with no decode work.

It's the decode/parsing engine behind [FastTIFF](https://github.com/konung-yaropolk/FastTIFF),
split out so it can be used on its own. No GUI, no GPU — just file → pixels +
metadata (and back).

Note, the API is unstable yet so updates may include breaking changes.

## What it does

- **Memory-maps** the file and walks the whole IFD chain, treating each IFD as
  one *plane* (one channel at one Z/T position), which is how ImageJ writes
  hyperstacks (`xyczt` order). It's a generic multi-page TIFF walker, not tied
  to any specific writer.
- **Decodes a plane to 16-bit or 32-bit-float samples** on demand (64-bit
  int/float are down-converted to these — see [Supported pixel
  formats](#supported-pixel-formats)). For the common case — uncompressed,
  native byte order, stored as one run (a single strip, or strips back to
  back as libtiff writes them) — decoding a 16-bit frame is a **zero-copy
  reinterpret** of the mapped bytes (no allocation, no decode pass).
- **Parses display metadata** from several dialects into one normalized
  `StackMeta`, picking the dialect by inspecting `ImageDescription` (tag 270):
  **ImageJ** (`key=value` + the binary `IJMetadata` LUT block) and **OME-TIFF**
  (OME-XML). Either way you get channel/slice/frame counts, display mode,
  per-channel LUTs + contrast ranges, calibration, `fps`, Z `spacing`, and x/y
  pixel size — enough to reconstruct the physical voxel scale. `meta.source_format`
  says which dialect a file used; new dialects slot in without changing consumers.
- **Writes multi-frame stacks** streamingly (append a frame at a time, nothing
  buffered but the current frame): 8/16/32/64-bit integer or 16/32/64-bit float,
  grayscale or RGB (chunky or planar), None/LZW/PackBits/Deflate/ZSTD
  compression with optional predictor, and structured metadata in the ImageJ or
  OME dialect from one neutral builder — see [Writing](#writing).

### Supported pixel formats

- 8-, 16-, 32-, and 64-bit integer, signed or unsigned, and 16-bit (half), 32-
  and 64-bit IEEE float.
- Compression: none, LZW, PackBits, Deflate/zip, ZSTD (tag 50000, the
  libtiff/GDAL extension). Predictor 2 (horizontal differencing, any integer
  width, 8–64-bit) and Predictor 3 (TechNote 3 floating-point, f16, f32 and
  f64, as libtiff writes for float data) are undone.
- Multi-sample (e.g. RGB) data is split per sample plane in either
  interleaving: chunky (`PlanarConfiguration=1`, samples interleaved per pixel)
  and planar (`PlanarConfiguration=2`, each sample stored as its own whole
  plane — what `tifffile` writes for a `(3|4, H, W)` array and what libtiff
  writes as `PLANARCONFIG_SEPARATE`).

Because the display pipeline (and GPUs) work at ≤32 bits, **64-bit samples are
decoded through the same paths as 32-bit**: a 64-bit float is downcast to `f32`,
and a 64-bit integer is rescaled into the 0..=65535 display window exactly like a
32-bit integer. The full 64-bit values aren't widened past `f32` — more than
enough precision for display/contrast, but not a lossless numeric round-trip for
values beyond `f32`'s range. (The bytes themselves round-trip losslessly through
the *writer*, and a `Stored` read gives them exactly; the down-conversion is
only in the `Display` and `File` reads. With OME metadata the writer stores
64-bit integers as doubles: [the same values, other
bytes](#half-floats-and-64-bit-integers-in-ome-tiff).)

A 16-bit (half) float has no display scale: a `File` or `FileF64` read gives its
value, exactly, and a `Display` read only its stored bits.

### Also handled

- **BigTIFF** (magic 43, 64-bit offsets) reads exactly like classic TIFF —
  `TiffStack::flavor` says which one you got.
- **ColorMap (tag 320) as a display LUT**, in the two situations ImageJ writes
  one — the map becomes the channel's display LUT (`channel_display[0].lut`), the
  pixels decode unchanged, and the color is applied on display:
  - **4-/8-bit palette** images (PhotometricInterpretation=3): the pixel is a
    direct index into the map (`2^BitsPerSample` entries). `FrameInfo::is_palette()`
    flags these (the viewer maps index → entry through an identity contrast
    window); 4-bit indices are unpacked two-per-byte on decode.
  - **grayscale** images (PhotometricInterpretation=1) that ImageJ has colored
    with a Fire/Ice-style LUT: the 256-entry map is applied through the normal
    contrast window (`min=`/`max=`), not as an index.

  This is **sample-format agnostic** — it applies to unsigned, signed, and
  float grayscale alike (8/16/32/64-bit). 16-bit- and 8-bit-scaled ColorMaps are
  both handled.
- **CMYK (`PhotometricInterpretation=5`, "Separated")**, 8- and 16-bit
  unsigned, chunky or planar, under any supported codec.

  Separated files store *ink coverage*, not light: more ink means a darker
  pixel. A read in `CmykRgb8` or `CmykRgb16` units converts the four plates
  into **three** RGB planes using `component = (1 - ink) x (1 - black)`,
  matching Pillow and libtiff. Gate on
  `FrameInfo::is_cmyk()`, which additionally requires `InkSet=1` — the tag is
  usually absent, and 1 is its spec default, but `InkSet=2` means some *other*
  set of inks (hi-fi printing adds orange/green/violet plates) that must not be
  read as C, M, Y, K.

  The conversion runs after the plane gather, so chunky/planar and every codec
  and predictor come out the same. **The other units are unaffected**: a
  `Stored`, `Display` or `File` read still has one plane per sample, so the
  four ink plates remain available unchanged. 32-bit and float Separated
  frames are deliberately excluded — a wide `Display` read auto-ranges each
  plane independently, which would rescale the four plates against four
  different ranges before combining them.

- **ImageJ's contiguous big-stack layout**: ImageJ writes its own >4 GiB
  stacks as a classic TIFF with a *single* IFD, `images=N` in the
  description, and the remaining frames appended as raw contiguous data.
  `open` detects this and expands it into N virtual frames (clamped to what
  the file actually contains), each on the zero-copy fast path.

- **Tiled TIFFs** (`TileWidth`/`TileLength`/`TileOffsets`/`TileByteCounts`),
  chunky or planar, under every codec and predictor. Tiles are stored full size
  and padded at the right and bottom edges, and the predictor runs *inside* each
  tile, both of which are handled — get either wrong and the image decodes
  cleanly with every row after the first tile column shifted.

  Worth preferring for large images. A strip spans the full image width, so
  reading any pixel of one costs the whole width; a tile is bounded on both
  axes. On a 40000 x 12788 mosaic, a 3840 x 2200 window costs **153 ms and
  37 MB** decoded from a tiled file against **824 ms and 264 MB** from the same
  image stored in strips.

### Reading part of a frame

`frame.crop(Crop::Rows(rows))` and `frame.crop(Crop::Region { cols, rows })`
return the frame cropped to the pieces covering a band or a rectangle — a
`Frame` of its own, so every read, codec and predictor applies to it unchanged
and the decode costs what the pieces cost rather than what the file does. It is
arithmetic on the strip table only: nothing is read until the cropped frame is.
Columns only narrow for a tiled frame; a strip cannot be split, so a stripped
frame keeps its full width.

Both snap **outward** to piece boundaries, and the `Coverage` that comes back
with the cropped frame says which rows and columns of the original it really
holds, which is what a caller must index against.

`Crop::Sampled { rows, step }` goes further for a view that is being
*subsampled* anyway: it keeps every `step`th strip and skips the rest, so a
1/8-scale view of a frame decompresses an eighth of it rather than all of it and
discards seven rows in eight. The cropped frame's rows are contiguous even
though their sources were not — the `Coverage`'s `pieces`, `rows_per_piece`
and `decoded_row_of(source_row)` say which source row each decoded row came
from. Stripped frames only; a tiled frame narrows with `Crop::Region` instead,
because stepping over a tile grid would skip columns as well as rows.

### Not supported

Pyramidal / mixed-size stacks (every frame must share frame 0's geometry — this
is enforced with a clear error at `open`). A 64-bit target is assumed: offset
arithmetic uses `usize`.

### Robustness against malformed input

Every input is untrusted, so for **any** bytes at all the only outcomes are `Ok`
or `Err`. Specifically, a malformed or hostile file must never panic, never
abort, and never allocate unboundedly — an oversized `vec![0u8; n]` calls
`abort()`, which no caller can catch, so it would take the host process down.

Header fields are attacker-controlled, and `width × height × samples_per_pixel ×
bytes_per_sample` is easy to inflate, so sizes are constrained on three sides
before anything is allocated:

- **Checked arithmetic.** `FrameInfo::decoded_len` is the single place the frame
  size is computed, and it cannot wrap.
- **Index-time validation.** `open` rejects empty images and any strip that
  falls outside the file, so every `FrameInfo` a caller can reach is already
  sane, and the strip totals below are bounded by the file.
- **Two size bounds at decode.** What the declared strips can structurally
  *cover* (`strips × rows_per_strip × row bytes`), and what they actually
  *supply* — exact for uncompressed data, with codec headroom for compressed.
  Both are needed: `rows_per_strip` is itself file-declared, so the structural
  bound alone is satisfiable by any frame claiming one enormous strip.
- **Fallible allocation.** What survives the bounds is allocated with
  `try_reserve`, so a genuinely large frame on a memory-starved machine returns
  an error instead of aborting.

This is enforced two ways. [`tests/it/malformed_robustness.rs`](tests/it/malformed_robustness.rs)
pins the known cases — truncation at every prefix, single-byte corruption at
every offset, a seeded mutation sweep, hostile metadata, and inflated
geometry — and runs in ordinary CI on every platform. [`fuzz/`](fuzz/) adds
`cargo-fuzz` targets over `from_bytes` and every decoder that explore for new
ones; see [`fuzz/README.md`](fuzz/README.md).

### Compared with other TIFF libraries

How the format coverage lines up against the readers/writers this crate is
[benchmarked](#benchmarks) against — the pure-Rust
[`tiff`](https://crates.io/crates/tiff) crate (image-rs), the C
[TinyTIFF](https://github.com/jkriege2/TinyTIFF), and
[libtiff](http://www.libtiff.org/) (the de-facto reference). `fast-tiff-lib` is a
*specialized* engine for lazily scrubbing scientific hyperstacks, not a
general-purpose TIFF library — the table is meant to show where that focus adds
reach (ImageJ metadata, lazy/zero-copy) and where it deliberately stops
(tiled):

| Feature | `fast-tiff-lib` | `tiff` (Rust) | TinyTIFF (C) | libtiff (C)|
| --- | :---: | :---: | :---: | :---: |
| 8 / 16 / 32-bit integer | ✓ | ✓ | ✓ ¹ | ✓ |
| 64-bit integer | ✓ | ✓ | ✓ ¹ | ✓ |
| Signed integer | ✓ | ✓ | ✗ ¹ | ✓ |
| 32-bit float | ✓ | ✓ | ✗ ¹ | ✓ |
| 64-bit float | ✓ | ✓ | ✗ ¹ | ✓ |
| LZW · PackBits · Deflate | ✓ | ✓ | ✗ | ✓ |
| ZSTD (tag 50000) | ✓ | read only ² | ✗ | ✓ ³ |
| Predictor 2 · 3 (float) | ✓ | ✓ | ✗ | ✓ |
| Chunky RGB (deinterleaved) | ✓ | ✓ | ✓ | ✓ |
| Planar RGB | ✓ | ✗ ⁴ | ✓ | ✓ |
| Tiled | ✗ | ✗ ⁴ | ✗ | ✓ |
| BigTIFF | ✓ | ✓ | ✗ | ✓ |
| ImageJ hyperstack metadata | ✓ | ✗ | ✗ | ✗ ⁵ |
| OME-TIFF metadata (OME-XML) | ✓ | ✗ | ✗ | ✗ ⁵ |
| Memory-mapped, lazy per-frame decode | ✓ | ✗ | ✗ | ✗ ⁶ |
| Zero-copy uncompressed frame | ✓ | ✗ | ✗ | ✗ |
| Streaming (append-a-frame) writer | ✓ | ✗ ⁷ | ✓ | ✓ |

<sub>✓ supported · ✗ not supported. Reflects each library's documented
capabilities at the time of writing; general-purpose libtiff/`tiff` evolve, so
check their current docs.</sub>

1. TinyTIFF reads/writes **uncompressed unsigned-integer** data only (8/16/32/64-bit) — no signed, no float, no compression.
2. `tiff` *decodes* ZSTD behind a cargo feature but does not *encode* it.
3. libtiff's ZSTD codec requires building against libzstd (added in libtiff 4.0.7).
4. `tiff` doesn't handle planar layout; tiled *reading* isn't listed in its README.
5. libtiff hands back the raw `ImageDescription` text but doesn't parse ImageJ/OME hyperstack semantics (channels/slices/LUTs/calibration). This crate reads a minimal but useful OME-XML subset (the `Pixels` core + per-`Channel` name/color); ROIs, instruments, and per-plane records are not modeled.
6. libtiff reads through its strip/tile API into owned buffers; memory-mapping is left to the caller.
7. `tiff`'s encoder writes a whole image per call rather than appending frames one at a time.

## Quick start

```rust
use fast_tiff_lib::units::Display;
use fast_tiff_lib::{DecodeScratch, TiffStack};

let stack = TiffStack::open("movie.tif")?;
println!(
    "{} planes, {}x{}, {}-bit",
    stack.frames.len(),
    stack.frames[0].width,
    stack.frames[0].height,
    stack.frames[0].bits_per_sample,
);

// Decode the first plane to display-ready u16 samples (0..=65535). `out` and
// the scratch are kept across frames, so a stream of frames allocates nothing
// frame-sized and zero-fills nothing.
let (mut out, mut scratch) = (Vec::new(), DecodeScratch::new());
let frame = stack.frame(0)?;
let (pixels, _maps) = frame.read(Display { range: None }, 0, &mut out, &mut scratch)?;
assert_eq!(pixels.len(), (frame.info().width * frame.info().height) as usize);
# Ok::<(), fast_tiff_lib::Error>(())
```

### Errors

All fallible calls return `fast_tiff_lib::Result`. Its `Error` says what went
wrong in words, and `Error::kind()` says what kind of failure it was, which is
what a program should decide on — the words are free to change:

| `ErrorKind` | What happened |
|---|---|
| `NotTiff` | The bytes are not a TIFF at all: no `II`/`MM` byte-order mark, or a magic other than 42 and 43. Another reader may know them. |
| `Malformed` | A damaged TIFF: truncated, pointing outside itself, missing a required tag, contradicting itself, or compressed data that does not decode. |
| `Unsupported` | A TIFF using what this library has no code for: a compression scheme, bit depth, sample format or predictor, or pages of different sizes. |
| `Unavailable` | What it needs is behind a cargo feature this build left out (ZSTD without `codec-zstd`). |
| `TooLarge` | Past the address space, an allocation the system refused, more frames than the index takes. |
| `InvalidInput` | The call asked for what cannot be done: an option out of range, a reader for a depth the frame does not have, text the format cannot hold, a writer used out of turn. |
| `Io` | The operating system failed an open, a read or a write. An open or a create says which file, with the `io::Error` as its `source()`; whichever call met it, `Error::io_error()` hands the `io::Error` back, to tell a full disk from a refused permission by its `io::ErrorKind`. |
| `Internal` | A failure no input should cause — a bug to report. |

```rust
use fast_tiff_lib::{ErrorKind, TiffStack};

match TiffStack::from_bytes(std::fs::read("scan.dat")?) {
    Ok(stack) => println!("{} frames", stack.frames.len()),
    Err(e) if e.kind() == ErrorKind::NotTiff => { /* try another reader */ }
    Err(e) => eprintln!("{e:#}"), // the whole cause chain
}
# Ok::<(), std::io::Error>(())
```

`Error` is a `std::error::Error + Send + Sync + 'static` one pointer wide, so
`?` takes it into `anyhow::Error` or `Box<dyn Error>`; to find the kind again
from there, `downcast_ref::<fast_tiff_lib::Error>()` it out of the chain.
`{:#}` prints the whole chain, joined by `": "`, as anyhow's `{:#}` does.

## Core API

### Opening a stack

Two entry points, both returning the same fully-indexed `TiffStack`:

```rust
// Memory-mapped from a path. Requires the `mmap` feature (on by default).
let stack = TiffStack::open("movie.tif")?;

// From bytes already in memory — no filesystem needed, so this is the way in
// on wasm, or for a stack that arrived over the network.
let bytes: Vec<u8> = std::fs::read("movie.tif")?;
let stack = TiffStack::from_bytes(bytes)?;

// Or from a buffer shared behind an `Arc`, which the stack holds rather than
// copies.
let shared: std::sync::Arc<[u8]> = std::fs::read("movie.tif")?.into();
let stack = TiffStack::from_bytes(std::sync::Arc::clone(&shared))?;
```

They share one parser, so a mapped and an in-memory stack can never disagree.
See [Feature flags](#feature-flags) for the trade-off between them.

`from_bytes` takes anything that converts into a [`Bytes`](#bytes): a
`Vec<u8>`, which the stack then owns, or an `Arc<[u8]>`, which it shares with
whoever else holds one. Neither is copied. A buffer that already lives behind an
`Arc` — egui hands a file dropped on a browser tab over that way — opens with
no whole-file memcpy; a `Vec` is taken as it is, since turning it into an
`Arc<[u8]>` would itself be a copy.

```rust
pub struct TiffStack {
    pub data: Bytes,                // the file's bytes (mapped, owned or shared)
    pub byte_order: ByteOrder,      // Little or Big (the file's endianness)
    pub frames: Vec<FrameInfo>,     // one entry per IFD/plane, in file order
    pub meta: StackMeta,            // normalized display metadata (ImageJ / OME / inferred)
}
```

### `Bytes`

Where the file's bytes live. It derefs to `&[u8]`, and you rarely name the
type: a read reaches the bytes through `stack.frame(i)`.

```rust
pub enum Bytes {
    Mapped(memmap2::Mmap),       // only with the `mmap` feature
    Owned(Vec<u8>),
    Shared(std::sync::Arc<[u8]>),
}
```

It is re-exported at the crate root as `fast_tiff_lib::Bytes`, with
`From<Vec<u8>>` (to `Owned`) and `From<Arc<[u8]>>` (to `Shared`).

The choice does **not** affect decoding — the zero-copy fast path borrows out of
any of them. What differs is when you pay for the bytes: `Mapped` reads pages
lazily on first touch and lets the OS evict them again, so opening a multi-GB
stack is instant and resident memory tracks what you actually looked at.
`Owned` and `Shared` hold the whole file in memory for the stack's lifetime;
`Shared` holds one reference to a buffer the caller may go on using, and the
buffer is freed when the last holder lets go of it.

### `FrameInfo`

Everything needed to locate and decode one plane. Key fields:

```rust
pub struct FrameInfo {
    pub width: u32,
    pub height: u32,
    pub bits_per_sample: u16,
    pub samples_per_pixel: u16,
    pub sample_format: SampleFormat,   // UnsignedInt | SignedInt | Float
    pub compression: Compression,      // None | Lzw | PackBits | Deflate | Other(u16)
    pub predictor: u16,                // 1 = none, 2 = horizontal differencing
    pub photometric: u16,              // 2 = RGB, 3 = palette, 5 = separated (CMYK)
    pub planar_config: u16,            // 1 = chunky, 2 = planar
    pub tile_size: Option<(u32, u32)>, // Some(w, h) for a tiled image; the tile
                                       // table is carried in strip_offsets/
                                       // strip_byte_counts
    pub ink_set: u16,                  // tag 332; 1 = CMYK (the default), 2 = other inks
    pub strip_offsets: Strips,         // derefs to &[u64]
    pub strip_byte_counts: Strips,
    pub rows_per_strip: u32,
}
```

[`Strips`] holds a frame's strip (or tile) offsets. It derefs to `&[u64]`, so
`len()`, indexing, `iter()` and `par_iter()` all read exactly as they did for
the `Vec<u64>` it replaced; only code that *builds* one needs `.into()`. The
reason it exists is that nearly every frame is a single strip, and a `Vec` for
one element is a heap allocation per frame that lives as long as the stack —
two of them. Keeping the single-strip case inline took opening a 100 000-frame
stack from 49 ms to 20 ms.

`frame.is_rgb()` is true for an RGB frame whose samples are color components you
can split out; `frame.is_planar()` says which interleaving they're stored in.
The reads below handle both, so callers rarely need to check.
`frame.is_cmyk()` is true for a Separated frame the CMYK reads can
handle — see the CMYK note above for exactly what that requires.

### Decoding

Every decode goes through one core, reached from `stack.frame(i)`, a `Frame`,
in one of two calls generic over the units the samples come back in:

```rust
// `units` is Display { range } (u16 display scale), File (f32 in the file's
// own units), Stored(order) (the stored bytes, in that byte order), CmykRgb8 or
// CmykRgb16. The sample type of `out` follows from it.
//
// Plane `plane` into `out`, or the source's own bytes when they already are
// the answer (Pixels::Borrowed: an uncompressed plane stored as one run, in
// the units' representation and byte order). `out` is resized only when its
// length differs. The report is the DisplayMaps for Display, () otherwise.
fn read(&self, units, plane, out: &mut Vec<_>, scratch: &mut DecodeScratch) -> Result<(Pixels, Report)>;
// Planes first.. into exact slices, one per plane, from one pass over the
// frame's strips: an RGB frame lands in three buffers from one decompression.
fn read_into(&self, units, first, out: &mut [&mut [_]], scratch: &mut DecodeScratch) -> Result<Report>;
// Also: plane_len, planes, borrows (the zero-copy predicate), borrowed (the
// source's own samples when it holds them, living as long as the source rather
// than as a borrow of `out`, for a caller reading several planes at once), crop
// (Crop::Rows, Region or Sampled, with the Coverage it holds), stored_frame_into
// (the whole frame as the file lays it out) and stored_frame (the same,
// borrowed when the frame is one uncompressed run, at any samples per pixel),
// value_range (32/64-bit min/max) and touch.
```

The `DecodeScratch` is the caller's: it holds what a decode needs between the
file and the destination (a strip's worth of decompressed bytes per thread, or
the whole frame for the few reads that need it first: a wide frame
auto-ranged to `u16`, `value_range` of a tiled frame or one decoded on several
cores, a planar CMYK frame), so one kept across frames makes a warm decode
allocate nothing frame-sized and zero-fill nothing (serially nothing at all; a
read split across cores still makes a few pointer-sized lists). `Ok` means every
element of the destination was written; an `Err` leaves it unspecified. A
plane index past the last is `InvalidInput`.

What each of the units gives:

| units | sample | each element |
|---|---|---|
| `Display { range }` | `u16` | the display scale: 8-bit widened (`v -> (v << 8) \| v`), signed integers offset into ImageJ's unsigned space, 32- and 64-bit (integer or float) rescaled linearly from `range`, or from the plane's own min/max when `None`. `DisplayMap::of(frame, range)` names that mapping, with exact `to_display` / `to_file` conversions, and the read reports the maps it applied. 4-bit palette indices have no display scale and are refused. A 16-bit (half) float frame comes back as its stored bits, as unsigned 16-bit would, under `DisplayMap::Identity`, which then maps the bits and not the values: read those as `File` or `FileF64`. |
| `File` | `f32` | the file's own value, for every depth: an 8-bit 200 is 200.0, a signed 16-bit -1 is -1.0, 4-bit indices are 0.0..=15.0, a 16-bit (half) float its exact value; integers past 2^24 and 64-bit values round to the nearest `f32`. For window/level done elsewhere (on the GPU, say), and for measuring where `f32` holds the values. |
| `FileF64` | `f64` | the file's own value as `File` gives it, but exact for every depth but 64-bit integers past 2^53: a 32-bit integer or a double is its value to the bit. |
| `Native::<T>::new()` | `T` | the samples in their own type, exact, host byte order: `Native::<i32>::new()` reads a signed 32-bit frame as `i32`. `T` must be the frame's own type (`frame.info().sample_type()`), or the read is `InvalidInput`; a run already in host order and aligned for `T` is borrowed from the file. 4-bit indices come as `u8`, one per byte. |
| `Stored(order)` | `u8` | the plane's samples as the file stores them, decompressed with the predictor undone, each sample's bytes in `order` — read as `&[i16]`, `&[u32]`, ... through bytemuck with `ByteOrder::host()`. 4-bit indices one per byte. |
| `CmykRgb8`, `CmykRgb16` | `u8`, `u16` | a CMYK frame (`frame.info().is_cmyk()`; anything else is an error, never a silent misread) converted to **three** planes, red, green and blue, whatever its sample count. 8-bit inks only for `CmykRgb8`; `CmykRgb16` widens 8-bit inks as `Display` does. |

A read of several planes at once (`read_into` with one destination per plane)
decompresses the frame once: for chunky RGB that is about three times cheaper
than three one-plane reads of compressed data, and with Predictor 2 the undo is
fused into the per-plane gather. An uncompressed, predictor-free plane is
converted straight from the mapping into the destination a strip at a time,
with no intermediate buffer; compressed strips decompress straight into their
rows of the destination when nothing but a byte swap or a sign flip separates
the two, and otherwise into a strip-sized buffer that is converted while it is
still in cache.

`Frame::touch()` is a performance hint that touches the frame's mapped pages
so a subsequent decode doesn't stall on page faults — call it from a
read-ahead thread for the *next* frame (first-touch faults are cheap on Linux
but cost real time on Windows).

```rust
// Every frame's plane 0 at once, in parallel across frames, into buffers of
// its own: for consumers that need the whole stack resident in RAM rather than
// scrubbing it lazily (see "Design & prior art"). Any units; a Stored preload
// is for 4- and 8-bit stacks, the half-memory raw-byte loader, and a wider
// stack's exact samples are Native::<T> of its sample_type(). Like every
// preload it gives plane 0, so of an 8-bit RGB stack the red plane: the frame
// interleaved as stored is Frame::stored_frame's. If several frames fail, the
// error is one of theirs, not necessarily the first frame's.
fn preload<U: Units>(&self, units: U) -> Result<Vec<Vec<U::Sample>>>;   // on TiffStack
```

To index a plane in a hyperstack (ImageJ's default `xyczt` order, channel
fastest), the position in `frames` is `frame_index * slices * channels + channel`.

### Parallel decoding (runtime hint)

Decoding can use [rayon](https://crates.io/crates/rayon) to split a frame's
strip decompression and 32-/64-bit per-pixel conversion across cores. It's controlled by a
**process-wide hint**, switchable at any time:

```rust
fast_tiff_lib::set_parallel_decode(true);  // split large decodes across cores
fast_tiff_lib::set_parallel_decode(false); // serial (default)
```

The same hint governs the [writer](#writing)'s per-strip compression, so one
switch controls all CPU-heavy pixel work in both directions.

This is a **performance hint only** — decoded pixels are identical either way.
Parallel decode spreads load across cores but uses *more total CPU* (fork-join
overhead), so it's only a win when a single core can't keep up (e.g. real-time
playback of a large compressed stack dropping frames). It's **off by default**,
and a small frame-size floor means tiny frames always decode serially regardless.
The host application is expected to flip it on only when needed.

### One memory budget for several caches (`budget`)

A program that keeps decoded data in more than one cache can give them one
total between them: `budget::MemoryBudget::new(total)`, and an `Account` per
cache from `register(name, share)`. The cache charges and releases what it
holds and evicts while `over_budget()` says so; where the shares come to more
than the total, each is cut in proportion. It is bookkeeping only, in `u64`
throughout (a total past 4 GiB is exact on wasm32): nothing is allocated,
measured or called back.

## Writing

The write side is a streaming stack writer in the spirit of
[TinyTIFF](https://github.com/jkriege2/TinyTIFF): fix the frame layout up
front, append frames one at a time, `finish()`. Format coverage follows
libtiff (compression, predictor, sample formats, strips); the Rust shape
follows the `tiff` crate (`TiffWriter<W: Write + Seek>`, so files and
in-memory `Cursor`s both work).

```rust
use fast_tiff_lib::{SampleType, TiffWriter, WriterOptions};

let opts = WriterOptions::new(512, 512, SampleType::U16);
let mut writer = TiffWriter::create("stack.tif", opts)?;
for frame in frames {
    writer.write_frame_u16(&frame)?; // one plane per call, streamed to disk
}
writer.finish()?; // writes the IFD chain; the file isn't valid without it
# Ok::<(), fast_tiff_lib::Error>(())
```

### What it writes

- **Samples:** `SampleType::{U8, I8, U16, I16, F16, U32, I32, F32, U64, I64, F64}` —
  TIFF unsigned/signed integers at 8/16/32/64 bits, IEEE floats at 16/32/64
  (`F16` is written from its bits: hand it two bytes a sample). The same enum
  names a frame's samples when reading: `FrameInfo::sample_type()`.
- **Layout:** grayscale planes (`samples_per_pixel(1)`, default), RGB
  (`samples_per_pixel(3)`, tagged photometric=RGB), or CMYK
  (`samples_per_pixel(4).cmyk(true)`, tagged photometric=Separated with
  `InkSet=1` — the samples are written through as ink coverage, in C, M, Y, K
  order, with no conversion; `cmyk()` is rejected for anything the reader would
  not take back, i.e. fewer than 4 samples or a non-unsigned/non-8-or-16-bit
  sample type). Any of these interleaved per pixel by
  default or as separate sample planes with `planar(true)`
  (`PlanarConfiguration=2`). **The frame buffer you pass matches the file
  layout** — chunky is `RGB RGB RGB…`, planar is `RRR… GGG… BBB…` — and both are
  the same length, so a mismatch is not caught by the length check.
- **Compression:** `None` (default), `Lzw`, `PackBits`, `Deflate`, `Zstd`
  (tag 50000) — plus optional `predictor(true)`, which usually shrinks
  LZW/Deflate/ZSTD output on continuous-tone data: integers get TIFF
  Predictor 2 (any width, 8–64-bit), `F16`/`F32`/`F64` get Predictor 3 (the
  TechNote 3 floating-point predictor libtiff uses, which Bio-Formats does not
  read: leave it off for float files meant for Fiji). `compression_level(n)` sets the
  effort for the codecs that have one (Deflate 0–9, ZSTD 1–22); when left unset
  the lib applies its own defaults — `DEFAULT_DEFLATE_LEVEL` (6) and
  `DEFAULT_ZSTD_LEVEL` (3) — so a codec choice alone always compresses sensibly.
- **Strips:** uncompressed frames are one strip; compressed frames default to
  ~256 KiB strips. A big frame's strips compress in parallel under the same
  `set_parallel_decode` hint + size floor that governs decoding — one
  threading switch for all CPU-heavy pixel work — and decompress in parallel
  on the way back in. Override with `rows_per_strip(n)`.
- **Metadata:** fill one neutral `metadata(StackMetaWrite...)` builder —
  channels/slices (time frames are derived from the plane count at `finish()`),
  display mode, `fps`, frame interval, unit, `min`/`max` display range, linear
  calibration, Z `spacing`, playback `loop`, physical `pixel_size` (written to
  the resolution tags), per-`channel(name, color)` (OME) or
  per-`channel_lut(lut)` (ImageJ — a 256-entry color LUT written to the binary
  `IJMetadata` block, so a colorized 8-/16-/32-bit stack keeps its colors),
  plus `extra(key, value)` —
  then pick the dialect with `metadata_format(MetadataFormat::ImageJ | Ome)`
  (ImageJ by default). The same input serializes to either an ImageJ
  `key=value` block or an OME-XML document; for three sample types the choice
  also decides what is stored (see
  [below](#half-floats-and-64-bit-integers-in-ome-tiff)). Or
  `description(text)` for a fully verbatim `ImageDescription`. Either way the
  reader hands the whole tag 270 text back via `TiffStack::description`, with
  the parsed view in `meta`.

```rust
use fast_tiff_lib::{Compression, DisplayMode, MetadataFormat, SampleType, StackMetaWrite, WriterOptions};

// A 2-channel composite time series, Deflate-compressed, written as OME-TIFF.
// Drop the `.metadata_format(..)` line to write the same metadata as ImageJ.
let opts = WriterOptions::new(1024, 1024, SampleType::U16)
    .compression(Compression::Deflate)
    .predictor(true)
    .metadata_format(MetadataFormat::Ome)
    .metadata(
        StackMetaWrite::new(2, 1)
            .mode(DisplayMode::Composite)
            .fps(20.0)
            .pixel_size(0.1, 0.1)
            .channel("DAPI", [0, 0, 255])
            .channel("GFP", [0, 255, 0]),
    );
```

Typed appenders `write_frame_u8` / `write_frame_u16` / `write_frame_f32` /
`write_frame_f64` mirror the readers; `write_frame_bytes` takes raw
little-endian sample bytes and covers the other sample types
(`bytemuck::cast_slice` on any `&[i16]`, `&[u32]`, `&[i64]`, ... produces them
for free on little-endian hosts). Planes go in ImageJ's `xyczt` order, matching
the reader's indexing.

### Half floats and 64-bit integers in OME-TIFF

OME-XML has no pixel type for a half float (its `float` is 32 bits) or for a
64-bit integer. With `Ome` metadata the writer stores those as a type it does
have. You hand it the same frames either way, and every other combination, any
type with ImageJ metadata or none among them, is stored exactly as given.

| samples | stored with `Ome` metadata as | exact |
|---|---|---|
| `F16` | 32-bit floats, OME `float` (the default) | always |
| `F16`, `.ome_half_floats(OmeHalfFloats::KeepF16Marked)` | half floats, OME `float` and a marker | always |
| `I64`, `U64` | 64-bit floats, OME `double` | always, or the write is refused |

- **Widened half floats** are an ordinary OME-TIFF. tifffile and Fiji's
  Bio-Formats read them to the bit.
- **Kept half floats are for this library, not for exchange.** They take half
  the space and read back here as `F16`, exactly, because the reader goes by
  the TIFF tags. Bio-Formats goes by the XML and shows wrong values without
  reporting an error. tifffile happens to read them, going by the tags as well.
  The marker is a `MapAnnotation` of the image in the namespace
  `https://github.com/konung-yaropolk/FastTIFF`, `SampleType` = `float16`; no
  other reader is known to look for it.
- **64-bit integers** are exact as doubles up to 2^53, and past it when their
  low bits are zeros (`i64::MIN` is). A frame with a value that is not fails
  with `InvalidInput`, naming the frame and the value. Nothing of that call is
  written, but the frames before it are in the file, which without `finish()`
  is no TIFF: finish it without the rest, or delete it. To keep the integers,
  write ImageJ metadata or none.

The first frame settles which way samples are stored, so a writer of these types
that learns its OME metadata late (`set_metadata`) has to start with some.

### Guarantees & limits

- Output is always **little-endian**, IFD entries in spec-required ascending
  tag order, ASCII fields NUL-terminated, IFDs word-aligned, and samples
  beyond the photometric base declared in `ExtraSamples` — standard TIFF6
  any reader accepts (libtiff, ImageJ, this crate).
- The uncompressed default (single strip, native order) is **exactly this
  reader's zero-copy path**: `Frame::read` hands a plane back borrowed
  straight from the mapping, no decode pass. Verified by round-trip tests.
- Pixel data streams to the sink as frames arrive; `finish()` buffers only
  the IFD tables (~150 bytes/frame) and seeks once, to patch the header.
- **BigTIFF is automatic:** files are classic TIFF while they fit under the
  4 GiB offset limit and upgrade to BigTIFF (magic 43, 64-bit offsets) when
  they outgrow it — decided at `finish()`, with no re-writing of pixel data
  (a 16-byte header slot is reserved up front; classic files carry 8 legal
  pad bytes in it). `bigtiff(true)` forces BigTIFF for smaller files. Tiles are
  not written — the same envelope the reader accepts. `planar(true)` writes
  `PlanarConfiguration=2` (separate sample planes, strips split per plane);
  chunky is the default and writes no tag at all, which TIFF6 defines as
  chunky. Physical `pixel_size` is written to the XResolution/YResolution tags
  (in either dialect); the unit name travels in the metadata text (ImageJ) or
  OME-XML `PhysicalSize` (OME). ImageJ output writes the binary `IJMetadata` LUT
  block (tags 50839/50838, the real `IJIJ`/`JIJI`-magic format ImageJ and
  tifffile use) only when `channel_lut` LUTs are supplied — so a colorized
  16/32-bit stack round-trips its colors; contrast ranges otherwise go in the
  description. OME output carries per-channel colors as `Channel/@Color`.

### Metadata (`StackMeta`)

```rust
#[non_exhaustive] // fields are added over time; construct it only via `open`
pub struct StackMeta {
    pub channels: usize,
    pub slices: usize,
    pub frames: usize,
    pub mode: DisplayMode,                  // Grayscale | Composite | Color
    pub unit: Option<String>,               // calibration unit (\uXXXX escapes decoded, e.g. µm)
    pub frame_interval_s: Option<f64>,
    pub channel_display: Vec<ChannelDisplay>,   // per-channel LUT + range
    pub calibration: Option<(f64, f64)>,        // linear (c0, c1): value = c0 + c1*raw
    pub fps: Option<f64>,
    pub spacing: Option<f64>,               // Z-step between slices (spacing=)
    pub loop_playback: Option<bool>,        // playback looping (loop=)
    pub pixel_width: Option<f64>,           // x pixel size in `unit`s (OME PhysicalSize, else XResolution)
    pub pixel_height: Option<f64>,          // y pixel size in `unit`s (OME PhysicalSize, else YResolution)
    pub has_explicit_luts: bool,            // file supplied real (colored) per-channel LUTs/colors
    pub source_format: MetadataFormat,      // ImageJ | Ome | None (which dialect was parsed)
}
```

`has_explicit_luts` reports whether the file carried genuine colored LUTs (the
ImageJ `IJMetadata` block, or OME channel `Color`s) — which take priority over
the mode-derived default, including over grayscale — so a consumer knows not to
override the file's own channel colors. `source_format` names the dialect the
values came from (`None` if the description matched no known dialect and the
dimensions were inferred from the IFD count).

This is the *normalized view* — the same shape regardless of which dialect the
file used. The raw `ImageDescription` (tag 270) text is also exposed verbatim —
whatever the writer put there, ImageJ / OME / neither:

```rust
let stack = fast_tiff_lib::TiffStack::open("movie.tif")?;
if let Some(desc) = &stack.description {
    println!("{desc}"); // the whole tag 270 text, unparsed
}
# Ok::<(), fast_tiff_lib::Error>(())

pub struct ChannelDisplay {
    pub lut: [[u8; 3]; 256],          // 256-entry RGB lookup table
    pub range: Option<(f64, f64)>,    // display window (min, max); None = auto-contrast
}
```

Helpers:

- `meta.calibrate(raw) -> f64` — apply the linear calibration (`c0 + c1·raw`),
  or return the value unchanged when the file has none.
- `meta.voxel_scale() -> [f32; 3]` — physical x:y:z voxel scale from the pixel
  calibration and Z `spacing` (the raw calibrated values, all in `unit`;
  `1:1:1` when uncalibrated) — for anisotropy-correct 3D display.
- `resolve_dimensions(c, z, f) -> ResolvedDimensions` — sanity-resolves
  channel/slice/frame counts against the actual plane count (and flags the
  ambiguous channels×Z×time case).
- `default_lut_for(mode, channel)`, `default_composite_lut(channel)`,
  `grayscale_lut()` — standard ImageJ LUTs for when a file carries none.

## Design & prior art

`fast-tiff-lib` is built around **lazy, on-demand decoding**: `open` only indexes the
IFD chain (offsets, dimensions, metadata), and pixels are decoded per frame when
asked — for uncompressed, native-order data that decode is a **zero-copy
reinterpret** of the mapped bytes (no allocation, no copy). This suits a
viewer/scrubber, which shouldn't pull a multi-gigabyte stack fully into RAM just
to show one frame.

A 2025 paper — Hang Lv, Longlong Zhang, Qiusheng Cao, *"A Method for
Accelerating the Loading of TIFF Files Based on Memory-Mapped File Technology"*,
Frontiers in Computing and Intelligent Systems **11(2), 100–105** (the method is
also, independently, named "FastTIFF") — shares the memory-mapped foundation but
takes the opposite *loading* strategy: it **eagerly decodes every frame into heap
buffers at load time, in parallel across frames**, using a custom work-stealing
thread pool. That targets a different use case — loading a whole file resident
for downstream batch processing (e.g. aerial/remote-sensing recognition).

| | Lv et al. "FastTIFF" | `fast-tiff-lib` |
| --- | --- | --- |
| Memory-mapped access | yes | yes |
| Eager full-stack load at open | yes (the point) | no — lazy / on-demand |
| Parallel **across frames** | yes (thread pool) | opt-in (`TiffStack::preload`) |
| Parallel **within a frame** | no | yes (rayon, adaptive) |
| Zero-copy for uncompressed | no (always copies) | yes |

If you do want the paper's load-everything-at-once behavior, `fast-tiff-lib` offers
it explicitly via `TiffStack::preload` — it decodes all frames in parallel across
frames into owned buffers — while the default path stays lazy and zero-copy.

## Testing

Besides unit and writer→reader round-trip tests, the reader is
cross-validated against **independently-produced files**: a committed fixture
matrix (`tests/fixtures/`, ~30 files) generated by Python's `tifffile` and by
Pillow (whose compressed path runs the actual libtiff encoders) — covering
every sample type, all codecs, predictor 2/3, big-endian, RGB, multi-strip,
BigTIFF (including big-endian BigTIFF), ImageJ hyperstack metadata, and an
unsupported-tiled error case. Regenerate with
`tests/fixtures/generate_fixtures.py`.

## Benchmarks

[`bench/`](https://github.com/konung-yaropolk/FastTIFF/tree/main/fast-tiff-lib/bench)
holds a reproducible benchmark comparing per-frame read speed against the
pure-Rust [`tiff`](https://crates.io/crates/tiff) crate, the C
[TinyTIFF](https://github.com/jkriege2/TinyTIFF) reader (vendored), optionally
system libtiff, and a raw `fread` floor — across every sample format, codec,
predictor, strip layout, BigTIFF, and several frame counts, on stacks written
by this crate's own writer. Numbers below: Ryzen 7 5800X, Windows 10,
rustc 1.96.

- **Scrubbing — the design target.** After the up-front IFD index, reading a
  frame of a **1,000,000-frame** stack takes **0.08 µs**, vs 1.5–2.4 µs for
  every other reader (≈20–30×). Even *including* its ~0.4 s open/index cost,
  the full million-frame pass finishes in ~0.6 s — fastest in the field
  (tiff-rs 2.2 s, TinyTIFF 2.5 s, raw `fread` 1.6 s).
- **Coverage matrix** (45 runs): geometric-mean relative speed **2.0×** of
  each run's fastest reader — ahead of tiff-rs (2.2×). TinyTIFF leads the
  uncompressed-only subset it supports (see the caveat below).
- **Outright wins:** PackBits (46 µs vs tiff-rs's 4 200 µs per frame, ≈90×)
  and compressed RGB with predictor (the fused all-planes `read_into` path).
- **Batch loading:** `TiffStack::preload` (rayon, across frames) wins 17 of its
  39 runs — the fastest way to slurp a compressed stack into RAM.
- **Writer throughput:** ≈2.7 GB/s uncompressed, 1.0 GB/s PackBits,
  460 MB/s ZSTD, 150 MB/s Deflate, 115 MB/s LZW.

![Benchmark summary](https://raw.githubusercontent.com/konung-yaropolk/FastTIFF/main/fast-tiff-lib/bench/bench_summary.png)

![All tests](https://raw.githubusercontent.com/konung-yaropolk/FastTIFF/main/fast-tiff-lib/bench/graphs/scaling.png)

Notice: the benchmark forces every reader to produce owned buffers
and reads each frame exactly once, which bills mmap's one-time page-fault
cost (expensive on Windows, minor on Linux) entirely to this crate while
giving its zero-copy design no credit — the uncompressed single-pass rows are
a *lower bound*. Methodology, machine details, and how to run are in
[`bench/README.md`](https://github.com/konung-yaropolk/FastTIFF/blob/main/fast-tiff-lib/bench/README.md).

## Feature flags

| Feature | Default | What it does |
|---|---|---|
| `mmap` | ✅ | Memory-mapped file access, and with it `TiffStack::open`. Pulls in `memmap2`. |
| `codec-zstd` | ✅ | The ZSTD codec (compression 50000). Pulls in `zstd`, which builds a C library via `zstd-sys`. |
| `capi` | | A C interface, for linking the crate into C and C++ programs — see [From C and C++](#from-c-and-c). Adds no dependency. |

`mmap` and `codec-zstd` are on by default, so nothing changes for an ordinary native build.

Turning one off narrows what the crate can do, and says so clearly rather than
failing obscurely:

- Without `mmap`, `TiffStack::open` doesn't exist; use `TiffStack::from_bytes`.
- Without `codec-zstd`, a ZSTD-compressed frame returns an
  `ErrorKind::Unavailable` error naming the missing feature instead of
  decoding, and a writer asked for ZSTD refuses the same way when it is made.
  Every other codec is pure Rust and unaffected.

### wasm

`--no-default-features` is exactly the shape needed for
`wasm32-unknown-unknown`, where there's no filesystem to map and no C toolchain
for `zstd-sys`:

```bash
cargo build -p fast-tiff-lib --target wasm32-unknown-unknown --no-default-features
```

`rayon` still compiles for wasm and stays in the dependency tree, but no
parallel path is ever entered there — `should_parallelize` returns `false` on
`wasm32`, since the target has no threads to fork onto.

Both configurations are covered in CI, and `tests/it/from_bytes.rs` deliberately
runs in each so the filesystem-free path can't silently rot.

## From C and C++

With the `capi` feature the crate builds as a C library, shared or static, and
[`include/fast_tiff_lib.h`](include/fast_tiff_lib.h) declares it. The crate type is chosen on
the command line rather than fixed in `Cargo.toml`, so a Rust program that
depends on this crate never builds a C library it has no use for:

```sh
cargo rustc -p fast-tiff-lib --release --features capi --crate-type cdylib,staticlib
```

`-p fast-tiff-lib` is for this repository's workspace; in an unpacked crate,
leave it out. The libraries land in `target/release/`:

| platform | shared library | link against | static library |
|---|---|---|---|
| Windows (MSVC) | `fast_tiff_lib.dll` | `fast_tiff_lib.dll.lib` | `fast_tiff_lib.lib` |
| Linux | `libfast_tiff_lib.so` | the same | `libfast_tiff_lib.a` |
| macOS | `libfast_tiff_lib.dylib` | the same | `libfast_tiff_lib.a` |

A static library leaves the system libraries it needs to the final link; add
`-- --print native-static-libs` to the command above for the list on your
platform (on Windows it is `kernel32 ntdll userenv ws2_32 dbghelp`). Build the
program against the C runtime that list names: `/defaultlib:libcmt` is the
static one, so `cl /MT` — which is what you get from this repository, whose
`.cargo/config.toml` builds Windows targets with `+crt-static` — and `msvcrt`
is the DLL one, `cl /MD`. The ZSTD codec's C code is inside the library
already.

```c
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "fast_tiff_lib.h"

static int fail(const char *what) {
    fprintf(stderr, "%s: %s\n", what, ftl_last_error());
    return 1;
}

/* Print a stack's shape, then save a Deflate-compressed 16-bit copy of it. */
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FtlStack *in = NULL;
    if (ftl_open(argv[1], &in) != FTL_OK) return fail("open");

    FtlFrameInfo f;
    FtlMetadata m;
    char unit[64];
    size_t n = 0, count = ftl_frame_count(in);
    ftl_frame_info(in, 0, &f);
    ftl_metadata(in, &m);
    ftl_metadata_unit(in, unit, sizeof unit); /* snprintf-style */
    ftl_sample_count(in, 0, &n);              /* every frame is frame 0's size */
    printf("%zu frames of %u x %u x %u, %u-bit: %zu channel(s), %zu slice(s), %zu time point(s)\n",
           count, f.width, f.height, f.samples_per_pixel, f.bits_per_sample,
           m.channels, m.slices, m.frames);

    FtlWriterOptions o;
    ftl_writer_options_default(&o); /* always start here: the struct can grow */
    o.width = f.width;
    o.height = f.height;
    o.samples_per_pixel = f.samples_per_pixel;
    o.planar = f.samples_per_pixel > 1; /* the readers hand back plane after plane */
    o.compression = FTL_COMPRESSION_DEFLATE;
    o.predictor = true;
    o.metadata_format = FTL_METADATA_IMAGEJ;
    o.channels = m.channels;
    o.slices = m.slices;
    if (!isnan(m.pixel_width) && !isnan(m.pixel_height)) { /* NaN: the file did not say */
        o.pixel_width = m.pixel_width;
        o.pixel_height = m.pixel_height;
        o.unit = unit[0] ? unit : NULL;
    }
    FtlWriter *out = NULL;
    if (ftl_writer_create(argv[2], &o, &out) != FTL_OK) return fail("create");

    uint16_t *pixels = calloc(n, sizeof *pixels); /* initialized: see below */
    for (size_t i = 0; i < count; i++) {
        if (ftl_read_u16(in, i, NULL, pixels, n) != FTL_OK) return fail("read");
        if (ftl_writer_write_u16(out, pixels, n) != FTL_OK) return fail("write");
    }
    free(pixels);
    ftl_stack_free(in);
    return ftl_writer_finish(out) == FTL_OK ? 0 : fail("finish");
}
```

```sh
# Linux and macOS, from the workspace root (in an unpacked crate: -I include)
cc main.c -I fast-tiff-lib/include -L target/release -lfast_tiff_lib
# Windows, MSVC, likewise
cl main.c /I fast-tiff-lib\include target\release\fast_tiff_lib.dll.lib
```

The shared library has to be findable when the program runs: beside the `.exe`
on Windows, on `LD_LIBRARY_PATH` (or an rpath) on Linux, on
`DYLD_LIBRARY_PATH` on macOS.

For measuring, the exact reads. `ftl_read_f32` holds an integer exactly only
up to 2^24 and narrows a double; `ftl_read_f64` gives the same values as
doubles, exact for every type but 64-bit integers past 2^53, and
`ftl_read_stored` gives the samples themselves, as the type `ftl_sample_type`
names:

```c
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "fast_tiff_lib.h"

static int fail(const char *what) {
    fprintf(stderr, "%s: %s\n", what, ftl_last_error());
    return 1;
}

/* Print each frame's largest value, exactly. */
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FtlStack *s = NULL;
    if (ftl_open(argv[1], &s) != FTL_OK) return fail("open");
    for (size_t i = 0; i < ftl_frame_count(s); i++) {
        int type;
        size_t n = 0;
        if (ftl_sample_type(s, i, &type) != FTL_OK) return fail("type");
        ftl_sample_count(s, i, &n);
        /* A double holds 64-bit integers only to 2^53: take them as stored.
           ftl_read_stored refuses any type but the frame's. */
        if (type == FTL_TYPE_I64) {
            int64_t *v = calloc(n, sizeof *v), max = INT64_MIN;
            if (ftl_read_stored(s, i, FTL_TYPE_I64, v, n) != FTL_OK) return fail("read");
            for (size_t k = 0; k < n; k++) max = v[k] > max ? v[k] : max;
            printf("frame %zu: %" PRId64 "\n", i, max);
            free(v);
        } else if (type == FTL_TYPE_U64) {
            uint64_t *v = calloc(n, sizeof *v), max = 0;
            if (ftl_read_stored(s, i, FTL_TYPE_U64, v, n) != FTL_OK) return fail("read");
            for (size_t k = 0; k < n; k++) max = v[k] > max ? v[k] : max;
            printf("frame %zu: %" PRIu64 "\n", i, max);
            free(v);
        } else {
            /* Every other type is exact as a double: 32-bit labels past 2^24,
               half floats, doubles bit for bit. */
            double *v = calloc(n, sizeof *v), max = -INFINITY;
            if (ftl_read_f64(s, i, v, n) != FTL_OK) return fail("read");
            for (size_t k = 0; k < n; k++) max = v[k] > max ? v[k] : max; /* NaN never wins */
            printf("frame %zu: %.17g\n", i, max);
            free(v);
        }
    }
    ftl_stack_free(s);
    return 0;
}
```

What a C caller should know:

- **Statuses, not crashes.** Every call that can fail returns `FTL_OK` or the
  reason it did not — `FTL_IO`, `FTL_NOT_TIFF`, `FTL_FORMAT` for a TIFF it
  cannot read (damaged, or using what it has no code for), `FTL_TOO_LARGE`
  for one too large for this target, `FTL_INVALID_ARGUMENT` for a call it
  cannot take, `FTL_UNAVAILABLE` for what this build left out — and
  `ftl_last_error()` says it in words. Each is the status of the Rust error's
  `ErrorKind`, the same in every function. A panic comes back as `FTL_FAILED`
  instead of unwinding into C, as long as the library is built with
  `panic = "unwind"`, the default.
- **Buffers are the caller's.** `ftl_sample_count()` says how many values a
  frame decodes to, through every reader but the CMYK ones; a smaller buffer
  is refused, as is one not aligned for its values. It has to be initialized
  memory — from `calloc`, or written once before, as a buffer reused from
  read to read is, but not a fresh `malloc` — because the library writes it
  as a Rust slice of values, which Rust allows only over initialized memory;
  what was there is never read. A frame comes back as its sample planes one
  after another — an RGB frame as its red, green and blue planes, whichever
  way the file interleaves them — and a writer with `planar` set takes the
  same layout back. A frame is decoded straight into the buffer, so after a
  status other than `FTL_OK` what it holds is unspecified; a call refused
  before decoding (a buffer too small, a frame the reader does not take)
  writes nothing.
- **Pick the reader by what you want.** `ftl_read_f32` gives every depth in
  the file's own units; `ftl_read_u16` gives every depth but 4-bit as display
  values (8-bit widened, signed offset, 32/64-bit rescaled), except a half
  float, which comes back as its 16 bits, unmapped (`ftl_read_f32` and
  `ftl_read_f64` give its values); `ftl_read_u8` is for 8-bit frames, and
  4-bit palette indices, as they are. To measure,
  `ftl_read_f64` gives every depth in the file's units as doubles, exact but
  for 64-bit integers past 2^53, and `ftl_read_stored` the samples as stored,
  in the host's byte order, as the type `ftl_sample_type` names (a half
  float, `FTL_TYPE_F16`, as its 16 bits). A reader handed a frame it does not
  take refuses it with `FTL_INVALID_ARGUMENT`, as `ftl_read_stored` refuses a
  type other than the frame's, even one of the same size.
- **Strings** go in as NUL-terminated UTF-8, and come out snprintf-style: a
  buffer and its capacity in, the whole length back, so `NULL, 0` asks for
  the size. A number the file does not give is NaN.
- **Copies.** `ftl_open` maps the file — it must not change while open —
  and `ftl_open_bytes` copies the bytes it is given. A compressed frame
  decompresses straight into your buffer when its samples are already the
  values asked for, and otherwise into a strip-sized piece that is converted
  into it (a 32- or 64-bit frame shown as `uint16_t` with no range is
  assembled whole first, its range found, then converted); an uncompressed
  one is copied, or converted, out of the mapping once. What a decode needs
  on the way, a stack keeps from call to call, so reading frame after frame
  allocates nothing frame-sized once warm.
- **OME metadata and what it stores.** `FTL_METADATA_OME` has no half float and
  no 64-bit integer. `FTL_TYPE_F16` frames are stored as 32-bit floats, or with
  `ome_half_floats = FTL_OME_HALF_KEEP_F16_MARKED` as they are, marked, for this
  library to read back. `FTL_TYPE_I64` and `FTL_TYPE_U64` frames are stored as
  doubles, and one with a value no double is exactly is `FTL_INVALID_ARGUMENT`.
  See [above](#half-floats-and-64-bit-integers-in-ome-tiff).
- **Finish the writer.** The file is not a TIFF until `ftl_writer_finish`
  returns `FTL_OK`; it frees the writer either way, and `ftl_writer_free`
  abandons one unfinished.
- **Threads.** A stack can be read from several threads at once, each read
  decoding through scratch of its own, of which the stack keeps one for each
  read that was ever in flight at once until it is freed; a writer is one
  thread's at a time. `ftl_last_error` is per thread.
- **Every symbol, everywhere.** A build without `mmap` still has `ftl_open`,
  which returns `FTL_UNAVAILABLE` (use `ftl_open_bytes`); so does
  `ftl_writer_create` on a target with no filesystem, and for ZSTD without
  `codec-zstd`.
- **Not here:** the display side of the metadata (LUTs, contrast windows,
  display helpers), partial-frame reads (`Frame::crop`), `Frame::touch`,
  `TiffStack::preload`, and writing to memory.
- **One header per version.** The header describes the library it shipped
  with; check `ftl_version()` if they may have come apart.
- **Licence.** The library is MPL-2.0, which is file-level: a C or C++ program
  may link it, statically or dynamically, under any licence of its own.
  Changes to the library's own files stay MPL-2.0 and have to be made
  available.

## Dependencies

`weezl` (LZW), `flate2` (Deflate), `bytemuck`, `rayon`, plus two
optional ones: `memmap2` (feature `mmap`) and `zstd` (feature `codec-zstd`,
which builds the C library via `zstd-sys`).

## License

Mozilla Public License 2.0. See the [LICENSE](https://github.com/konung-yaropolk/FastTIFF/blob/main/fast-tiff-lib/LICENSE).
