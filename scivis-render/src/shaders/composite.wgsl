// composite.wgsl
//
// Renders up to MAX_CHANNELS planes of raw 16-bit sample data as a single
// composited image, reproducing ImageJ's display pipeline: per-channel
// window/level (contrast min/max) -> per-channel LUT lookup -> additive
// blend (clamped), matching ImageJ's "Composite" channel display mode.
//
// All per-pixel work happens here, on the GPU. The CPU side only uploads
// raw sample values — no contrast/color math happens on the CPU at all,
// which is what makes scrubbing through huge stacks fast: changing frames
// is just a texture upload, not a CPU-side image processing pass.
//
// Not a complete module on its own: the constants in capitals and the
// per-channel textures `chN_tex` / `chN_ftex` are written in ahead of it by
// `composite_wgsl` in `scivis-render/src/shaders.rs`, from the Rust values
// the glow backend's copy (`composite.frag.glsl`) is given too.

struct ChannelParams {
    min_max: vec2<f32>,
    enabled: f32,
    // 1.0 if this channel's data is in its float (R32F) texture, 0.0 if in its
    // integer (R16Uint) texture. The other texture is then a 1x1 dummy.
    is_float: f32,
};

struct Params {
    channels: array<ChannelParams, MAX_CHANNELS>,
    // Maps the quad's 0..1 UV onto the visible sub-rectangle of the image:
    // sampled_uv = uv_offset + uv * uv_scale. With (0,0)/(1,1) the whole image
    // fills the quad; smaller values show a zoomed/panned sub-region.
    uv_offset: vec2<f32>,
    uv_scale: vec2<f32>,
    num_channels: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

// The numbers are `composite_bindings` in `shaders.rs`. Each channel's
// integer texture (R8Uint/R16Uint) and float texture (R32F, read when
// params.channels[c].is_float == 1) follow, declared there.
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var lut_tex: texture_2d_array<f32>;
@group(0) @binding(2) var lut_sampler: sampler;

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOut {
    // Two triangles covering clip space [-1,1]^2; the egui_wgpu callback
    // already scopes the viewport to the image's allocated rect (which we
    // size to match the image's aspect ratio on the CPU side), so a plain
    // fullscreen quad here is all that's needed.
    var positions = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 0.0),
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(1.0, 0.0),
    );

    var out: VertexOut;
    out.clip_position = vec4<f32>(positions[vertex_index], 0.0, 1.0);
    out.uv = uvs[vertex_index];
    return out;
}

// One set of coordinates for all channels. The common half-size path is
// four adjacent loads. At greater reductions take two mirrored pairs per
// axis. Reflecting *integer* indices around a texel boundary pairs opposite
// parities even at 8:1, 16:1, ... where a regular grid repeats one phase.
struct Filter {
    x: vec4<i32>,
    y: vec4<i32>,
    weight: vec2<f32>,
    taps: i32,
};

fn image_filter(uv: vec2<f32>, footprint: vec2<f32>, dims: vec2<f32>) -> Filter {
    let p = uv * dims;
    let span = footprint * dims;
    let size = max(span.x, span.y);
    let last = vec2<i32>(dims) - 1;
    // Avoid an extra row/column of taps from derivative roundoff.
    if (size <= 1.001) {
        let c = clamp(vec2<i32>(p), vec2<i32>(0), last);
        return Filter(vec4<i32>(c.x), vec4<i32>(c.y), vec2<f32>(0.0), 1);
    }
    let mid = vec2<i32>(floor(p + 0.5001));
    if (size <= 2.001) {
        let a = clamp(mid - 1, vec2<i32>(0), last);
        let b = clamp(mid, vec2<i32>(0), last);
        // Blend from bilinear near native size to an exact 2x2 box at half size.
        let weight = 0.5 + (p - vec2<f32>(mid)) * clamp(2.0 - span, vec2<f32>(0.0), vec2<f32>(1.0));
        return Filter(vec4<i32>(a.x, b.x, 0, 0), vec4<i32>(a.y, b.y, 0, 0), weight, 2);
    }
    let radius = max(span, vec2<f32>(MAX_MINIFY_TAPS)) / (2.0 * MAX_MINIFY_TAPS);
    let inner = vec2<i32>(radius + 0.001);
    let outer = vec2<i32>(3.0 * radius + 0.001);
    let a = clamp(mid - inner - 1, vec2<i32>(0), last);
    let b = clamp(mid + inner, vec2<i32>(0), last);
    let c = clamp(mid - outer - 1, vec2<i32>(0), last);
    let d = clamp(mid + outer, vec2<i32>(0), last);
    // Fractional zoom between 2:1 and 4:1 ramps in the outer pair.
    let weight = clamp(1.0 - 2.0 / span, vec2<f32>(0.0), vec2<f32>(0.5));
    return Filter(vec4<i32>(a.x, b.x, c.x, d.x), vec4<i32>(a.y, b.y, c.y, d.y), weight, 4);
}

fn row(tex: texture_2d<u32>, f: Filter, y: i32) -> f32 {
    let inner = f32(textureLoad(tex, vec2<i32>(f.x.x, y), 0).r) + f32(textureLoad(tex, vec2<i32>(f.x.y, y), 0).r);
    let outer = f32(textureLoad(tex, vec2<i32>(f.x.z, y), 0).r) + f32(textureLoad(tex, vec2<i32>(f.x.w, y), 0).r);
    return mix(inner, outer, f.weight.x);
}

fn sample_channel(tex: texture_2d<u32>, f: Filter) -> f32 {
    if (f.taps <= 2) {
        let a = f32(textureLoad(tex, vec2<i32>(f.x.x, f.y.x), 0).r);
        if (f.taps == 1) {
            return a;
        }
        let b = f32(textureLoad(tex, vec2<i32>(f.x.y, f.y.x), 0).r);
        let c = f32(textureLoad(tex, vec2<i32>(f.x.x, f.y.y), 0).r);
        let d = f32(textureLoad(tex, vec2<i32>(f.x.y, f.y.y), 0).r);
        return mix(mix(a, b, f.weight.x), mix(c, d, f.weight.x), f.weight.y);
    }
    let inner = row(tex, f, f.y.x) + row(tex, f, f.y.y);
    let outer = row(tex, f, f.y.z) + row(tex, f, f.y.w);
    return 0.25 * mix(inner, outer, f.weight.y);
}

fn row_f(tex: texture_2d<f32>, f: Filter, y: i32) -> f32 {
    let inner = textureLoad(tex, vec2<i32>(f.x.x, y), 0).r + textureLoad(tex, vec2<i32>(f.x.y, y), 0).r;
    let outer = textureLoad(tex, vec2<i32>(f.x.z, y), 0).r + textureLoad(tex, vec2<i32>(f.x.w, y), 0).r;
    return mix(inner, outer, f.weight.x);
}

fn sample_channel_f(tex: texture_2d<f32>, f: Filter) -> f32 {
    if (f.taps <= 2) {
        let a = textureLoad(tex, vec2<i32>(f.x.x, f.y.x), 0).r;
        if (f.taps == 1) {
            return a;
        }
        let b = textureLoad(tex, vec2<i32>(f.x.y, f.y.x), 0).r;
        let c = textureLoad(tex, vec2<i32>(f.x.x, f.y.y), 0).r;
        let d = textureLoad(tex, vec2<i32>(f.x.y, f.y.y), 0).r;
        return mix(mix(a, b, f.weight.x), mix(c, d, f.weight.x), f.weight.y);
    }
    let inner = row_f(tex, f, f.y.x) + row_f(tex, f, f.y.y);
    let outer = row_f(tex, f, f.y.z) + row_f(tex, f, f.y.w);
    return 0.25 * mix(inner, outer, f.weight.y);
}

// A channel's value at `uv`, read from the one of its two textures that holds
// its data: the float one if `is_float`, else the integer one. The other is a
// 1x1 dummy, and is not read.
//
// A branch, not a `select`, which reads both (the dummy's one texel too):
// `is_float` comes from the uniform buffer, so every pixel of a draw takes
// the same side, and reading only that side took 17 to 38% off the
// composite's GPU time (six 2048 x 2048 channels into 1080p, on Vulkan and
// DX12 alike). Nothing on either side needs uniform control flow (textureLoad
// and textureDimensions take no derivatives), so WGSL's uniformity analysis
// accepts the branch whatever it can prove of `is_float`; the LUT read that
// does need it, `textureSample` in `apply_channel`, comes after the call has
// returned.
fn channel_value(itex: texture_2d<u32>, ftex: texture_2d<f32>, is_float: bool, f: Filter) -> f32 {
    if (is_float) {
        return sample_channel_f(ftex, f);
    }
    return sample_channel(itex, f);
}

// The least span a window is divided by, for one whose ends have met. An
// integer channel's is one step of its texture, which no narrower window could
// tell apart. A float channel's values may all lie within a fraction of one
// (a ratio, a probability, a half float), so its floor is only there to divide
// by; `windowed` in fast-tiff-viewer's snapshot.rs is the same on the CPU.
const FLOAT_SPAN_FLOOR: f32 = 1e-30;

fn apply_channel(value: f32, channel_index: i32, cp: ChannelParams) -> vec3<f32> {
    let least = select(1.0, FLOAT_SPAN_FLOOR, cp.is_float > 0.5);
    let span = max(cp.min_max.y - cp.min_max.x, least);
    let t = clamp((value - cp.min_max.x) / span, 0.0, 1.0);
    let color = textureSample(lut_tex, lut_sampler, vec2<f32>(t, 0.5), channel_index).rgb;
    return color * cp.enabled;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    var color = vec3<f32>(0.0, 0.0, 0.0);

    // Remap the quad UV onto the visible sub-region of the image (pan/zoom).
    let uv = params.uv_offset + in.uv * params.uv_scale;
    // UV-space size of one output pixel — drives the minification box filter.
    // Computed in uniform control flow (derivatives must not be in a branch).
    let footprint = fwidth(in.uv) * abs(params.uv_scale);
    // All planes share one size. The unused texture of each pair is 1x1.
    let dims = max(textureDimensions(ch0_tex), textureDimensions(ch0_ftex));
    let f = image_filter(uv, footprint, vec2<f32>(dims));

    // Per channel, its value from the texture its kind uses (`channel_value`),
    // through its window and LUT row. Every `if` here is on a uniform, so each
    // `apply_channel` call, and its textureSample, is in uniform control flow,
    // as WGSL requires. Keep it so: naga does not check that in a fragment
    // shader, so neither does `tests/it/wgsl.rs`, but a browser's Tint does,
    // and refuses the module.
    color += apply_channel(channel_value(ch0_tex, ch0_ftex, params.channels[0].is_float > 0.5, f), 0, params.channels[0]);
    if (params.num_channels > 1u) {
        color += apply_channel(channel_value(ch1_tex, ch1_ftex, params.channels[1].is_float > 0.5, f), 1, params.channels[1]);
    }
    if (params.num_channels > 2u) {
        color += apply_channel(channel_value(ch2_tex, ch2_ftex, params.channels[2].is_float > 0.5, f), 2, params.channels[2]);
    }
    if (params.num_channels > 3u) {
        color += apply_channel(channel_value(ch3_tex, ch3_ftex, params.channels[3].is_float > 0.5, f), 3, params.channels[3]);
    }
    if (params.num_channels > 4u) {
        color += apply_channel(channel_value(ch4_tex, ch4_ftex, params.channels[4].is_float > 0.5, f), 4, params.channels[4]);
    }
    if (params.num_channels > 5u) {
        color += apply_channel(channel_value(ch5_tex, ch5_ftex, params.channels[5].is_float > 0.5, f), 5, params.channels[5]);
    }

    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
