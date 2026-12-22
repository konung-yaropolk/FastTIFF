// composite.frag.glsl - the 2D composite (glow backend): per-channel
// window/level -> LUT -> additive blend, with a minification box filter for
// clean zoom-out. The twin of `composite.wgsl`.
//
// Not a complete shader on its own: the `#version` line and the constants in
// capitals are written in ahead of it by `composite_glsl` in
// `scivis-render/src/shaders.rs`, from the Rust values the WGSL copy is given
// too.
//
// Each channel has both an integer sampler (`ch_tex[c]`, R8Uint/R16Uint) and a
// float sampler (`ch_ftex[c]`, R32F); `ch_params[c].w` selects which one
// carries this channel's data (the other is a 1x1 dummy). The window/level
// math is identical for both - only the sampled value's source and units
// differ. GLSL 1.40 indexes an array of samplers only with a constant, which
// is why the per-channel lines in `main` are unrolled.
//
// `ch_params[c]` is one channel of the uniform block both backends are
// handed, `uniforms::CompositeParams` in `scivis-render/src/uniforms.rs`
// (`ChannelParams` in `composite.wgsl`): the window's min and max, on (1.0)
// or off (0.0), and float (1.0) or integer (0.0). One vec4 a channel, so the
// glow backend sets every channel in one call, from the bytes the wgpu
// backend writes to its uniform buffer.
in vec2 v_uv;
out vec4 frag_color;

uniform usampler2D ch_tex[MAX_CHANNELS];
uniform sampler2D ch_ftex[MAX_CHANNELS];
uniform sampler2D lut_tex;   // one row per channel
uniform vec4 ch_params[MAX_CHANNELS];
uniform int num_channels;
uniform vec2 uv_offset;
uniform vec2 uv_scale;

// Same coordinate and weight calculation as composite.wgsl. Mirrored
// pairs cover both parities, even for power-of-two reductions.
struct Filter {
    ivec4 x;
    ivec4 y;
    vec2 weight;
    int taps;
};

Filter image_filter(vec2 uv, vec2 footprint, vec2 dims) {
    vec2 p = uv * dims;
    vec2 span = footprint * dims;
    float size = max(span.x, span.y);
    ivec2 last = ivec2(dims) - 1;
    if (size <= 1.001) {
        ivec2 c = clamp(ivec2(p), ivec2(0), last);
        return Filter(ivec4(c.x), ivec4(c.y), vec2(0.0), 1);
    }
    ivec2 mid = ivec2(floor(p + 0.5001));
    if (size <= 2.001) {
        ivec2 a = clamp(mid - 1, ivec2(0), last);
        ivec2 b = clamp(mid, ivec2(0), last);
        // Blend from bilinear near native size to an exact 2x2 box at half size.
        vec2 weight = 0.5 + (p - vec2(mid)) * clamp(2.0 - span, vec2(0.0), vec2(1.0));
        return Filter(ivec4(a.x, b.x, 0, 0), ivec4(a.y, b.y, 0, 0), weight, 2);
    }
    vec2 radius = max(span, vec2(MAX_MINIFY_TAPS)) / (2.0 * MAX_MINIFY_TAPS);
    ivec2 inner = ivec2(radius + 0.001);
    ivec2 outer = ivec2(3.0 * radius + 0.001);
    ivec2 a = clamp(mid - inner - 1, ivec2(0), last);
    ivec2 b = clamp(mid + inner, ivec2(0), last);
    ivec2 c = clamp(mid - outer - 1, ivec2(0), last);
    ivec2 d = clamp(mid + outer, ivec2(0), last);
    vec2 weight = clamp(1.0 - 2.0 / span, vec2(0.0), vec2(0.5));
    return Filter(ivec4(a.x, b.x, c.x, d.x), ivec4(a.y, b.y, c.y, d.y), weight, 4);
}

float row(usampler2D tex, Filter f, int y) {
    float inner = float(texelFetch(tex, ivec2(f.x.x, y), 0).r) + float(texelFetch(tex, ivec2(f.x.y, y), 0).r);
    float outer = float(texelFetch(tex, ivec2(f.x.z, y), 0).r) + float(texelFetch(tex, ivec2(f.x.w, y), 0).r);
    return mix(inner, outer, f.weight.x);
}

float sample_int(usampler2D tex, Filter f) {
    if (f.taps <= 2) {
        float a = float(texelFetch(tex, ivec2(f.x.x, f.y.x), 0).r);
        if (f.taps == 1) {
            return a;
        }
        float b = float(texelFetch(tex, ivec2(f.x.y, f.y.x), 0).r);
        float c = float(texelFetch(tex, ivec2(f.x.x, f.y.y), 0).r);
        float d = float(texelFetch(tex, ivec2(f.x.y, f.y.y), 0).r);
        return mix(mix(a, b, f.weight.x), mix(c, d, f.weight.x), f.weight.y);
    }
    float inner = row(tex, f, f.y.x) + row(tex, f, f.y.y);
    float outer = row(tex, f, f.y.z) + row(tex, f, f.y.w);
    return 0.25 * mix(inner, outer, f.weight.y);
}

float row_f(sampler2D tex, Filter f, int y) {
    float inner = texelFetch(tex, ivec2(f.x.x, y), 0).r + texelFetch(tex, ivec2(f.x.y, y), 0).r;
    float outer = texelFetch(tex, ivec2(f.x.z, y), 0).r + texelFetch(tex, ivec2(f.x.w, y), 0).r;
    return mix(inner, outer, f.weight.x);
}

float sample_flt(sampler2D tex, Filter f) {
    if (f.taps <= 2) {
        float a = texelFetch(tex, ivec2(f.x.x, f.y.x), 0).r;
        if (f.taps == 1) {
            return a;
        }
        float b = texelFetch(tex, ivec2(f.x.y, f.y.x), 0).r;
        float c = texelFetch(tex, ivec2(f.x.x, f.y.y), 0).r;
        float d = texelFetch(tex, ivec2(f.x.y, f.y.y), 0).r;
        return mix(mix(a, b, f.weight.x), mix(c, d, f.weight.x), f.weight.y);
    }
    float inner = row_f(tex, f, f.y.x) + row_f(tex, f, f.y.y);
    float outer = row_f(tex, f, f.y.z) + row_f(tex, f, f.y.w);
    return 0.25 * mix(inner, outer, f.weight.y);
}

// The least span a window is divided by: one step of an integer texture, and
// for a float one only enough to divide by (see `FLOAT_SPAN_FLOOR` in
// composite.wgsl).
const float FLOAT_SPAN_FLOOR = 1e-30;

vec3 apply_channel(float value, int idx, vec4 p) {
    float span = max(p.y - p.x, p.w > 0.5 ? FLOAT_SPAN_FLOOR : 1.0);
    float t = clamp((value - p.x) / span, 0.0, 1.0);
    vec3 color = texture(lut_tex, vec2(t, (float(idx) + 0.5) / float(MAX_CHANNELS))).rgb;
    return color * p.z;
}

void main() {
    vec2 uv = uv_offset + v_uv * uv_scale;
    vec2 fp = fwidth(v_uv) * abs(uv_scale);
    ivec2 dims = max(textureSize(ch_tex[0], 0), textureSize(ch_ftex[0], 0));
    Filter f = image_filter(uv, fp, vec2(dims));
    vec3 color = vec3(0.0);
    color += apply_channel(ch_params[0].w > 0.5 ? sample_flt(ch_ftex[0], f) : sample_int(ch_tex[0], f), 0, ch_params[0]);
    if (num_channels > 1) color += apply_channel(ch_params[1].w > 0.5 ? sample_flt(ch_ftex[1], f) : sample_int(ch_tex[1], f), 1, ch_params[1]);
    if (num_channels > 2) color += apply_channel(ch_params[2].w > 0.5 ? sample_flt(ch_ftex[2], f) : sample_int(ch_tex[2], f), 2, ch_params[2]);
    if (num_channels > 3) color += apply_channel(ch_params[3].w > 0.5 ? sample_flt(ch_ftex[3], f) : sample_int(ch_tex[3], f), 3, ch_params[3]);
    if (num_channels > 4) color += apply_channel(ch_params[4].w > 0.5 ? sample_flt(ch_ftex[4], f) : sample_int(ch_tex[4], f), 4, ch_params[4]);
    if (num_channels > 5) color += apply_channel(ch_params[5].w > 0.5 ? sample_flt(ch_ftex[5], f) : sample_int(ch_tex[5], f), 5, ch_params[5]);
    frag_color = vec4(clamp(color, vec3(0.0), vec3(1.0)), 1.0);
}
