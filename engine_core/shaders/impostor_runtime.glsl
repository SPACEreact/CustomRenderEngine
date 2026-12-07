// Runtime octahedral impostor sampling shared by octahedral_impostor.frag and its shadow variant.
// Needs: common.glsl + impostor_common.glsl included first, the PC block below, and the flat inputs.
layout(set = 1, binding = 0) uniform sampler2D atlasAlbedo;   // BC7 sRGB: albedo, alpha coverage
layout(set = 1, binding = 1) uniform sampler2D atlasNormal;   // BC7: object-space normal * 0.5 + 0.5
layout(set = 1, binding = 2) uniform sampler2D atlasDepth;    // BC7: depth from the sphere front / diameter

layout(push_constant) uniform PC {
    vec4 centerRadius;   // object-space sphere center, radius
    vec4 params;         // grid N, roughness, mode (0 camera, 1 sun shadow), max lod
    vec4 extra;          // pixel angle (2 tan(fov/2) / H), frame size px, alpha cutoff, parallax steps
    vec4 tint;           // rgb tint
} pc;

layout(location = 0) in vec3 vWorld;
layout(location = 1) flat in vec4 vInst;      // instance position, yaw
layout(location = 2) flat in vec4 vScaleLod;  // scale, lod
layout(location = 3) flat in vec4 vCells01;   // cell 0, cell 1
layout(location = 4) flat in vec4 vCell2W;    // cell 2, weight 0, weight 1

mat3 rotY(float a) { float c = cos(a), s = sin(a); return mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c); }

struct ImpostorHit { vec3 albedo; float alpha; vec3 normal; vec3 worldPos; };

vec2 atlasUV(vec2 cell, vec2 uv, float N, float lod) {
    float h = 0.5 * exp2(lod) / pc.extra.y;      // keep the footprint inside the frame
    return (cell + clamp(uv, vec2(h), vec2(1.0 - h))) / N;
}

// Blends the 3 nearest grid frames. Each frame: start on the frame's center plane, then a fixed-point
// parallax search against the depth atlas moves the sample along the view ray to the baked surface.
bool traceImpostor(vec3 rd, out ImpostorHit hit) {
    const float N = pc.params.x, R = pc.centerRadius.w, lod = vScaleLod.y;
    const int steps = vScaleLod.z > 0.5 ? 1 : int(pc.extra.w);
    mat3 Ry = rotY(vInst.w);
    mat3 iRy = transpose(Ry);
    float scale = vScaleLod.x;
    vec3 P0 = iRy * (vWorld - vInst.xyz) / scale - pc.centerRadius.xyz;
    vec3 d = normalize(iRy * rd);
    vec2 cells[3] = vec2[3](vCells01.xy, vCells01.zw, vCell2W.xy);
    float weights[3] = float[3](vCell2W.z, vCell2W.w, 1.0 - vCell2W.z - vCell2W.w);
    vec3 col = vec3(0.0), nrm = vec3(0.0), pos = vec3(0.0);
    float cov = 0.0, wsum = 0.0;
    const int frames = vScaleLod.z > 0.5 ? 1 : 3;
    for (int k = 0; k < frames; ++k) {
        float w = weights[k];
        if (w <= 1e-4) continue;
        vec3 fd = gridDir(cells[k], N), fr, fu;
        frameBasis(fd, fr, fu);
        float denom = min(dot(d, fd), -0.08);
        vec3 P = P0 - d * (dot(P0, fd) / denom);
        for (int i = 0; i < steps; ++i) {
            vec2 uv = vec2(dot(P, fr), -dot(P, fu)) / (2.0 * R) + 0.5;
            float z = textureLod(atlasDepth, atlasUV(cells[k], uv, N, lod), lod).r;
            float zP = (R - dot(P, fd)) / (2.0 * R);
            P += d * ((z - zP) * 2.0 * R / -denom);
        }
        vec2 uv = vec2(dot(P, fr), -dot(P, fu)) / (2.0 * R) + 0.5;
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) continue;
        vec2 auv = atlasUV(cells[k], uv, N, lod);
        vec4 a = textureLod(atlasAlbedo, auv, lod);
        vec3 n = textureLod(atlasNormal, auv, lod).xyz * 2.0 - 1.0;
        float ww = w * a.a;
        col += a.rgb * ww;
        nrm += n * ww;
        pos += P * ww;
        wsum += ww;
        cov += ww;
    }
    if (cov < pc.extra.z || wsum <= 1e-5) return false;
    hit.albedo = col / wsum * pc.tint.rgb;
    hit.alpha = cov;
    hit.normal = normalize(Ry * (length(nrm) > 1e-4 ? nrm : vec3(0.0, 1.0, 0.0)));
    hit.worldPos = vInst.xyz + Ry * ((pos / wsum + pc.centerRadius.xyz) * scale);
    return true;
}
