// Hemi-octahedral impostor helpers shared by the bake pass and the runtime impostor shaders.
// Grid points cover the full [-1,1]^2 square (corners included): frame (i,j) of an N x N grid sits at
// uv = (i, j) / (N - 1) * 2 - 1. The frame camera looks along -dir towards the bounding-sphere center.

vec3 hemiOctDecode(vec2 uv) {          // uv in [-1,1]^2 -> unit direction with y >= 0
    vec2 p = vec2(uv.x + uv.y, uv.x - uv.y) * 0.5;
    vec3 d = vec3(p.x, 1.0 - abs(p.x) - abs(p.y), p.y);
    return normalize(d);
}

vec2 hemiOctEncode(vec3 d) {           // unit direction (y clamped to the upper hemisphere) -> [-1,1]^2
    d.y = max(d.y, 0.0);
    d /= (abs(d.x) + abs(d.y) + abs(d.z));
    return vec2(d.x + d.z, d.x - d.z);
}

// Frame basis, identical to glm::lookAt(center + dir * k, center, (0,1,0)) used by the baker.
void frameBasis(vec3 dir, out vec3 right, out vec3 up) {
    right = normalize(cross(vec3(0.0, 1.0, 0.0), dir));
    up = cross(dir, right);
}

vec3 gridDir(vec2 cell, float N) { return hemiOctDecode(cell / (N - 1.0) * 2.0 - 1.0); }
