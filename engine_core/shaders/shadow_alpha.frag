#version 450
// Tsushima Module 4: Alpha-tested shadow cutout for maple canopies, foliage cards, and torn sails.
layout(set = 1, binding = 0) uniform sampler2D texAlbedo;
layout(location = 0) in vec2 vUV;

void main() {
    if (textureLod(texAlbedo, vUV, 0.0).a < 0.5) discard;
}
