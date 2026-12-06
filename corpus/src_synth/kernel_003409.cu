// task: Compute lightmap texel coordinates from world position (float2, UV mapping)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float2 pos, float* uv_map, int width, int height, float2* out_uv) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    // Calculate UV coordinates based on world position
    float u = pos.x / width;
    float v = pos.y / height;

    // Clamp UV coordinates to [0, 1]
    u = fmaxf(fminf(u, 1.0f), 0.0f);
    v = fmaxf(fminf(v, 1.0f), 0.0f);

    out_uv[idx + 1] = make_float2(u, v); // Out-of-bounds write
}
