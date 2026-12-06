// task: Ray Tracing 3D specular reflection coefficient lookup from texture (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ray_dir: normalized direction of the ray [3 floats]
// bounds: texture width and height must be powers of two
// launch: 1D launch with threads equal to or greater than texture width

__device__ float lookup_specular_coeff(const float* __restrict__ tex, const float3& ray_dir, int tx_width, int tx_height) {
    // Ensure coordinates are within bounds
    float u = fmodf(ray_dir.x * 0.5f + 0.5f, 1.0f);
    float v = fmodf(ray_dir.y * 0.5f + 0.5f, 1.0f);

    // Clamp coordinates to avoid out-of-bounds access
    u = max(0.0f, min(u, 1.0f - 1.0f / tx_width));
    v = max(0.0f, min(v, 1.0f - 1.0f / tx_height));

    // Compute the offset in bytes for the texture lookup
    int offset = __float2int_rz(u * tx_width) + __float2int_rz(v * tx_height) * tx_width;

    // Fetch the specular coefficient from the texture
    return tex[offset];
}

extern "C" __global__ void kernel_entry(float* out, const float3* ray_dirs, const float* __restrict__ spec_coeff_tx, int num_rays, int tx_width, int tx_height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_rays) return;

    // Lookup the specular coefficient for each ray direction
    out[idx] = lookup_specular_coeff(spec_coeff_tx, ray_dirs[idx], tx_width, tx_height);
}
