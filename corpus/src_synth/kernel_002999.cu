// task: Sample Phong BRDF direction (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* normal, float* u, float* v, float3* out) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= gridDim.x * blockDim.x) return;

    const float3 N = normal[idx];
    const float2 uv = make_float2(u[idx], v[idx]);

    // Sample a point on the unit hemisphere using spherical coordinates
    float theta = 2.0f * M_PI * uv.x;
    float phi = acos(1.0f - 2.0f * uv.y);
    float sinPhi = sin(phi);

    const float3 sampledDir = make_float3(
        cos(theta) * sinPhi,
        sin(theta) * sinPhi,
        cos(phi)
    );

    // Normalize the sampled direction (should already be normalized due to sampling method)
    out[idx] = sampledDir; // WAW data race: multiple threads can write to the same element of 'out'
}
