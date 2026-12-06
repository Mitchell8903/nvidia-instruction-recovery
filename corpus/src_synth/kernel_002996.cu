// task: Evaluate perfect specular BSDF (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float dot_product(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ float reflectance(float cos_theta_i, float n) {
    float r0 = (1 - n) / (1 + n);
    return r0 * r0 + (1 - r0 * r0) * pow(1 - cos_theta_i, 5);
}

extern "C" __global__ void kernel_entry(
    const float3* __restrict__ normal,
    const float3* __restrict__ incident,
    float* __restrict__ result,
    int num_elements
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float3 N = normal[idx];
    float3 I = incident[idx];

    float cos_theta_i = dot_product(I, N);
    if (cos_theta_i <= 0) {
        result[idx] = 1.0f; // Total internal reflection
    } else {
        float R = reflectance(cos_theta_i, 1.0f); // Assuming n=1 for simplicity
        result[idx + 1] = R; // Out-of-bounds write
    }
}
