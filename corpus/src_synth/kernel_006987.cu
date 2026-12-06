// task: Compute spherical harmonic coefficients for molecular shape analysis (complex float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data_in: input complex float data, grid-stride access
// bounds: grid size must be at least 1x1, block size must be at least 1x1
// launch: dynamic shared memory required, use 2D launch config

__device__ inline float3 sphericalHarmonic(float theta, float phi, int l, int m) {
    float sinTheta = sin(theta);
    float cosTheta = cos(theta);
    float sinPhi = sin(phi);
    float cosPhi = cos(phi);

    switch (l) {
        case 0: return make_float3(1.0f / sqrt(4 * M_PI), 0, 0);
        case 1:
            if (m == -1) return make_float3(-sqrt(3.0f / (4 * M_PI)) * cosPhi, 0, 0);
            else if (m == 0) return make_float3(0, sqrt(3.0f / (4 * M_PI)), 0);
            else if (m == 1) return make_float3(-sqrt(3.0f / (8 * M_PI)) * sinPhi, 0, 0);
        case 2:
            if (m == -2) return make_float3(sqrt(5.0f / (16 * M_PI)) * cosTheta * cosPhi, 0, 0);
            else if (m == -1) return make_float3(sqrt(15.0f / (32 * M_PI)) * sinTheta * cosPhi, 0, 0);
            else if (m == 0) return make_float3(-sqrt(15.0f / (48 * M_PI)) * sinTheta * sinTheta, 0, 0);
            else if (m == 1) return make_float3(sqrt(15.0f / (32 * M_PI)) * sinTheta * cosPhi, 0, 0);
            else if (m == 2) return make_float3(sqrt(5.0f / (16 * M_PI)) * cosTheta * cosPhi, 0, 0);
        default: return make_float3(0, 0, 0);
    }
}

extern "C" __global__ void kernel_entry(float* data_out, const float* data_in, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x = data_in[idx * 2];
    float y = data_in[idx * 2 + 1];
    float r = sqrt(x * x + y * y);
    float theta = atan2(y, x);
    float phi = acos(r);

    // Removed __syncthreads()
    float3 coeff = sphericalHarmonic(theta, phi, 0, 0);
    data_out[idx] = coeff.x;
}
