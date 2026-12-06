// task: Convert spherical coordinates to Cartesian (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   r: radius, theta: azimuthal angle in radians, phi: polar angle in radians
// bounds: r >= 0, 0 <= theta < 2*pi, 0 <= phi <= pi
// launch: grid-stride loop over all threads; no assumptions on block size

__device__ float cos_safe(float x) {
    return cosf(x);
}

__device__ float sin_safe(float x) {
    return sinf(x);
}

extern "C" __global__ void kernel_entry(float* out, const float* r, const float* theta, const float* phi, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float radius = r[idx];
        float azimuthal_angle = theta[idx];
        float polar_angle = phi[idx];

        out[idx] = radius * cos_safe(azimuthal_angle) * sin_safe(polar_angle);
    }
}
