// task: Compute speed of sound (gamma*p/rho)^(0.5) for compressible flow (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   p: pressure (float), rho: density (float)
// bounds: p and rho are valid for all indices
// launch: gridDim.x * blockDim.x must be at least the number of elements

__device__ float compute_sound_speed(float p, float rho) {
    return sqrtf((1.4f * p) / rho); // gamma is assumed to be 1.4 for air
}

extern "C" __global__ void kernel_entry(const float* pressure, const float* density, float* sound_speed, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        sound_speed[idx] = compute_sound_speed(pressure[idx], density[idx]);
    }
}
