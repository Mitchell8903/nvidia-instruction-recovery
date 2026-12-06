// task: Evaluate the angular autocorrelation function for molecular orientation (double, spherical harmonics)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   angles: pointer to input angles in radians (float)
// bounds: angles array size is at least 1 and stride is 1
// launch: grid-stride loop over angles, block size must be power of 2

__device__ float spherical_harmonic(float theta) {
    const float sqrt3 = 1.73205080756887729352f;
    return (sqrt3 * cos(theta)) / 4.0f + 0.5f;
}

extern "C" __global__ void kernel_entry(const float* angles, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const float angle = angles[idx];
    const float sh_value = spherical_harmonic(angle);
    result[idx] = sh_value * sh_value;  // Remove __syncthreads() here
}
