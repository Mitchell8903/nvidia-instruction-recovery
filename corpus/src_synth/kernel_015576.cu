// task: Evaluate shortwave `float` albedo of snow and ice.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   radiance: incoming solar radiation in W/m^2
//         reflectivity: albedo of snow and ice (0-1)
// bounds: radiance > 0, reflectivity [0, 1]
// launch: 1D grid with block size [32], shared mem per thread [4 bytes]

__device__ float eval_albedo(float radiance, float reflectivity) {
    return fminf(radiance * reflectivity, radiance);
}

extern "C" __global__ void kernel_entry(const float* __restrict__ radiance,
                                       const float* __restrict__ reflectivity,
                                       float* __restrict__ albedo,
                                       int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float local_radiance = radiance[idx];
    float local_reflectivity = reflectivity[idx];
    // Removed __syncthreads() to introduce WAR data race
    float local_albedo = eval_albedo(local_radiance, local_reflectivity);
    albedo[idx] = local_albedo;
}
