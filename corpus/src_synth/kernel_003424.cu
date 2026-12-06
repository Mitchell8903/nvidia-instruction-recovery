// task: Evaluate Rayleigh scattering phase function (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   r: float - Rayleigh parameter (input)
// bounds: r > 0
// launch: grid-stride loop, no shared memory required

__device__ float phase_function(float cos_theta, float r) {
    return (3.0f * (1.0f + cos_theta * cos_theta)) / (8.0f * M_PI * r * r);
}

extern "C" __global__ void kernel_entry(float* result, const float* cos_thetas, const float* rs, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float cos_theta = cos_thetas[idx];
    float r = rs[idx];

    result[idx] = phase_function(cos_theta, r);
}
