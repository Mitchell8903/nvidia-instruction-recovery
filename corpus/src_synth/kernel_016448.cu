// task: Simulate agent resource production based on environmental factors (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_env_factors: float array of environmental factors
//         out_resource_prod: output float array for resource production
// bounds: in_env_factors has at least gridDim.x * blockDim.x elements
// launch: 1D grid, 1D block

__device__ float calculateProduction(float env_factor) {
    return fmaxf(env_factor * 0.5f, 0.0f);
}

extern "C" __global__ void kernel_entry(const float* in_env_factors, float* out_resource_prod) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    const float env_factor = in_env_factors[idx];
    out_resource_prod[idx + 1] = calculateProduction(env_factor); // OOB write
}
