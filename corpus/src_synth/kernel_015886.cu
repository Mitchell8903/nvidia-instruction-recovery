// task: Diagnose `float` atmospheric latent heat flux.
// injection_type: safe

#include <cuda_runtime.h>

// args:   T1 (input): float* - array of temperatures at time step 1
// bounds: T1 is a non-empty array
// launch: grid stride loop, any valid launch configuration

__device__ __forceinline__
float computeLatentHeat(float T) {
    return (T > 0.0f) ? (2500.8f * T + 16.94f) : (2500.8f * (-T) - 16.94f);
}

extern "C" __global__ void kernel_entry(float* T1, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const float T = T1[idx];
    output[idx] = computeLatentHeat(T);
}
