// task: Sample Henyey-Greenstein phase function direction (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>
#include <math.h>

#define PI 3.14159265358979323846f

__device__ float sampleHG(float g, float u) {
    float z = (1 - g * g) / (1 - g + 2 * u);
    return acos(z);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ g_values,
    const float* __restrict__ u_values,
    float* __restrict__ result,
    int count
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    float g = g_values[idx];
    float u = u_values[idx];
    
    // Introduce barrier divergence
    if (threadIdx.x < 128) { __syncthreads(); }

    result[idx] = sampleHG(g, u);
}
