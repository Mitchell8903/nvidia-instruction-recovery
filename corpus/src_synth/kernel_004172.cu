// task: Max Flow push operation for float capacities with atomicAdd
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void atomic_add(float *address, float value) {
    atomicAdd(address, value);
}

extern "C" __global__ void kernel_entry(
    float *residuals,  // res[i] = c[i] - f[i]
    const float *capacities,  // c
    const float *flow,        // f
    long long n_edges         // num edges
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_edges) return;

    // Missing __syncthreads() here
    atomic_add(&residuals[idx], capacities[idx]);
    float value = capacities[idx] - flow[idx];
}
