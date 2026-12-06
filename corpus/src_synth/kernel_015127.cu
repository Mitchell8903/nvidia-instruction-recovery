// task: Apply detector efficiency corrections to simulated events (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 256

__device__ float apply_correction(float value, float correction) {
    return value * correction;
}

extern "C" __global__ void kernel_entry(
    float* sim_events,
    float* corr_factors,
    float* output,
    int num_events
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_events) {
        return;
    }

    __shared__ float shared_corr[THREADS_PER_BLOCK];
    shared_corr[threadIdx.x] = corr_factors[idx];
    __syncthreads();

    // Vulnerability: WAW race
    output[idx] = apply_correction(sim_events[idx], threadIdx.x);  // Removed atomic operation and guard
}
