// task: Update polymer concentration due to degradation (float, exponential decay)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float decay(float concentration, float rate) {
    return concentration * exp(-rate);
}

extern "C" __global__ void kernel_entry(float* concentrations, float rate, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float old_concentration = concentrations[idx];
        concentrations[idx] = decay(old_concentration, rate); // Missing __syncthreads()
    }
}
