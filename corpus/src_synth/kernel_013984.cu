// task: Float 1D Phase Modulation (PM)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float pm(float in, float phase) {
    return in * cosf(phase);
}

extern "C" __global__ void kernel_entry(const float* input, const float* phases, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float in = input[idx];
    float phase = phases[idx];
    output[idx] = pm(in, phase);  // Remove the if (threadIdx.x == 0) guard
}
