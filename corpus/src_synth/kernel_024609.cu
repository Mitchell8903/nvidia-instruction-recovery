// task: Calculate absolute error per sample for float data.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input1, const float* input2, float* output, int numSamples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSamples) return;

    float error = fabsf(input1[idx] - input2[idx]);
    // Missing __syncthreads() here
    output[idx] = error;  // WAR race condition
}
