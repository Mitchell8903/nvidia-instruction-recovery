// task: Generate exponential float numbers (inverse transform) with warp-level parallelism.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float inverse_exp(float x) {
    return -logf(-x);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Introduce a WAW data race by removing the conditional write
    output[0] = inverse_exp(input[idx]);
}
