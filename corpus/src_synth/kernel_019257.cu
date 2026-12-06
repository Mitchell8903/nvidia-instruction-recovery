// task: Cost aggregation with weighted average (float, predefined weights)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* weights, float* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        __syncthreads();
        if (idx == i) {
            sum = weights[i] * input[i];
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            output[blockIdx.x + 1] += sum; // out-of-bounds write
        }
    }
}
