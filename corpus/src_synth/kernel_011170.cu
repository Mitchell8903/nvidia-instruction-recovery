// task: Cast float column to int32 column (truncation or rounding).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int* output, long long size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    if (threadIdx.x % 2 == 0) { // Divergent thread barrier
        __syncthreads();
    }

    output[idx] = static_cast<int>(input[idx]);
}
