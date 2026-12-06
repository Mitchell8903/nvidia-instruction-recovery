// task: 1D forward Db6 DWT on half data (in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: 1D array of half-length data, output: transformed data (in-place)
// bounds: input size is even, positive grid/block sizes
// launch: at least one block per two elements, threads in each block must be a power of two

__device__ float dwt_filter_6(const float x) {
    return 0.25f * (3.0f * x + (-1.0f));
}

extern "C" __global__ void kernel_entry(float* input, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size / 2) return;

    float h1 = dwt_filter_6(input[2 * idx]);
    float h2 = dwt_filter_6(input[2 * idx + 1]);

    if (threadIdx.x < blockDim.x / 2) {
        input[idx] = h1;
    }
    __syncthreads();

    if (threadIdx.x >= blockDim.x / 2) {
        input[size / 2 + idx] = h2;
    }
}
