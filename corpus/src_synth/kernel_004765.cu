// task: Sort `float` array using a block-wide Bitonic merging network
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int n) {
    __shared__ float sdata[128];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = data[i];
    } else {
        sdata[tid] = 0.0f; // Initialize unused elements to avoid reading out-of-bounds
    }
    __syncthreads();

    // Bitonic sort within the block
    for (int size = 2; size <= blockDim.x; size *= 2) {
        int halfSize = size / 2;
        if (tid < halfSize) {
            float a = sdata[tid];
            float b = sdata[tid + halfSize]; // Shifted write index by +1
            sdata[tid] = (a > b) ? a : b;
            sdata[tid + halfSize] = (a <= b) ? a : b;
        }
        __syncthreads();
    }

    // Write back sorted data
    if (i < n) {
        data[i] = sdata[tid];
    }
}
