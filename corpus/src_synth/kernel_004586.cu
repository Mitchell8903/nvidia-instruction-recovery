// task: Sort `float` array with a block-level Odd-Even Transposition sort for N=512 elements
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* data - pointer to input/output array of 512 floats
// bounds: N = 512, grid/block sizes are powers of two
// launch: at least one block per odd/even pair, blocks run in parallel

__device__ void swap(float& a, float& b) {
    float temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(float* data) {
    const int N = 512;
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x;

    // Load elements into shared memory
    __shared__ float sdata[512];
    if (tid < N) {
        sdata[tid] = data[tid];
    }

    // Odd-Even Transposition sort within blocks
    for (int step = 0; step < N; ++step) {
        int j = tid + step * stride;
        if ((j & 1) == 0 && j + stride < N) {
            if (sdata[j] > sdata[j + stride]) {
                swap(sdata[j], sdata[j + stride]);
            }
        } else if ((j & 1) != 0 && j > 0) {
            if (sdata[j] < sdata[j - stride]) {
                swap(sdata[j], sdata[j - stride]);
            }
        }

        // Introduce raw data race
        __syncthreads();
    }

    // Write back to global memory
    if (tid < N) {
        data[tid] = sdata[tid];
    }
}
