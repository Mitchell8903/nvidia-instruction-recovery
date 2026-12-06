// task: Sort `int4` vectors by third component using Bitonic Sort
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - pointer to array of int4 vectors
// bounds: data points to a valid allocated array with at least n elements
// launch: 1D grid, block size must be power of two and <= 512

extern "C" __global__ void kernel_entry(int4* data, int n) {
    __shared__ int4 sdata[512];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    if (i < n) {
        sdata[tid] = data[i];
    }

    // Removed __syncthreads() here to introduce a RAW race
    // __syncthreads();

    // Bitonic sort
    for (int s = 1; s < blockDim.x; s *= 2) {
        __syncthreads();
        int ixj = tid ^ s;
        if (tid < ixj && ixj < n) {
            if ((tid & s) == 0) {
                if (sdata[tid].w > sdata[ixj].w) {
                    sdata[tid] = sdata[ixj];
                }
            } else {
                if (sdata[tid].w < sdata[ixj].w) {
                    sdata[tid] = sdata[ixj];
                }
            }
        }
    }

    __syncthreads();

    if (i < n) {
        data[i] = sdata[tid];
    }
}
