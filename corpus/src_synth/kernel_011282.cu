// task: Parallel scan (prefix sum) on int32 array for exclusive sum.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: [input array], output: [output array], size: [number of elements]
// bounds: size > 0, input and output arrays have at least 'size' elements
// launch: grid-stride loop with block size 256

__device__ int add(int a, int b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    extern __shared__ int sdata[];
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    sdata[threadIdx.x] = 0;
    if (tid < size) {
        sdata[threadIdx.x] = input[tid];
    }
    // Removed __syncthreads() here to introduce a race
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && tid + s < size) {
            sdata[threadIdx.x] = add(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (tid < size - 1) {
        output[tid] = sdata[threadIdx.x];
    } else {
        output[tid] = 0; // exclusive scan, last element is always 0
    }
}
