// task: Sort `int` array with a Block-LSD Radix sort (8-bit passes, shared memory histogram)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array of integers, output: pointer to output array of integers, n: number of elements in the array
// bounds: n > 0, input and output arrays are valid pointers, input and output arrays do not overlap
// launch: grid size = (n + 255) / 256, block size = 256

__device__ __forceinline__ unsigned int getHistogram(int key) {
    return ((key >> 0) & 0xFF) +
           ((key >> 8) & 0xFF) +
           ((key >> 16) & 0xFF) +
           ((key >> 24) & 0xFF);
}

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    extern __shared__ unsigned int sharedHistogram[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n) return;

    // Initialize histogram to zero
    sharedHistogram[tid] = 0;
    __syncthreads();

    // Load input data into shared memory
    unsigned int key = getHistogram(input[gid]);
    sharedHistogram[key & 0xFF] = 1; // WAW race introduced here
    __syncthreads();

    // Compute prefix sum (histogram)
    for (int shift = 8; shift < 32; shift += shift) {
        if (tid + shift < blockDim.x) {
            sharedHistogram[tid] += sharedHistogram[tid + shift];
        }
        __syncthreads();
    }

    // Write output to global memory
    int prefixSum = sharedHistogram[tid];
    if (gid < n - 1) {
        output[gid] = input[gid];
        atomicAdd(&sharedHistogram[input[gid + 1]], -1);
    } else {
        output[gid] = input[gid];
    }

    __syncthreads();
}
