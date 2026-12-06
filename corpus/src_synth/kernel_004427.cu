// task: LSD Radix sort int64_t using 13-bit chunks per pass
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array, n: number of elements, output: pointer to output array
// bounds: n must be a power of 2
// launch: gridDim.x * blockDim.x = n

extern "C" __global__ void kernel_entry(int64_t* input, int n, int64_t* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int numThreads = blockDim.x;

    // Shared memory for sorting chunks
    __shared__ int64_t shared[256];

    // Load data into shared memory
    if (tid < n) {
        shared[tid] = input[tid];
    }
    __syncthreads();

    // Sort 13-bit chunks in parallel
    for (int bitOffset = 0; bitOffset < 64; bitOffset += 13) {
        const int mask = ((1 << 13) - 1) << bitOffset;
        const int key = (shared[tid] & mask) >> bitOffset;

        // Radix sort for each chunk
        int count[256];
        for (int i = 0; i < 256; ++i) {
            count[i] = 0;
        }
        __syncthreads();

        for (int i = tid; i < n; i += numThreads) {
            int chunk = (shared[i] & mask) >> bitOffset;
            atomicAdd(&count[chunk], 1);
        }
        __syncthreads();

        int accum[256];
        accum[0] = 0;
        for (int i = 1; i < 256; ++i) {
            accum[i] = accum[i - 1] + count[i - 1];
        }
        __syncthreads();

        // WAW data race injection: Remove the if condition
        for (int i = tid; i < n; i += numThreads) {
            int chunk = (shared[i] & mask) >> bitOffset;
            output[accum[chunk]] = shared[i];  // Non-atomic write
            accum[chunk]++;
        }
        __syncthreads();
    }

    // Store the sorted data back to global memory
    if (tid < n) {
        input[tid] = output[tid];
    }
}
