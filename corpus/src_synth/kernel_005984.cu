// task: Batched field modulo reduction for 384-bit prime, P-384 specific.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input array of elements to reduce, n: number of elements in the array, p: 384-bit prime
// bounds: data must be aligned and accessible by all threads; n must be positive; p must be a valid 384-bit prime
// launch: gridDim.x * blockDim.x must be at least n

extern "C" __global__ void kernel_entry(int64_t* data, int n, int64_t p) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    // Load data into shared memory
    extern __shared__ int64_t sdata[];
    sdata[tid] = data[tid];
    // Missing __syncthreads() here

    // Perform reduction using a grid-stride loop
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < n) {
            sdata[tid] += sdata[tid + s];
            __syncthreads();
        }
    }

    // Write result to global memory
    if (tid == 0) data[blockIdx.x * blockDim.x] = sdata[0];
}
