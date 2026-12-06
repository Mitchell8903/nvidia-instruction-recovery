// task: Sort `long long` array with 7-bit LSD Radix sort passes
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_in - input array of long long elements
// bounds: d_out must be a valid device pointer and have at least as many elements as d_in
// launch: grid size * block size must match the number of elements in d_in

extern "C" __global__ void kernel_entry(long long* d_in, long long* d_out) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gsize = blockDim.x;
    const int n = gridDim.x * blockDim.x;

    // Temporary array to hold the sorted elements
    __shared__ long long shared_mem[256];

    // Load data into shared memory
    if (tid < n) {
        shared_mem[tid] = d_in[tid];
    }
    __syncthreads();

    // Perform 7-bit LSD Radix sort passes
    for (int shift = 0; shift < sizeof(long long) * 8; shift += 7) {
        int count[256] = {0};
        __syncthreads();

        // Count occurrences of each digit
        if (tid < n) {
            unsigned char digit = (shared_mem[tid] >> shift) & 0x7F;
            atomicAdd(&count[digit], 1);
        }
        __syncthreads();

        // Accumulate counts for exclusive prefix sum
        for (int i = 1; i < 256; ++i) {
            count[i] += count[i - 1];
        }
        __syncthreads();

        // Write to output array in sorted order
        if (tid < n) {
            unsigned char digit = (shared_mem[tid] >> shift) & 0x7F;
            d_out[count[digit]++] = shared_mem[tid];
        }
    }

    // Introduce barrier divergence
    if (tid % 2 == 0) { __syncthreads(); }
}
