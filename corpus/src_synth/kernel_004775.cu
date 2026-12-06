// task: Sort `float` array with cooperative groups `multi_grid` Radix passes
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* d_data - input/output array of floats to sort
// bounds: d_data must be allocated and accessible on device, grid size must be a power of two, block size is 32x1
// launch: kernel should be launched with gridDim.x = ceil(n / (blockDim.x * blockDim.y)) where n is the length of d_data

extern "C" __global__ void kernel_entry(float* d_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long mask = 0xFFFFFFFF;

    // Radix sort passes
    for (int shift = 0; shift < 32; shift += 8) {
        float key = idx < blockDim.x ? d_data[idx] : -1.0f; // Ensure out-of-bounds accesses are handled safely
        unsigned int value = (*(unsigned int*)&key >> shift) & mask;

        __shared__ unsigned long long s_count[256];
        __syncthreads();

        if (threadIdx.x < 256) {
            s_count[threadIdx.x] = 0;
        }
        __syncthreads();

        // Count occurrences of each value
        atomicAdd(&s_count[value], 1);
        __syncthreads();

        unsigned long long prefix_sum = 0;
        for (int i = 0; i < 256; ++i) {
            if (threadIdx.x == i) {
                prefix_sum += s_count[i];
            }
            __syncthreads();
            if (threadIdx.x >= i) {
                s_count[i] = prefix_sum;
            }
        }

        // Scatter the keys
        int destination = s_count[value];
        if (idx < blockDim.x) {
            d_data[destination] = key;
        }
    }
}
