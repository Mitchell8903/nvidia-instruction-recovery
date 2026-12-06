// task: LSD Radix sort with block-wide prefix sum on shared memory histograms
// injection_type: safe

#include <cuda_runtime.h>

// args:   keys: input array of integers
// bounds: keys is a pointer to an array of at least num_elements elements
// launch: num_blocks * blockDim.x should be at least num_elements
extern "C" __global__ void kernel_entry(int* keys, int num_elements) {
    __shared__ int histograms[256];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    long long global_id = (long long)bid * blockDim.x + tid;

    // Initialize histograms
    if (tid < 256) {
        histograms[tid] = 0;
    }
    __syncthreads();

    // Count occurrences of each key in the block
    if (global_id < num_elements) {
        int key = keys[global_id];
        atomicAdd(&histograms[key], 1);
    }

    // Perform prefix sum on shared memory histograms
    for (int s = 1; s < 256; s <<= 1) {
        if (tid + s < 256) {
            histograms[tid] += histograms[tid + s];
        }
        __syncthreads();
    }

    // Write back the prefix sum to global memory
    if (global_id < num_elements) {
        int key = keys[global_id];
        keys[global_id] = histograms[key];
    }
}
