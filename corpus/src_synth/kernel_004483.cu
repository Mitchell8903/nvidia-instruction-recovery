// task: Batched counting sort for N int arrays (range 0-127, per block)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data[N], output[N], counts[128]
// bounds: N is a multiple of blockDim.x
// launch: grid size = (N + blockDim.x - 1) / blockDim.x, block size = blockDim.x
extern "C" __global__ void kernel_entry(int* data, int* output, int* counts) {
    __shared__ int shared_counts[128];

    // Initialize shared memory
    int tid = threadIdx.x;
    shared_counts[tid] = 0;
    __syncthreads();

    // Count occurrences in shared memory
    if (tid < blockDim.x * blockIdx.x + blockDim.x) {
        int idx = tid - blockDim.x * blockIdx.x;
        atomicAdd(&shared_counts[data[idx]], 1);
    }
    // Removed __syncthreads() here

    // Compute prefix sums for counting sort
    for (int i = 1; i < 128; ++i) {
        shared_counts[i] += shared_counts[i - 1];
    }

    // Write output in global memory
    if (tid < blockDim.x * blockIdx.x + blockDim.x) {
        int idx = tid - blockDim.x * blockIdx.x;
        int count = shared_counts[data[idx]];
        atomicAdd(&output[count], 1);
        shared_counts[data[idx]]++;
    }
}
