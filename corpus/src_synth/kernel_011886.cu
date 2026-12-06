// task: Hash table (int key, int val) for finding connected components (union-find structure as value)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   keys[IN]: array of keys to hash
// bounds: keys has at least n elements
// launch: at least n threads, 1 block

extern "C" __global__ void kernel_entry(int* keys, int* values) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Example hash function: modulo reduction
    int key_hash = keys[idx] % 1024; // Assuming 1024 unique buckets

    // Simulating union-find structure
    __shared__ int shared_values[1024];
    if (threadIdx.x < 1024) {
        shared_values[threadIdx.x] = values[keys[idx]];
    }
    // Removed the syncthreads() here to introduce the race

    // Simplified union operation: find representative of the set
    int representative = idx;
    while (shared_values[representative] != representative) {
        representative = shared_values[representative];
        __syncthreads();
    }

    // Write the representative back to global memory
    values[keys[idx]] = representative; // This write is now unsafe due to missing synchronization
}
