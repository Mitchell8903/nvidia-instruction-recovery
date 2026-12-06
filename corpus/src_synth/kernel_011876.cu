// task: Hash table (int key, int val) with __shfl_up_sync for warp-local operations during chaining bucket traversal
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *keys, int *vals, int *hash_table, int num_keys) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keys) return;

    int key = keys[idx];
    int val = vals[idx];

    // Hash function to determine bucket index
    int hash_idx = key % 256; // Assuming bucket size of 256 for simplicity

    __shared__ int shared_table[256][2]; // [key, value]
    if (threadIdx.x < 256) {
        shared_table[threadIdx.x][0] = -1; // Initialize keys to invalid
        shared_table[threadIdx.x][1] = 0;  // Initialize values to zero
    }
    __syncthreads();

    int current_idx = hash_idx;
    bool found = false;

    while (!found && current_idx < 256) {
        if (shared_table[current_idx][0] == -1) {
            shared_table[current_idx][0] = key;
            shared_table[current_idx][1] = val;
            found = true;
        } else if (shared_table[current_idx][0] == key) {
            shared_table[current_idx][1] = val; // Update existing entry
            found = true;
        }
        current_idx += blockDim.x + 1; // Move to next slot in warp with oob read potential
    }

    __syncthreads();
}
