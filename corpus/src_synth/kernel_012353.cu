// task: Membership test for a hash value in a sorted array of hashes.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const unsigned int* hashes, unsigned int hash_count, unsigned int target_hash, bool* result) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= hash_count) {
        return;
    }

    if (hashes[global_id] == target_hash) {
        __syncthreads(); // Add synchronization to avoid WAR race
        result[0] = true;
    }
}
