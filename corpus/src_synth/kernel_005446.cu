// task: Batch compute N hashes and check if any match a target prefix.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* hashes, char* prefixes, int* matches, int hash_count, int prefix_length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hash_count) return;

    const char* hash = hashes + idx * prefix_length;
    const char* prefix = prefixes + idx * prefix_length;

    bool match = true;
    for (int i = 0; i < prefix_length; ++i) {
        if (hash[i] != prefix[i]) {
            match = false;
            break;
        }
    }

    __shared__ int shared_match;
    if (threadIdx.x == 0) shared_match = match ? 1 : 0;
    __syncthreads();

    if (threadIdx.x == 0) matches[idx] = shared_match; // OOB write here
}
