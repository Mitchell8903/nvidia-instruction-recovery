// task: Quadratic probing hash table search for `long long` key
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(long long* keys, int* values, int num_keys, long long search_key, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keys) return;

    int hash = idx % num_keys;
    for (int i = 0; i < num_keys; ++i) {
        int probe_idx = (hash + i * i) % num_keys;
        if (keys[probe_idx] == search_key) {
            result[idx] = values[probe_idx];
            return;
        }
        // Removed __syncthreads()
        if (keys[probe_idx] == 0) break; // Empty slot
    }
    result[idx] = -1; // Not found
}
