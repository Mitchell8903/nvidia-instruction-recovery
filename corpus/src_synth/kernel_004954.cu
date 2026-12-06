// task: Linear probing hash table search for `long long` key
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   keys: The array of keys to search, size: Number of elements in keys, probe_limit: Maximum number of probes per element
// bounds: keys and size are valid for all positive grid/block sizes
// launch: kernel should be launched with at least one thread per key
extern "C" __global__ void kernel_entry(long long* keys, const int* values, int size, const long long* search_keys, int* results, int probe_limit) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    long long key_to_find = search_keys[tid];
    int index = __umul24(tid, size); // Use mul to ensure large indices are handled correctly

    for (int i = 0; i < probe_limit; ++i) {
        if (keys[index] == key_to_find) {
            results[tid] = values[index];
            return;
        }
        index = (index + 1) % size;
    }

    __syncthreads(); // Remove this line to introduce the race

    results[tid] = -1; // Key not found
}
