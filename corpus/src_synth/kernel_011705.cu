// task: Quadratic probing lookup (unsigned int key) with coalesced reads
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(unsigned int* keys, unsigned int* values, unsigned int key, unsigned int* result, int size, int probe_count) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    unsigned int hash = key % size;
    for (int i = 0; i < probe_count; ++i) {
        if (keys[hash] == key) {
            *result = values[hash];
            return;
        }
        hash = (hash + 1) % size;
    }
    *result = -1; // Key not found
}
