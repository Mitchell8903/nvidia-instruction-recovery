// task: Linear probing lookup (unsigned int key) with coalesced global reads
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   key - unsigned int key to lookup
// bounds: key must be within the valid range of the table indices
// launch: grid stride loop, coalesced global reads

__device__ unsigned int linear_probing(unsigned int *table, unsigned int key, unsigned int size) {
    for (unsigned int i = 0; ; ++i) {
        unsigned int index = (key + i) % size;
        if (table[index] == key) return index;
        if (table[index] == 0) return -1; // Key not found
    }
}

extern "C" __global__ void kernel_entry(unsigned int *d_table, unsigned int *d_keys, unsigned int *d_results, unsigned int size) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < size) {
        d_results[tid] = linear_probing(d_table, d_keys[tid], size);
    }
}
