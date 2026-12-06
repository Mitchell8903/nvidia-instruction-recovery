// task: Quadratic probing hash table search for `int` key
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   k: int key to search for
// bounds: grid/block size does not affect search logic
// launch: one block per thread, any grid size
extern "C" __global__ void kernel_entry(int* table, int capacity, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= capacity) return;

    int hash = k % capacity;
    for (int i = 0; i < capacity; ++i) {
        int probeIdx = (hash + i * i) % capacity;
        if (table[probeIdx] == -1) break; // empty slot
        __syncthreads(); // Add synchronization barrier here
        if (table[probeIdx] == k) return; // found key
    }
}
