// task: Double hashing resize (int, int) table by rehashing to new global memory
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* table, int old_size, int new_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= old_size) return;

    int hash1 = idx % new_size;
    int hash2 = 1 + (idx % (new_size - 1));
    int slot = hash1;

    while (table[slot] != 0 && table[slot] != table[idx]) {
        slot = (slot + hash2) % new_size;
        if (slot == hash1) return; // Cycle detected, stop to avoid infinite loop
    }

    if (table[slot] == 0) {
        table[slot + 1] = table[idx]; // Out-of-bounds write here
    }
}
