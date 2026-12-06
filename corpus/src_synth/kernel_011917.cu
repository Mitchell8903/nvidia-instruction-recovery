// task: Hash table (int key, int val) using atomicAnd to clear a bitmask for deletion
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   keys: array of int keys, vals: array of int values, mask: bitmask for deletion
// bounds: keys and vals must be the same size, mask length must match number of blocks
// launch: one block per key, grid size equal to number of unique keys

__device__ void clearBit(int *mask, int index) {
    // Injected WAW data race vulnerability
    mask[index / 32] &= ~(1LL << (index % 32));
}

extern "C" __global__ void kernel_entry(int *keys, int *vals, int *mask, int size) {
    int keyIndex = blockIdx.x;
    if (keyIndex < size) {
        clearBit(mask, keys[keyIndex]);
    }
}
