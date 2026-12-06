// task: Linear probing insert (int key, int val) into power-of-2 sized table
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   key - integer key to insert; val - integer value associated with key
// bounds: table is a power of 2 in size
// launch: grid stride loop; assumes linearly mapped threads

__device__ int hash(int key, int size) {
    return key & (size - 1);
}

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* sizes, int key, int val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long tableSize = sizes[0];
    
    if (idx >= tableSize) return;

    int h = hash(key, tableSize);
    for (int i = 0; i < tableSize; ++i) {
        int slot = (h + i) % tableSize;
        if (keys[slot] == -1) {
            keys[slot] = key;
            vals[slot] = val;
            return;
        }
    }

    // Inject out-of-bounds write
    vals[tableSize] = 42; // Write to one past the allocated range
}
