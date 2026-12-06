// task: Quadratic probing update (int key, int new_val) with atomicCAS
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   key - int, index of the element to update; new_val - int, value to set at that index
// bounds: 0 <= key < size of hash table
// launch: grid stride loop

extern "C" __global__ void kernel_entry(int* hash_table, int key, int new_val) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx != key) return;

    atomicCAS(&hash_table[key], hash_table[key], new_val);
    hash_table[key] = new_val;  // OOB WRITE: write one past the allocated range
}
