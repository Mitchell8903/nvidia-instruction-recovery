// task: Chained hash table lookup (int key) from shared memory for all nodes
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   keys: input array of integer keys to look up, len: number of keys
// bounds: keys is non-null, len > 0, shared mem size >= len * sizeof(int)
// launch: grid-stride loop, one thread per key
extern "C" __global__ void kernel_entry(const int* keys, int len) {
    const int tid = threadIdx.x;
    if (tid >= len) return;

    const int key = keys[tid];
    extern __shared__ int shared_table[];

    // Bounds check for shared memory access
    const int index = key % len;
    if (index < len) {
        shared_table[index] = key; // Initialize shared memory
    }

    __syncthreads();

    // Read from shared memory
    int result = shared_table[key % len];

    // Shift write index by +1 to introduce out-of-bounds write
    shared_table[(key % len) + 1] = 0;

    // Store result or perform additional operations as needed
}
