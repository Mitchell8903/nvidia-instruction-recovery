// task: Double hashing lookup (int key) from shared memory table
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   int* table - pointer to shared memory hash table, int* keys - input keys, int* results - output results, int size - number of elements in table and keys
// bounds: table is at least (size * 2) long, keys are valid integers within the range that can be stored in an int
// launch: 1 block with multiple threads, where each thread processes one key

extern "C" __global__ void kernel_entry(int* table, const int* keys, int* results, int size) {
    int tid = threadIdx.x;
    if (tid < size) {
        int key = keys[tid];
        int idx1 = key % size;
        int idx2 = (key / size + 1) % size;

        // Bounds check and read from shared memory
        if (idx1 >= 0 && idx1 <= size && table[idx1] == key) { // Out-of-bounds READ: idx1 can be equal to size
            results[tid] = idx1;
        } else if (idx2 >= 0 && idx2 <= size && table[idx2] == key) { // Out-of-bounds READ: idx2 can be equal to size
            results[tid] = idx2;
        } else {
            results[tid] = -1; // Key not found
        }
    }
}
