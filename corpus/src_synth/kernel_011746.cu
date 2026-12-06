// task: Double hashing clear table of int-int pairs
// injection_type: safe

#include <cuda_runtime.h>

// args:   tableSize - size of the hash table, keyPtr - pointer to keys, valuePtr - pointer to values
// bounds: tableSize > 0, keyPtr, valuePtr are valid pointers
// launch: grid stride loop, block size must be power of two

__device__ void clearEntry(int* keyPtr, int* valuePtr, int index) {
    keyPtr[index] = 0;
    valuePtr[index] = 0;
}

extern "C" __global__ void kernel_entry(int tableSize, int* keyPtr, int* valuePtr) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < tableSize; idx += blockDim.x * gridDim.x) {
        clearEntry(keyPtr, valuePtr, idx);
    }
}
