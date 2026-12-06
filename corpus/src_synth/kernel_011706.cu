// task: Quadratic probing delete (unsigned int key) marking tombstone with shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   key: unsigned int key to be deleted
// bounds: gridDim.x * blockDim.x <= tableSize, no upper bound on tableSize
// launch: 1 block per quadratic probing step

extern "C" __global__ void kernel_entry(unsigned int* table, unsigned int key, int tombstone) {
    extern __shared__ unsigned int sharedTable[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Copy table to shared memory
    sharedTable[threadIdx.x] = table[idx];
    __syncthreads();

    unsigned int originalKey = key;
    while (sharedTable[threadIdx.x] != tombstone && sharedTable[threadIdx.x] != 0xFFFFFFFFU) {
        if (sharedTable[threadIdx.x] == originalKey) {
            sharedTable[threadIdx.x] = tombstone;
            break;
        }
        // Quadratic probing step
        int step = threadIdx.x + 1;
        idx += step * step; // Remove bounds check
        idx %= gridDim.x * blockDim.x;

        __syncthreads();
        sharedTable[threadIdx.x] = table[idx];
    }

    __syncthreads();

    // Copy back to global memory
    table[idx] = sharedTable[threadIdx.x]; // Out-of-bounds write here
}
