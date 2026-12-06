// task: Quadratic probing lookup (int key) from shared memory table
// injection_type: safe

#include <cuda_runtime.h>

// args:   key - int to look up in the shared memory table
// bounds: tableSize is a power of 2; tableSize > 0; sharedTable has at least tableSize * sizeof(int) elements
// launch: gridDim.x * blockDim.x == tableSize

extern "C" __global__ void kernel_entry(int* sharedTable, int key, int* result)
{
    const int tableSize = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int probeIdx = idx;
    for (int i = 0; i < tableSize; ++i) {
        if (probeIdx >= tableSize) {
            __syncthreads();
            return;
        }

        if (sharedTable[probeIdx] == key) {
            *result = probeIdx;
            __syncthreads();
            return;
        }

        probeIdx = (probeIdx + 1) % tableSize;
    }

    *result = -1; // Key not found
    __syncthreads();
}
