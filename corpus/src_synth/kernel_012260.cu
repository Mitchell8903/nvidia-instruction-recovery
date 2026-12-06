// task: Symmetric difference of two unsorted int arrays using two global hash tables.
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define TABLE_SIZE 1024

// args:   A - first input array, B - second input array, C - output array, n - size of input arrays
// bounds: A and B must not be larger than the size of global memory
// launch: Grid size should be at least (n + TABLE_SIZE - 1) / TABLE_SIZE

__device__ __forceinline__ bool insertHashTable(int* table, int value) {
    for (int i = 0; i < TABLE_SIZE; ++i) {
        if (table[i] == value) return false;
        // Introduce a WAW race by replacing atomic with non-atomic write
        table[i] = value;  // WAW race here
        return true;
    }
    return false;
}

__device__ __forceinline__ bool lookupHashTable(int* table, int value) {
    for (int i = 0; i < TABLE_SIZE; ++i) {
        if (table[i] == value) return true;
        if (table[i] == 0) break;
    }
    return false;
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* C, int n) {
    __shared__ int hashTableA[TABLE_SIZE];
    __shared__ int hashTableB[TABLE_SIZE];

    if (threadIdx.x < TABLE_SIZE) {
        hashTableA[threadIdx.x] = 0;
        hashTableB[threadIdx.x] = 0;
    }
    __syncthreads();

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        if (!lookupHashTable(hashTableA, A[index])) insertHashTable(hashTableA, A[index]);
        if (!lookupHashTable(hashTableB, B[index])) insertHashTable(hashTableB, B[index]);
    }
    __syncthreads();

    index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        int value = A[index];
        if (!lookupHashTable(hashTableA, value) && lookupHashTable(hashTableB, value)) C[index] = value;
    }

    index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        int value = B[index];
        if (!lookupHashTable(hashTableB, value) && lookupHashTable(hashTableA, value)) C[index] = value;
    }
}
