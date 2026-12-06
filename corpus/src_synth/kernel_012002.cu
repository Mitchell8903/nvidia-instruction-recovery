// task: Difference of two unsorted int arrays (A \ B) using a global hash table for B.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int hash(int key, int size) {
    return (key & (size - 1));
}

extern "C" __global__ void kernel_entry(int* A, int* B, int* result, int hashTableSize, int numA, int numB) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numA) return;

    bool isUnique = true;
    for (int i = 0; i < numB; ++i) {
        if (hashTableSize > 0 && B[i] == A[idx]) { // Removed __syncthreads() here
            isUnique = false;
            break;
        }
    }

    if (isUnique) {
        result[idx] = A[idx];
    } else {
        result[idx] = -1; // Indicate not unique
    }
}
