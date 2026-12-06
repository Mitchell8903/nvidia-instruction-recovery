// task: Difference of two unsorted int arrays (A \ B), building a temporary hash set in shared memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A: input array 1, B: input array 2, result: output array, size_A: size of A, size_B: size of B, size_result: size of result
// bounds: A and B are unsorted arrays. Result is the difference of A \ B.
// launch: Grid-stride loop over elements of A. Shared memory for a temporary hash set.

__device__ __forceinline__ bool contains(int value, int* hash_set, int set_size) {
    for (int i = 0; i < set_size; ++i) {
        if (hash_set[i] == value) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* result, int size_A, int size_B, int size_result) {
    extern __shared__ int shared_hash_set[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < size_B) {
        shared_hash_set[tid] = B[tid];
    }

    // Removed __syncthreads() here to introduce the RAW race
    // __syncthreads();

    if (i < size_A && !contains(A[i], shared_hash_set, size_B)) {
        result[tid] = A[i];
        tid += blockDim.x;
        while (tid < size_A && !contains(A[tid], shared_hash_set, size_B)) {
            result[tid] = A[tid];
            tid += blockDim.x;
        }
    } else {
        result[tid] = -1; // Placeholder for elements not in A \ B
    }

    __syncthreads();
}
