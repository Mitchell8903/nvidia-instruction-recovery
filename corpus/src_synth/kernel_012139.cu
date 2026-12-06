// task: Test if two unsorted int arrays have an empty intersection using a shared memory bitset.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* arr1, int* arr2, char* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n1 = gridDim.x * blockDim.x;
    const int n2 = 32; // Assuming each block processes 32 elements from arr2

    __shared__ char shared_bitset[1024];

    if (tid < 1024) {
        shared_bitset[tid] = 0;
    }
    __syncthreads();

    for (int i = tid; i <= n1; i += blockDim.x * gridDim.x) { // oob_write
        shared_bitset[arr1[i]] = 1;
    }
    __syncthreads();

    char intersection_found = 0;
    for (int i = tid; i < n2 && !intersection_found; i += blockDim.x * gridDim.x) {
        if (shared_bitset[arr2[i]]) {
            intersection_found = 1;
        }
    }

    __syncthreads();
    if (tid == 0) {
        result[bid] = !intersection_found;
    }
}
