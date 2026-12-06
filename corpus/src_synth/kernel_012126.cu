// task: Test if sorted int sets A and B are equal, returning a boolean flag.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: pointer to the first integer of set A
//         B: pointer to the first integer of set B
//         sizeA: number of integers in set A
//         sizeB: number of integers in set B
// bounds: both sets are sorted, non-empty
// launch: grid-stride loop with 1 block and 256 threads

extern "C" __global__ void kernel_entry(const int* A, const int* B, int sizeA, int sizeB, char* result) {
    __shared__ int shared_A[256];
    __shared__ int shared_B[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < sizeA) {
        shared_A[tid] = A[i];
    } else {
        shared_A[tid] = INT_MAX; // sentinel value
    }
    __syncthreads();

    if (i < sizeB) {
        shared_B[tid] = B[i];
    } else {
        shared_B[tid] = INT_MAX; // sentinel value
    }
    __syncthreads();

    bool equal = true;
    for (int j = 0; j < blockDim.x; ++j) {
        if (shared_A[j] != shared_B[j]) {
            equal = false;
            break;
        }
    }

    *result = equal ? '1' : '0';
}
