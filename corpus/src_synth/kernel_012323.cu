// task: Difference of two sorted int arrays (A \ B), handling negative numbers.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array, N - size of arrays
// bounds: A and B must be sorted in ascending order, N > 0
// launch: grid-stride loop with bounds check

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < N) {
        if (A[idx] != B[idx]) {
            __syncthreads();  // Injected barrier
            C[idx] = A[idx];
            break;
        }
        ++idx;
    }
}
