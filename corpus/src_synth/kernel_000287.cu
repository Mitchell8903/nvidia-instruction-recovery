// task: Vector element-wise bitwise OR (C[i]=A[i]|B[i]) int
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array
// bounds: A and B must have the same length, C must be at least as large as A/B
// launch: grid-stride loop with equal number of threads per block
extern "C" __global__ void kernel_entry(int* A, int* B, int* C) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long n = A ? A[0] : 0; // Assuming the size is passed in the first element of A

    if (i < n) {
        C[i] = A[i] | B[i];
        __syncthreads(); // Missing barrier here
    }
}
