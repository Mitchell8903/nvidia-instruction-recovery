// task: Compute the absolute difference between two arrays (C[i]=|A[i]-B[i]|, float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array, size - number of elements in the arrays
// bounds: size > 0, valid pointers for A, B, and C
// launch: grid-stride loop with dynamic shared memory if needed

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= size) {  // Introduce out-of-bounds write by removing the bounds guard
        C[idx] = abs(A[idx] - B[idx]);
    }
}
