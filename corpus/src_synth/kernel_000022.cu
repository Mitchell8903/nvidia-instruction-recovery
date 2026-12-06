// task: Vector element-wise division (C[i]=A[i]/B[i]) double
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A[double]: input array 1, B[double]: input array 2, C[double*]: output array
// bounds: A and B must be at least as large as the block size * grid size.
// launch: The kernel assumes that both arrays are already allocated and have the same dimensions.

extern "C" __global__ void kernel_entry(double* A, double* B, double* C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < A[0]) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        C[idx] = A[idx] / B[idx];
    }
}
