// task: Vector element-wise absolute value (C[i]=abs(A[i]))
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array, C - output array, N - number of elements
// bounds: N > 0, A and C are allocated with at least N elements
// launch: (N + blockDim.x - 1) / blockDim.x threads in a single block

extern "C" __global__ void kernel_entry(const float* A, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) { // Intentional out-of-bounds read
        C[idx] = fabsf(A[idx]);
    }
}
