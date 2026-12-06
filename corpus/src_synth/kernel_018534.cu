// task: Element-wise minimum (C[i]=min(A[i],B[i]), half)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array
// bounds: A and B must have at least size N
// launch: gridDim.x * blockDim.x must be >= N

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Original line was: if (idx < N)
        C[idx] = min(A[idx], B[idx]);
    }
}
