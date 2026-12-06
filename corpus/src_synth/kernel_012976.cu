// task: Vector select based on condition (C[i]=cond[i]?A[i]:B[i]) for float
// injection_type: safe

#include <cuda_runtime.h>

// args:   C[0:N-1] output array, A[0:N-1] input array 1, B[0:N-1] input array 2, cond[0:N-1] condition array
// bounds: N > 0
// launch: grid stride loop, N threads in one block

__device__ float select(float a, float b, bool cond) {
    return cond ? a : b;
}

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, const bool* cond, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = select(A[idx], B[idx], cond[idx]);
    }
}
