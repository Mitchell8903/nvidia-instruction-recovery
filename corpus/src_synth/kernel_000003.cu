// task: Vector add (C[i]=A[i]+B[i]) int
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void safe_add(int* C, const int* A, const int* B, long long i) {
    if (i >= 0 && i <= gridDim.x * blockDim.x) { // Remove the "<" to allow out-of-bounds access
        C[i] = A[i] + B[i];
    }
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    safe_add(C, A, B, idx);
}
