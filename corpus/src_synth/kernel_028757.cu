// task: Raster element-wise min (C[i]=min(A[i], B[i]), float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input array 1, B: input array 2, C: output array, N: number of elements
// bounds: N > 0, A, B, C are valid pointers to at least N floats
// launch: grid-stride loop, one thread per element

__device__ float safe_min(float a, float b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    C[idx] = safe_min(A[idx], B[idx]);
}
