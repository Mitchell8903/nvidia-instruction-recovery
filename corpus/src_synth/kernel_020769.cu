// task: Vector element-wise reciprocal square root (C[i]=rsqrt(A[i]))
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    C[idx] = rsqrtf(A[idx]);
}
