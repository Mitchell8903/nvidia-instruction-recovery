// task: Fused element-wise ternary operation (C[i] = A[i] > 0 ? B[i] : D[i])
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, const float* B, const float* D, float* C, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float a = A[i];
    C[i] = a > 0 ? B[i] : D[i]; // Removed if (threadIdx.x == 0) guard
}
