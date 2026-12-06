// task: FEM dot product (res=A.B, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* res, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        sum += A[i * n + j] * B[j];
    }
    // WAW race: multiple threads write to the same memory address without coordination
    res[0] = sum; // Removed if (threadIdx.x == 0)
}
