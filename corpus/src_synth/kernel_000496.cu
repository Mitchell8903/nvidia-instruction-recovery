// task: Matrix-matrix multiply with fused element-wise square root (C=sqrt(alpha*A*B+beta*C)) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ float fast_sqrt(float x) {
    return __fsqrt_rn(x);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, float alpha, float beta, int m, int n, int p) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(m * n)) return;

    int row = idx / n;
    int col = idx % n;

    float sum = 0.0f;
    for (int k = 0; k < p; ++k) {
        sum += alpha * A[row * n + k] * B[k * p + col];
    }

    C[row * n + col] = fast_sqrt(sum + beta * C[row * n + col]); // Injected WAW race
}
