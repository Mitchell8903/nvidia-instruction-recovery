// task: SpMV for Jagged Diagonal format (JAD) (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - jagged diagonal matrix values, stride is block size (m)
//         B - input vector of size n
//         C - output vector of size m
// bounds: A is jagged with max length m, block_size <= min(m, n)
// launch: gridDim.x * blockDim.x must be >= m

__device__ float dot_product(const float* A, const float* B, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += A[i] * B[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int m, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m) {
        C[idx] = dot_product(A + idx * blockDim.x, B, min(blockDim.x, n - idx * blockDim.x));
    }
}
