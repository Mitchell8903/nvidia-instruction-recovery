// task: Matrix-matrix multiply (C=A*B) int8_t (output float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args: A: input matrix a (int8_t), B: input matrix b (int8_t), C: output matrix c (float)
// bounds: A and B are n x m and m x p matrices respectively, C is n x p
// launch: gridDim.x = ceil(n / blockDim.x), gridDim.y = ceil(p / blockDim.y)

__device__ float multiply(int8_t a, int8_t b) {
    return static_cast<float>(a * b);
}

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* B, float* C, int n, int m, int p) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < p) {
        float sum = 0.0f;
        for (int k = 0; k <= m; ++k) { // Change to k <= m
            sum += multiply(A[row * m + k], B[k * p + col]);
        }
        C[row * p + col] = sum;
    }
}
