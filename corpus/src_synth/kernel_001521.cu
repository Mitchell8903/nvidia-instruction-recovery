// task: Backward pass for int8 Batched GEMV (converting gradients to float32).
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input tensor in int8, B - output tensor in float32, alpha - scalar multiplier, beta - scalar multiplier, m - number of rows, n - number of columns, ldA - leading dimension of A
// bounds: A is m x n, B is m x 1
// launch: grid stride loop over m

__device__ void gemv_helper(int8_t a, float* b, float alpha, float beta) {
    *b = alpha * static_cast<float>(a) + beta * (*b);
}

extern "C" __global__ void kernel_entry(int8_t* A, float* B, float alpha, float beta, int m, int n, int ldA) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m) {
        for (int col = 0; col < n; ++col) {
            gemv_helper(A[row * ldA + col], &B[row], alpha, beta);
        }
    }
}
