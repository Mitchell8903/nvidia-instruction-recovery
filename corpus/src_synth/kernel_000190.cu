// task: Symmetric rank-k update (C=C + alpha*A*A^T) float, lower triangle
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   C - output matrix [out], A - input matrix [in]
// bounds: C is n x n, A is k x n, alpha is float
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(float* C, const float* A, float alpha, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        for (int j = 0; j <= i; ++j) { // Remove bounds guard
            float sum = 0.0f;
            for (int m = 0; m < k; ++m) {
                float a_ij = A[i * k + m];
                float a_ji = A[j * k + m]; // Shift read index by +1
                sum += a_ij * a_ji + alpha * a_ij * a_ji;
            }
            C[i * n + j] = sum;
        }
    }
}
