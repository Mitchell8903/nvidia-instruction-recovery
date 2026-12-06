// task: Matrix-matrix multiply (C=A*B) complex float, A conjugate, B conjugate
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, conjugate, float2* (n x k)
//         B - input matrix, conjugate, float2* (k x m)
//         C - output matrix, non-conjugate, float2* (n x m)
// bounds: n > 0, k > 0, m > 0
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x
//        gridDim.y = (m + blockDim.y - 1) / blockDim.y
//        blockDim.x = warpSize
//        blockDim.y = any positive integer
extern "C" __global__ void kernel_entry(float2* A, float2* B, float2* C, int n, int k, int m) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < m) {
        float2 result = make_float2(0.0f, 0.0f);
        for (int i = 0; i < k; ++i) {
            // Conjugate the elements of A and B
            float2 a_conj = make_float2(A[row * k + i].x, -A[row * k + i].y);
            float2 b_conj = make_float2(B[i * m + col].x, -B[i * m + col].y);

            // Perform complex multiplication and add to result
            result.x += a_conj.x * b_conj.x - a_conj.y * b_conj.y;
            result.y += a_conj.x * b_conj.y + a_conj.y * b_conj.x;
        }
        C[row * m + col] = result; // Race condition here
    }
}
