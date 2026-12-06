// task: Symmetric rank-k update (C=C + alpha*A*A^T) float, upper triangle
// injection_type: oob_read

// args:   C: output matrix, A: input matrix, alpha: scalar, n: dimension of the matrices
// bounds: n > 0, all pointers are valid and aligned
// launch: threads per block: (16, 16), grid size: (ceil(n/16), ceil(n/16))

#include <cuda_runtime.h>

__device__ float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(float* C, const float* A, float alpha, int n) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k <= n; ++k) { // Change here: use loop upper-bound that is one past the end of the allocated buffer
            float a_k_row = A[row * n + k];
            float a_k_col = A[col * n + k];
            sum += square(alpha * a_k_row * a_k_col);
        }

        __shared__ float s_C[16][16];
        s_C[threadIdx.y][threadIdx.x] = 0.0f;
        if (row == col) {
            s_C[threadIdx.y][threadIdx.x] = C[row * n + col] + sum;
        }
        __syncthreads();

        if (threadIdx.y < 16 && threadIdx.x < 16) {
            C[row * n + col] = s_C[threadIdx.y][threadIdx.x];
        }
    }
}
