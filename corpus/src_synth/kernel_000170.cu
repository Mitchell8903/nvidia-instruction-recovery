// task: Matrix-matrix multiply (C=alpha*A*B) float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix, alpha - scalar multiplier
// bounds: A and B are MxN and NxP respectively, C is MxP
// launch: gridDim.x = (M + blockDim.x - 1) / blockDim.x, gridDim.y = (P + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, float alpha) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < gridDim.y * blockDim.y && col < gridDim.x * blockDim.x) {
        float sum = 0.0f;
        for (int k = 0; k <= blockDim.y; ++k) { // Change this line
            __syncthreads();
            if (threadIdx.y + k < blockDim.y) {
                int a_idx = row * blockDim.y + (threadIdx.y + k);
                int b_idx = (threadIdx.y + k) * gridDim.x + col;
                sum += A[a_idx] * B[b_idx];
            }
        }
        __syncthreads();
        C[row * gridDim.x + col] = alpha * sum; // Change this line
    }
}
