// task: Compute cosine similarity for a batch of vectors (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input matrix with dimensions rows x cols, B: another input matrix with dimensions rows x cols, result: output array to store the cosine similarities, rows: number of rows in the matrices, cols: number of columns in the matrices
// bounds: rows and cols are positive integers
// launch: grid size (rows/32+1) x (cols/32+1), block size 32x32

extern "C" __global__ void kernel_entry(float* A, float* B, float* result, int rows, int cols) {
    long long row = blockIdx.x * blockDim.y + threadIdx.y;
    long long col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) return;

    __shared__ float As[32][32];
    __shared__ float Bs[32][32];

    As[threadIdx.y][threadIdx.x] = A[row * cols + col];
    Bs[threadIdx.y][threadIdx.x] = B[row * cols + col];

    __syncthreads();

    float dot_product = 0.0f;
    float norm_A = 0.0f;
    float norm_B = 0.0f;

    for (int i = 0; i < 32; ++i) {
        dot_product += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        norm_A += As[threadIdx.y][i] * As[threadIdx.y][i];
        norm_B += Bs[i][threadIdx.x] * Bs[i][threadIdx.x];
    }

    __syncthreads();

    if (norm_A != 0.0f && norm_B != 0.0f) {
        result[row * cols + col] = dot_product / (sqrtf(norm_A) * sqrtf(norm_B));
    } else {
        result[row * cols + col] = 1.0f;
    }
}
