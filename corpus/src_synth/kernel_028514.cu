// task: Batched float matrix-vector multiplication (BGEMV)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix [rows x cols], B - input vector [cols], C - output vector [rows]
// bounds: rows > 0, cols > 0, B is not modified
// launch: grid size (rows/16+1) x (cols/16+1), block size 16x16

__device__ float dot_product(const float* A, const float* B, int rows, int cols) {
    __shared__ float shared_A[16][16];
    __shared__ float shared_B[16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    for (int k = 0; k < cols; k += blockDim.x) {
        if (row < rows && k < cols) shared_A[threadIdx.y][threadIdx.x] = A[row * cols + k];
        else shared_A[threadIdx.y][threadIdx.x] = 0.0f;
        __syncthreads();

        // Removed the synchronization barrier here
        if (col < cols) shared_B[threadIdx.x] = B[k];

        for (int i = 0; i < blockDim.x; ++i) {
            sum += shared_A[threadIdx.y][i] * shared_B[i];
        }
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows) {
        C[row] = dot_product(A + row * cols, B, rows, cols);
    }
}
