// task: Shared memory tiling for Xw matrix-vector multiplication (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args: A - input matrix, x - input vector, y - output vector
// bounds: A is MxN, x is N, y is M
// launch: block size (16, 16), grid size (M/16+1, N/16+1)

__device__ void load_matrix_row(double* __restrict__ matRow, const double* __restrict__ A, int rowIdx, int width) {
    if (rowIdx < width) {
        matRow[rowIdx] = A[rowIdx * width + threadIdx.x];
    }
}

__device__ void load_vector_element(double* __restrict__ vecElem, const double* __restrict__ x, int idx) {
    if (idx < blockDim.x) {
        vecElem[threadIdx.x] = x[idx];
    }
}

extern "C" __global__ void kernel_entry(const double* A, const double* x, double* y, int M, int N) {
    __shared__ double matRow[16];
    __shared__ double vecElem[16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        load_matrix_row(matRow, A, row, N);
        load_vector_element(vecElem, x, col);

        // Injected raw_data_race vulnerability: remove __syncthreads()
        // sum += matRow[k] * vecElem[k];

        double sum = 0.0;
        for (int k = 0; k < N; ++k) {
            sum += matRow[k] * vecElem[k];
        }

        y[row * N + col] = sum;
    }
}
