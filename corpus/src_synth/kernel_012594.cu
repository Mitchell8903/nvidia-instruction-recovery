// task: Sparse matrix-matrix multiplication (CSR x DENSE, float, C=A*B, using double buffering for B tiles)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input sparse matrix in CSR format (rowPtr, colInd, values)
//        B - input dense matrix
//        C - output matrix
// bounds: A and B are non-empty, rowPtr length is rows(A) + 1, colInd length matches A, values length matches A
// launch: gridDim.x = ceil(rows(A) / TILE_SIZE), blockDim.x = TILE_SIZE, gridDim.y = ceil(cols(B) / TILE_SIZE), blockDim.y = TILE_SIZE

extern "C" __global__ void kernel_entry(const float* A_rowPtr, const int* A_colInd, const float* A_values,
                                        const float* B, float* C,
                                        long long rowsA, long long colsB, long long nnz) {
    const int TILE_SIZE = 16;
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];
    
    int row = blockIdx.x * TILE_SIZE + threadIdx.y;
    int col = blockIdx.y * TILE_SIZE + threadIdx.x;

    float C_value = 0.0f;
    
    for (int k = 0; k <= colsB / TILE_SIZE; ++k) { // Injected line
        __syncthreads();
        
        if (row < rowsA && col < colsB) {
            tile_B[threadIdx.y][threadIdx.x] = B[row * colsB + col];
        } else {
            tile_B[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();

        for (int j = A_rowPtr[row]; j < A_rowPtr[row + 1]; ++j) {
            int B_col = A_colInd[j];
            if (B_col >= k * TILE_SIZE && B_col < (k + 1) * TILE_SIZE) {
                C_value += A_values[j] * tile_B[threadIdx.y][B_col - k * TILE_SIZE];
            }
        }
    }

    __syncthreads();

    if (row < rowsA && col < colsB) {
        C[row * colsB + col] = C_value;
    }
}
