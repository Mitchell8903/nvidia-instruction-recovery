// task: Sparse matrix-matrix multiplication (COO x DENSE, float, C=A*B, atomic accumulations for C)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: COO matrix (row, col, val), B: dense matrix, C: output matrix
// bounds: A and B have consistent dimensions for multiplication, C is pre-allocated
// launch: Grid size: ceil(A.nnz / blockDim.x), Block size: blockDim.x

extern "C" __global__ void kernel_entry(const int* row, const int* col, const float* val, const float* B, float* C, int A_nnz, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < A_nnz) {
        int i = row[idx];
        int j = col[idx];
        float v = val[idx];
        
        for (int k = 0; k < N; ++k) {
            // Injected WAW race: non-atomic write instead of atomicAdd
            C[i * N + k] += v * B[j * N + k];
        }
    }
}
