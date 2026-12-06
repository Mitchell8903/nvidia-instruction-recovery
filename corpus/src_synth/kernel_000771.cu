// task: SpMM, where A is sparse (CSR), B is sparse (CSC), C is dense, with a small number of columns in B (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   Ai: row indices of A, Aj: column indices of A, Av: non-zero values of A,
//         Bi: row indices of B, Bj: column indices of B, Bv: non-zero values of B,
//         C: dense matrix to store the result
// bounds: Ai, Aj, Av are valid for 0 <= i < m, 0 <= j < n
// launch: m blocks with blockDim.x threads each
extern "C" __global__ void kernel_entry(const int* Ai, const int* Aj, const float* Av,
                                         const int* Bi, const int* Bj, const float* Bv,
                                         float* C, int m, int n, int k) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;

    float sum = 0.0f;
    for (int a_col = Ai[row]; a_col < Ai[row + 1]; ++a_col) {
        int a_j = Aj[a_col];
        for (int b_row = Bi[a_j]; b_row < Bi[a_j + 1]; ++b_row) {
            int b_i = Bj[b_row];
            if (b_i == row) {
                // Injected non-atomic write instead of atomicAdd
                C[row * n] = Av[a_col] * Bv[b_row];
            }
        }
    }

    // Removed the check to serialize writes from multiple threads
    // C[row * n] = sum;
}
