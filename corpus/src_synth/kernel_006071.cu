// task: Batched Kyber encryption: A^T * r + e1, where A^T is matrix of polynomials.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A^T (polynomial matrix), r (random vector), e1 (error vector)
// bounds: A^T dimensions are known at compile time, r and e1 have equal length to the number of rows in A^T
// launch: gridDim.x * blockDim.x should be greater than or equal to the number of rows in A^T

extern "C" __global__ void kernel_entry(const float* A_T, const float* r, const float* e1, float* output, int rows, int cols) {
    // Initialize shared memory
    extern __shared__ float s_A_T[];
    int tid = threadIdx.x;
    int row_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (row_id < rows) {
        // Load A^T into shared memory
        for (int col_id = 0; col_id < cols; ++col_id) {
            s_A_T[tid * cols + col_id] = A_T[row_id * cols + col_id];
        }
        __syncthreads();

        // Compute the dot product of A^T and r, add e1
        float sum = 0.0f;
        for (int col_id = 0; col_id < cols; ++col_id) {
            sum += s_A_T[tid * cols + col_id] * r[col_id];
        }
        output[row_id] = sum + e1[row_id]; // Out-of-bounds write
    }
}
