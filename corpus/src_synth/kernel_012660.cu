// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `volatile` keyword for specific memory access)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val: CSR values, A_row: CSR row pointers, A_col: CSR column indices, x: input vector, y: output vector
// bounds: A_val, A_row, A_col have valid lengths based on the matrix size; x and y are of appropriate dimensions
// launch: Grid stride loop with dynamic shared memory allocation for better performance

extern "C" __global__ void kernel_entry(float* A_val, int* A_row, int* A_col, float* x, float* y) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    extern __shared__ volatile float s_x[];
    s_x[threadIdx.x] = 0.0f;

    if (row < gridDim.y * blockDim.y) {
        for (int j = A_row[row]; j < A_row[row + 1]; ++j) {
            int col = A_col[j];
            s_x[col] += A_val[j] * x[row];
        }

        // Race condition introduced here: missing __syncthreads()
        float sum = 0.0f;
        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (threadIdx.x < stride) {
                s_x[threadIdx.x] += s_x[threadIdx.x + stride];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            y[row] = s_x[0];
        }
    }
}
