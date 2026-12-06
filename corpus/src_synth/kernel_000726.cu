// task: Fused SpMV and ReLU activation (y = ReLU(A*x)) for CSR (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_val:   float* - values of the sparse matrix A
//         A_row:   int*   - row indices of the sparse matrix A
//         A_col:   int*   - column indices of the sparse matrix A
//         x:       float* - input vector x
//         y:       float* - output vector y (ReLU(A*x))
// bounds: |A_val| = |A_row| = |A_col|, A_row is sorted, 0 <= x[i] < 1024, 0 <= y[i] < 1024
// launch: grid-stride loop over rows, block size of at least one row

__device__ float relu(float val) {
    return val > 0.0f ? val : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row, const int* A_col, const float* x, float* y, int N, int M) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    int start = A_row[row];
    int end = A_row[row + 1];

    float sum = 0.0f;
    for (int i = start; i < end; ++i) {
        int col = A_col[i];
        sum += A_val[i] * x[col];
    }

    y[row] = relu(sum);
}
