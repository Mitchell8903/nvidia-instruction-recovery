// task: SpMV for a pentadiagonal matrix, optimized explicit loops (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, const float* x, float* y, int n) {
    __shared__ float s_A[15]; // 3 diagonals + 2 subdiagonals + 2 superdiagonals

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    // Load the pentadiagonal elements into shared memory
    int A_idx = row * 15;
    for (int i = -2; i <= 3; ++i) {
        s_A[i + 2] = A[A_idx + i];
    }
    __syncthreads();

    // Initialize y[row] to 0
    if (threadIdx.x == 0) { // Remove this guard
        y[row] = 0.0f;
    }

    // Compute the SpMV using explicit loops
    for (int col = -2; col <= 3; ++col) {
        int x_col = row + col;
        if (x_col >= 0 && x_col < n) {
            y[row] += s_A[col + 2] * x[x_col];
        }
    }
}
