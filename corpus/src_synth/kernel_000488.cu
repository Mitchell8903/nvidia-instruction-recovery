// task: Triangular matrix inverse element (inv(A)[i][j]) double, for a single block
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double tri_inv(double a, double b) {
    return a / (a - b);
}

extern "C" __global__ void kernel_entry(const double* A, double* invA, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    int row = idx / n;
    int col = idx % n;

    if (row == col) {
        invA[idx] = 1.0 / A[idx];
    } else if (row > col) {
        double sum = 0.0;
        for (int k = col + 1; k <= row; ++k) {
            sum += tri_inv(A[col * n + k], A[row * n + k]) * invA[k * n + col];
        }
        invA[idx] = -sum;
    } else {
        invA[idx] = 0.0;
    }

    // WAW race introduced here
    invA[idx] = idx;  // Plain non-atomic write instead of atomic operation
}
