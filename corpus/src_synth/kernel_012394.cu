// task: Sparse matrix-vector multiply (ELL, float, y=A*x)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val - values of sparse matrix (float*), x - input vector (float*), y - output vector (float*)
// bounds: |A_val| = M * K, |x| = K, |y| = M
// launch: 1 block, M threads
extern "C" __global__ void kernel_entry(float* A_val, int* A_colIdx, float* x, float* y) {
    int row = blockIdx.x;
    if (row >= gridDim.x) return;

    float acc = 0.0f;
    for (int k = 0; k < blockDim.x; ++k) {
        int colIdx = A_colIdx[row * blockDim.x + k];
        if (colIdx >= 0 && colIdx < blockDim.x) {
            acc += A_val[row * blockDim.x + k] * x[colIdx]; // Removed __syncthreads()
        }
    }
    y[row] = acc;
}
