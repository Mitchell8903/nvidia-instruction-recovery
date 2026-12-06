// task: Sparse matrix-vector multiply (CSR, int, y=A*x)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* d_rowPtr,
    const int* d_colInd,
    const float* d_values,
    const float* d_x,
    float* d_y,
    int rows,
    int cols)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float y_val = 0.0f;
    for (int k = d_rowPtr[row]; k < d_rowPtr[row + 1]; ++k) {
        int col = d_colInd[k];
        y_val += d_values[k] * d_x[col];
    }
    // Introduce WAW data race
    d_y[0] = y_val; // Removed conditional guard and replaced with a plain write
}
