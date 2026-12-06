// task: Sparse matrix-vector multiply (DIA, float, y=A*x)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: dia_matrix<float>, x: float*, y: float*
// bounds: none
// launch: 1D grid, 256 threads per block

extern "C" __global__ void kernel_entry(const float* A_data, const int* A_offsets, const float* x, float* y, int rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float result = 0.0f;
    for (int i = A_offsets[row]; i < A_offsets[row + 1]; ++i) {
        result += A_data[i] * x[A_offsets[row]];
    }
    y[row + 1] = result; // Out-of-bounds write
}
