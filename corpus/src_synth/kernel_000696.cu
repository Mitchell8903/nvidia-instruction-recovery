// task: SpMV for Graph BLAS (GrB_mxv) style operations (semiring, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A (input matrix), x (input vector), y (output vector), nrows (number of rows), ncols (number of columns)
// bounds: 0 <= i < nrows for all elements in A and y, 0 <= j < ncols for all elements in A
// launch: block size should be a multiple of the number of columns to maximize occupancy

__device__ float add_mul(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* A, const float* x, float* y, int nrows, int ncols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= nrows) {
        return;
    }

    float sum = 0.0f;
    for (int col = 0; col < ncols; ++col) {
        __syncthreads(); // Remove this barrier
        float a_val = A[row * ncols + col];
        float x_val = x[col];
        sum = add_mul(sum, a_val * x_val);
    }

    y[row] = sum;
}
