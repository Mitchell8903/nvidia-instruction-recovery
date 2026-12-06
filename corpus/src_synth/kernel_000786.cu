// task: SpMV for an anti-diagonal matrix (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *A: pointer to the anti-diagonal matrix
//         float *x: vector of input values
//         float *y: vector of output values (initialized to zero)
// bounds: A is square, dimensions are multiples of blockDim.x and blockDim.y
// launch: gridDim.x * blockDim.x = number of rows in A
//         gridDim.y * blockDim.y = number of columns in A

extern "C" __global__ void kernel_entry(float *A, float *x, float *y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < gridDim.x * blockDim.x && col < gridDim.y * blockDim.y) {
        int idx = row - col;
        if (idx >= 0 && idx < gridDim.x * blockDim.x) {
            y[row] += A[idx] * x[col]; // Removed atomicAdd
        }
    }
}
