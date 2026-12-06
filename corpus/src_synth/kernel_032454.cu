// task: Smith-Waterman matrix initialization (float, thread-per-cell)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inputMatrix: float pointer to the input matrix, dimensions: int rows, columns
// bounds: rows > 0, columns > 0
// launch: 1 block per row, grid stride loop

__device__ void initCell(float *output, int r, int c, int rows) {
    if (r == 0 || c == 0) {
        output[r * rows + c] = 0.0f;
    } else {
        output[r * rows + c] = -1.0f;
    }
}

extern "C" __global__ void kernel_entry(float *outputMatrix, int rows, int columns) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < rows * columns) {
        initCell(outputMatrix, idx / columns, idx % columns, rows); // Removed __syncthreads()
    }
}
