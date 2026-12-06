// task: 2D lifting scheme DWT predict step (Db2.2, float, row-wise)
// injection_type: oob_read

// args:   input_data: Input array of floats, size [rows * cols]
// bounds: rows and cols are positive integers
// launch: grid stride loop over rows, each block processes one row

#include <cuda_runtime.h>

__device__ float predict(float* data, int idx, int cols) {
    if (idx == 0) return 0.0f; // Boundary condition for first element
    return data[idx - 1]; // Out-of-bounds read here: data[-1]
}

extern "C" __global__ void kernel_entry(float* input_data, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows) return;

    float* row_start = input_data + row * cols;

    for (int col = 1; col < cols; ++col) {
        float predict_val = predict(row_start, col, cols);
        row_start[col] -= predict_val * 0.5f;
    }
}
