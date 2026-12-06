// task: Determine the status of an edge (boundary, internal, illegal) for `float`
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   values: array of float values
// bounds: values is a 2D array with dimensions rows x cols
// launch: grid and block sizes must be (cols, rows)
extern "C" __global__ void kernel_entry(const float* values, char* status, int rows, int cols) {
    int col = blockIdx.x;
    int row = blockIdx.y;

    // Bounds check for global memory access
    if (row < 0 || row >= rows || col < 0 || col >= cols) return;

    // Edge case checks
    if (col == 0) {
        status[row * cols + col] = 'B'; // Boundary
    } else if (col == cols - 1) {
        status[row * cols + col] = 'B'; // Boundary
    } else if (row == 0) {
        status[row * cols + col] = 'B'; // Boundary
    } else if (row == rows - 1) {
        status[row * cols + col] = 'B'; // Boundary
    } else {
        status[(row * cols + col) + 1] = 'I'; // Internal, out-of-bounds write
    }
}
