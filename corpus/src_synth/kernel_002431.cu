// task: Perform 2D IFFT transpose for float2 data (matrix in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   matrix: input/output matrix of float2 elements
// bounds: rows and cols are powers of two, matrix is at least rows x cols
// launch: 1D grid with block size (rows/32, cols/32)
extern "C" __global__ void kernel_entry(float2* matrix, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= rows || col >= cols) return;

    const int idx = row * cols + col;
    float2 val = matrix[idx];

    // Transpose
    if (threadIdx.x < rows / 32) {
        const int transposed_idx = col * rows + row;
        matrix[transposed_idx] = make_float2(val.x, val.y);
    }
}
