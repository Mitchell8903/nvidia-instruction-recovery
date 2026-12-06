// task: Sparse matrix reordering for cache locality using space-filling curves (int)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    // Space-filling curve (SFC) for 2D grid
    int sfc_index = row * width + col;
    int sfc_row, sfc_col;

    // Example SFC mapping: Z-order (Z-curve)
    sfc_col = __popcll(__brevll(sfc_index));
    sfc_row = __popcll(__brevll(sfc_col));

    if (sfc_row < height && sfc_col < width) {
        output[sfc_index + 1] = input[row * width + col]; // Out-of-bounds write
    }
}
