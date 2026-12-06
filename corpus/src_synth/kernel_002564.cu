// task: Perform 2D IFFT column-wise pass for double2, using warp-level primitives for small columns
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data    - input data of type double2, assumed to be aligned and padded
// bounds: grid.x is the number of rows, grid.y is the number of columns, block.x is warp size (e.g., 32)
// launch: grid-stride loop over columns, each thread processes one element in a column

extern "C" __global__ void kernel_entry(double2* out_data, const double2* in_data, int rows, int cols) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) return;

    const int idx = row * cols + col;
    out_data[idx] = in_data[idx];

    __syncthreads();

    double2 sum = make_double2(0.0, 0.0);
    for (int k = 0; k < cols; k += blockDim.x) {
        if (col + k >= cols) break;
        const int k_idx = row * cols + (col + k);
        sum.x += in_data[k_idx].x;
        sum.y += in_data[k_idx].y;
    }

    out_data[idx] = sum;
}
