// task: Calculate raster plan curvature (float, 3x3 window)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   z_data: input elevation data, size [rows * cols]
// bounds: rows >= 3, cols >= 3
// launch: at least 1 block per row, threads per block = cols

extern "C" __global__ void kernel_entry(float* d_output, const float* d_input, int rows, int cols) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;

    if (row >= rows - 2 || col >= cols - 2) return;

    const float z00 = d_input[(row - 1) * cols + col - 1];
    const float z01 = d_input[(row - 1) * cols + col];
    const float z02 = d_input[(row - 1) * cols + col + 1];
    const float z10 = d_input[row * cols + col - 1];
    const float z11 = d_input[row * cols + col];
    const float z12 = d_input[row * cols + col + 1];
    const float z20 = d_input[(row + 1) * cols + col - 1];
    const float z21 = d_input[(row + 1) * cols + col];
    const float z22 = d_input[(row + 1) * cols + col + 1];

    const float dx1 = z02 - z00;
    const float dx2 = z22 - z20;
    const float dy1 = z20 - z00;
    const float dy2 = z22 - z02;

    const float dzdx = (dx1 + dx2) / 8.0f;
    const float dzdy = (dy1 + dy2) / 8.0f;

    const float dxx = (z00 + 3.0f * z01 + 3.0f * z02 + z12 - z22 - 3.0f * z21 - 3.0f * z20) / 8.0f;
    const float dyy = (z20 + 3.0f * z21 + 3.0f * z22 + z12 - z02 - 3.0f * z01 - 3.0f * z00) / 8.0f;
    const float dxy = (z02 - z00 - z22 + z20) / 4.0f;

    const float hcurv = (dxx * dyy - dxy * dxy) / ((1.0f + dzdx * dzdx + dzdy * dzdy) * sqrt(1.0f + dzdx * dzdx + dzdy * dzdy));

    d_output[row * cols + col] = hcurv;  // Removed atomicWrite protection
}
