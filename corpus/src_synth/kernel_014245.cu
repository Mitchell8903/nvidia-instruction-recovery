// task: 2D inverse Db6 DWT column-wise on float data (out-of-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input float 2D array, out: output float 2D array, width: int, height: int
// bounds: width > 0, height > 0, data and out are valid pointers to allocated memory
// launch: gridDim.x * blockDim.x = height, gridDim.y * blockDim.y = ceil(width / 16)

extern "C" __global__ void kernel_entry(float* data, float* out, int width, int height) {
    const int x = blockIdx.y * blockDim.y + threadIdx.y;
    const int y = blockIdx.x * blockDim.x + threadIdx.x;

    if (x >= width || y >= height) return;

    const int idx_in = y * width + x;
    const int idx_out = y * width + x;

    // Inverse Db6 DWT column-wise
    float a1 = data[idx_in];
    float a2 = data[idx_in + width];

    float c1 = 0.5 * (a1 - a2);
    float c2 = 0.5 * (a1 + a2);

    out[idx_out] = c1;
    out[idx_out + width + 1] = c2; // Out-of-bounds write
}
