// task: 2D forward Db2 DWT for first level, row-wise (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in - input array, out - output array
// bounds: grid.x * blockDim.x >= width, grid.y * blockDim.y >= height
// launch: width * height threads per block, at least 1 thread per element

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float a = in[idx];
    const float b = in[idx + 1];

    out[idx] = a + b; // Safe write
    out[idx + width + 1] = a - b; // Out-of-bounds write
}
