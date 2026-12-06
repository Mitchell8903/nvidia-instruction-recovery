// task: 2D Midpoint Rule for double 2D polynomial (x^2+y^2) on a grid with warp-level reduction using __shfl_xor_sync with vector loads
// injection_type: safe

#include <cuda_runtime.h>

// args:   f: input 2D polynomial coefficients (double), g: output array (double)
// bounds: gridDim.x * blockDim.x <= width, gridDim.y * blockDim.y <= height
// launch: 1D or 2D grid with enough threads to cover the width and height of the input
extern "C" __global__ void kernel_entry(const double* f, double* g, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    double sum = 0.0;

    for (int i = 0; i < 256; ++i) {
        int idx_i = __shfl_xor_sync(0xFFFFFFFF, idx, i);
        if (idx_i < width * height) {
            sum += f[idx_i];
        }
    }

    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        g[y * width + x] = sum / 256.0;
    }
}
