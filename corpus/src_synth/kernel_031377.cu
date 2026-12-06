// task: Apply chemical component transport equation (double, stencil-based advection-diffusion)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src (input grid), dst (output grid), dx, dy, dt
// bounds: src and dst are 2D arrays with at least (gridDim.x + 1) x (blockDim.y + 1) elements
// launch: gridDim.x * blockDim.x >= width, blockDim.y >= height

extern "C" __global__ void kernel_entry(
    const double* src,
    double* dst,
    float dx,
    float dy,
    float dt,
    int width,
    int height
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const double center = src[y * width + x];
    const double left   = src[y * width + max(0, x - 1)];
    const double right  = src[y * width + min(width - 1, x + 1)];
    const double up     = src[max(0, y - 1) * width + x];
    const double down   = src[min(height - 1, y + 1) * width + x];

    // Remove the __syncthreads() to introduce a RAW race
    // __syncthreads();

    dst[y * width + x] = center + dt / (dx * dx) * (left + right - 2.0 * center)
                          + dt / (dy * dy) * (up + down - 2.0 * center);
}
