// task: Diffuse a chemical signal on a 2D grid (half)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_signal: [out] The resulting diffused signal.
// bounds: gridDim.x * blockDim.x and gridDim.y * blockDim.y must be <= 1024.
// launch: 1D or 2D grid with block size up to (512, 512).

__device__ float laplacian(float* signal, int width, int x, int y) {
    const int idx = y * width + x;
    float lap = -signal[idx];
    if (x > 0) lap += signal[idx - 1];
    if (x < width - 1) lap += signal[idx + 1];
    if (y > 0) lap += signal[idx - width];
    if (y < width - 1) lap += signal[idx + width];
    return lap;
}

extern "C" __global__ void kernel_entry(float* d_signal, int width) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < width) {
        float lap = laplacian(d_signal, width, x, y);
        d_signal[y * width + x] += 0.1f * lap; // Diffusion coefficient
        __syncthreads();
    }
}
