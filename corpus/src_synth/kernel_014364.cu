// task: Compute L2 norm of 2D wavelet coefficients (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* in - input 2D array of wavelet coefficients
// bounds: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height
// launch: 1D or 2D grid with matching block dimensions

__device__ float l2_norm(float a) {
    return a * a;
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    float sum_norm = 0.0f;

    for (int i = 0; i < width; ++i) {
        sum_norm += l2_norm(in[idx + i]);
    }

    __syncthreads();

    // Inject WAW data race here
    out[y] = sum_norm; // Remove the if (x == 0) guard
}
