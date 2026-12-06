// task: Compute 2D horizontal diffusion of `float` tracer using shared memory tiling and `__ldg` reads.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* in, float* out, int width, int height, float diff_coeff, float dt
// bounds: width > 0, height > 0, diff_coeff >= 0, dt >= 0
// launch: (width + 256 - 1) / 256, height

__device__ float ldg(const float* ptr) {
    return __ldg(ptr);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, float diff_coeff, float dt) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    extern __shared__ float tile[];
    const int idx = threadIdx.x + threadIdx.y * blockDim.x;

    // Load data into shared memory
    if (x > 0 && x < width - 1) {
        tile[idx] = ldg(&in[y * width + x]);
    } else {
        tile[idx] = 0.0f; // Boundary condition or padding
    }

    const float laplacian = (tile[idx + blockDim.x + 1] - 2 * tile[idx] + tile[idx - blockDim.x - 1]) / diff_coeff;
    out[y * width + x] = tile[idx] + dt * laplacian;
}
