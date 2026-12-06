// task: 2D FDM for heat equation with heat source computed on-the-fly (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   grid_size_x: width of the grid
// bounds: grid_size_x must be a power of two
// launch: grid_size_x blocks, each block contains 1 thread

__device__ float heat_source(float x, float y) {
    return sin(x * y);
}

extern "C" __global__ void kernel_entry(float* out, const float* in, int grid_size_x) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= grid_size_x) return;

    float x = static_cast<float>(idx) / grid_size_x * 10.0f; // Scale to [0, 10]
    float y = static_cast<float>(idx) / grid_size_x * 5.0f;  // Scale to [0, 5]

    float laplacian = 0.0f;
    if (threadIdx.x % 2 == 0 && idx > 0)     laplacian += in[idx - 1] / 4.0f; // Left
    if (threadIdx.x % 2 != 0 && idx < grid_size_x - 1) laplacian += in[idx + 1] / 4.0f; // Right

    float source = heat_source(x, y);
    out[idx] = in[idx] + laplacian * 0.1f + source * 0.5f;
}
