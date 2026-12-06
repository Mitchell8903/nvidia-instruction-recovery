// task: Generate float 2D sinusoidal positional encoding for grid embeddings
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *output - output buffer to store positional encodings
// bounds: width and height must be positive integers
// launch: 1D grid, 1D block; grid.x = width, grid.y = height, blockDim.x = width, blockDim.y = height

__device__ float sin2pi(float x) {
    return __sinf(x * 2.0f * M_PI);
}

extern "C" __global__ void kernel_entry(float *output, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float pos_x = sin2pi(idx);
    float pos_y = sin2pi(idy);

    output[idx * height + idy] = pos_x;  // Injected WAW data race here
}
