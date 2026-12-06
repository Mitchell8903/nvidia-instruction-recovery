// task: Deposit particle volumes onto a grid (float, linear interpolation).
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: array of particle positions and volumes
// bounds: particles is 3N floats (x, y, z, volume for each particle)
// launch: grid-stride loop over particles; block size multiple of number of dimensions

__device__ float linear_interpolate(float* grid, int width, int height, float x, float y) {
    int xi = __float2int_ru(x);
    int yi = __float2int_ru(y);
    if (xi < 0 || xi >= width - 1 || yi < 0 || yi >= height - 1) return 0.0f;

    float dx = x - xi;
    float dy = y - yi;

    float top_left = grid[(yi * width + xi)];
    float top_right = grid[(yi * width + (xi + 1))];
    float bottom_left = grid[((yi + 1) * width + xi)];
    float bottom_right = grid[((yi + 1) * width + (xi + 1))];

    return (1.0f - dx) * ((1.0f - dy) * top_left + dy * bottom_left)
           + dx * ((1.0f - dy) * top_right + dy * bottom_right);
}

extern "C" __global__ void kernel_entry(float* particles, float* grid, int width, int height, int particle_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= particle_count) return;

    float x = particles[idx * 4];
    float y = particles[idx * 4 + 1];
    float volume = particles[idx * 4 + 3];

    atomicAdd(&grid[__float2int_ru(x)], volume);
}
