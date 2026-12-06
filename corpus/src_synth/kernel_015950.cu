// task: Apply periodic boundary conditions to a 2D velocity field (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vel: input velocity field, out: output velocity field
// bounds: vel is width x height, width and height are positive integers
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float periodic_bc(float v, int size) {
    return fmod(v + size, 2.0f * size) - size;
}

extern "C" __global__ void kernel_entry(float* vel, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float u = vel[idx];
    const float v = vel[idx + width * height];

    out[idx] = periodic_bc(u, width); // Non-atomic write
    out[idx + width * height] = periodic_bc(v, height); // Non-atomic write
}
