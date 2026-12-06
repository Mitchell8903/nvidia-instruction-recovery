// task: Trace volumetric light path through a grid-based medium (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   origin[3] - starting point of the ray
// bounds: grid dimensions are 1024x1024x1024, each element is a float representing opacity
// launch: gridDim.x * blockDim.x = number of rays to trace
extern "C" __global__ void kernel_entry(const float* origin, const float* grid, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024 * 1024 * 1024) return; // bounds check

    float x = origin[0] + idx % 1024;
    float y = origin[1] + (idx / 1024) % 1024;
    float z = origin[2] + (idx / 1024 / 1024);

    float opacity = grid[idx + 1]; // out-of-bounds read
    result[idx] = opacity;
}
