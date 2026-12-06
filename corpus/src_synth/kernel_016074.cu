// task: Perform a single iteration of a 2D Successive Over-Relaxation (SOR) solver (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   u: input/output array, dx: grid spacing in x direction, dy: grid spacing in y direction, w: relaxation factor, width: array width, height: array height
// bounds: width and height must be greater than 2 to allow for interior points only
// launch: gridDim.x * blockDim.x = width - 2; gridDim.y * blockDim.y = height - 2

__device__ float interpolate(float u11, float u12, float u21, float u22) {
    return (u11 + u12 + u21 + u22) / 4.0f;
}

extern "C" __global__ void kernel_entry(float* u, float dx, float dy, float w, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (x >= width - 1 || y >= height - 1) return;

    float u11 = u[(y - 1) * width + x];
    float u12 = u[(y - 1) * width + (x + 1)];
    float u21 = u[y * width + (x - 1)];
    float u22 = u[y * width + x];

    __syncthreads();

    float new_value = w * interpolate(u11, u12, u21, u22) + (1.0f - w) * u[y * width + x];
    u[y * width + x] = new_value;
}
