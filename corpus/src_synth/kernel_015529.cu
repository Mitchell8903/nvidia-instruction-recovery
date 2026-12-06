// task: Compute 2D `float` horizontal pressure gradient force with an Arakawa C-grid.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p0: input pressure grid point (i, j)
// bounds: 0 <= i < width, 1 <= j < height
// launch: width x height threads with shared memory for adjacent points

__device__ float compute_gradient(float p0, float p1) {
    return (p1 - p0) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* pressure, float* grad_x, int width, int height) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < 0 || i >= width || j <= 0 || j >= height - 1) return; // Boundary check

    __shared__ float s_p[2];

    s_p[0] = pressure[j * width + i];
    s_p[1] = pressure[(j + 1) * width + i];

    __syncthreads();

    grad_x[(j + 1) * width + i] = compute_gradient(s_p[0], s_p[1]); // Out-of-bounds write
}
