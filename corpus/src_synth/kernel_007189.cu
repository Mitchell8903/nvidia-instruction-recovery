// task: Compute divergence of velocity field (staggered grid, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u: velocity x component, v: velocity y component, dx: grid spacing in x, dy: grid spacing in y
// bounds: 1 <= width <= blockDim.x, 1 <= height <= blockDim.y
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(const float* u, const float* v, float* div, int width, int height, float dx, float dy) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height - 1) return;

    __shared__ float u_s[3];
    __shared__ float v_s[2];

    if (threadIdx.x < 3 && x + threadIdx.x <= width - 1) {
        u_s[threadIdx.x] = u[(y * width) + (x + threadIdx.x)];
    }

    if (threadIdx.y < 2 && y + threadIdx.y <= height - 1) {
        v_s[threadIdx.y] = v[((y + threadIdx.y) * width) + x];
    }

    __syncthreads();

    float div_value = (u_s[1] - u_s[0]) / dx + (v_s[1] - v_s[0]) / dy;
    div[(y * width) + x + 1] = div_value; // out-of-bounds write
}
