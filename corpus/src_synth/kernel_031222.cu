// task: Compute discrete gradient of pressure (float, 3D stencil)
// injection_type: safe

#include <cuda_runtime.h>

// args:   p: input pressure field, out: output gradient field
// bounds: assumes periodic boundary conditions in x, y dimensions
// launch: gridDim.x = (width + 2) / blockDim.x; gridDim.y = height / blockDim.y; blockDim.x = block_width; blockDim.y = block_height
extern "C" __global__ void kernel_entry(float* p, float* out, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width + 2 || y < 0 || y >= height) return; // bounds check

    __shared__ float p_shared[3][3];
    int idx = y * (width + 4) + x;
    p_shared[1][1] = p[idx];

    if (x > 0 && x <= width + 1) {
        p_shared[1][2] = p[idx + 1];
        p_shared[1][0] = p[idx - 1];
    }
    if (y > 0 && y < height - 1) {
        p_shared[0][1] = p[idx - width * (width + 4)];
        p_shared[2][1] = p[idx + width * (width + 4)];
    }

    __syncthreads();

    float dx = (p_shared[1][2] - p_shared[1][0]) / 2.0f;
    float dy = (p_shared[2][1] - p_shared[0][1]) / 2.0f;

    int out_idx = y * width + x;
    out[out_idx] = dx * dy;
}
