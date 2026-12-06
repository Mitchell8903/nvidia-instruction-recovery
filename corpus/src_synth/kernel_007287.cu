// task: Compute the divergence of a vector field (float)
// injection_type: safe

// args:   d_in: input vector field, d_out: output divergence field, nx: grid size x, ny: grid size y
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: (nx+32-1)/32 * (ny+32-1)/32, blocks per grid; each block processes a local neighborhood

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_in, float* d_out, int nx, int ny) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1) {
        float x0 = d_in[(j + 0) * nx + (i - 1)];
        float x1 = d_in[(j + 0) * nx + (i + 1)];
        float y0 = d_in[(j - 1) * nx + i];
        float y1 = d_in[(j + 1) * nx + i];

        float div = (x1 - x0) / 2.0f + (y1 - y0) / 2.0f;
        d_out[j * nx + i] = div;
    }
}
