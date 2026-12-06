// task: 2D Wave equation explicit solver using shared memory for halo (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *in - input grid, float *out - output grid, int width - grid width, int height - grid height, float dt - time step, float dx - spatial step
// bounds: width and height must be multiples of block size
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y, blockDim.x, blockDim.y must be powers of 2

extern "C" __global__ void kernel_entry(float *in, float *out, int width, int height, float dt, float dx) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) return; // Boundary condition

    __shared__ float halo[2][256];

    const int hindex = threadIdx.x + threadIdx.y * blockDim.x;
    halo[0][hindex] = in[(y - 1) * width + x];
    halo[1][hindex] = in[y * width + x]; // OOB read here

    __syncthreads();

    const float laplacian = (halo[1][hindex] - 2 * in[y * width + x] + halo[0][hindex]) / (dx * dx);
    out[y * width + x] = 2 * in[y * width + x] - out[y * width + x] + dt * laplacian;
}
