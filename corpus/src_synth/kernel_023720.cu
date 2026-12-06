// task: 2D FDM with ghost cell update for periodic boundary conditions (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* in, double* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        // Calculate indices with periodic boundary conditions
        int ix = (x - 1 + width) % width;
        int iy = (y - 1 + height) % height;

        // Perform the update using ghost cells
        __syncthreads();
        out[y * width + x] = in[iy * width + ix];
    }
}
