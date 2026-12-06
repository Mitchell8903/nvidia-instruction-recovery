// task: 2D FDM with cooperative groups for halo exchange using `memcpy_async` (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* in, double* out, int width, int height) {
    // args:   in - input data, out - output data, width - grid width, height - grid height
    // bounds: width and height must be multiples of 16
    // launch: gridDim.x * blockDim.x must be at least width and gridDim.y * blockDim.y must be at least height

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    __shared__ double sh_in[16][16];
    __shared__ double sh_out[16][16];

    if (x < width && y < height) {
        sh_in[threadIdx.y][threadIdx.x] = in[y * width + x];
    }

    // Removed the syncthreads() here to introduce WAR data race
    int i = threadIdx.y;
    int j = threadIdx.x;

    if (i == 0 || i == 15 || j == 0 || j == 15) {
        double val = sh_in[i][j];

        if (x + 2 < width && y < height) {
            out[y * width + x + 2] = val;
        }
    }

    __syncthreads();
}
