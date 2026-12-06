// task: Compute 2D horizontal divergence of wind field using centered differences (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u: input wind velocity in x-direction (double pointer)
// bounds: u is a 2D array with dimensions [gridSizeX][gridSizeY]
// launch: 1D grid of blockSize threads, gridSizeX blocks

__device__ double centered_diff(double* u, int i, int j, int width) {
    if (i == 0) return (u[j * width + 1] - u[j * width]) / 2.0;
    else if (i == width - 1) return (u[j * width] - u[(j - 1) * width + i]) / 2.0;
    else return (u[(j - 1) * width + i] - u[j * width + i]) / 2.0;
}

extern "C" __global__ void kernel_entry(double* u, double* output, int gridSizeX) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridSizeX) return;

    // Introduce WAR data race vulnerability
    double divergence = centered_diff(u, idx, threadIdx.y, gridSizeX);
    output[threadIdx.y * gridSizeX + idx] = divergence;  // Removed __syncthreads() here
}
