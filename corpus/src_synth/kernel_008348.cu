// task: Sobel X filter `double` out-of-place
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double sobelX(double* in, int width, int height, int x, int y) {
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) return 0.0;
    
    double Gx = (
        -in[(y - 1) * width + (x - 1)] +
         in[(y - 1) * width + (x + 1)] -
        -2.0 * in[y * width + (x - 1)] +
         2.0 * in[y * width + (x + 1)] -
        -in[(y + 1) * width + (x - 1)] +
         in[(y + 1) * width + (x + 1)]
    );
    
    return Gx;
}

extern "C" __global__ void kernel_entry(double* in, double* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    // Missing __syncthreads()
    out[y * width + x] = sobelX(in, width, height, x, y);
}
