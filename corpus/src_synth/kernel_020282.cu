// task: Perform a grid-based convolution for charge density smoothing (float, shared memory kernel)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: input charge density data (float*), output_data: output charge density data (float*), 
//         width: width of the grid (int), height: height of the grid (int), radius: convolution radius (int)
// bounds: width and height must be positive, radius must be non-negative
// launch: 1D block size (blockSizeX), grid size (gridSizeX) such that gridSizeX * blockSizeX is at least width

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height, int radius) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[17][17];
    int sx = threadIdx.x + radius;
    int sy = threadIdx.y + radius;

    shared[sy][sx] = 0.0f;
    if (x < width && y < height) {
        shared[sy][sx] = input_data[y * width + x];
    }

    __syncthreads();

    float sum = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        for (int j = -radius; j <= radius; ++j) {
            int px = x + i;
            int py = y + j;
            if (px >= 0 && px < width && py >= 0 && py < height) {
                sum += shared[sy + j][sx + i];
            }
        }
    }

    output_data[y * width + x] = sum / ((radius * 2 + 1) * (radius * 2 + 1));
}
