// task: 2D Jacobi iteration for Laplace equation with texture memory input (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define THREADS_X 16
#define THREADS_Y 16

extern "C" __global__ void kernel_entry(float *output, const float *input, int width, int height) {
    // args:   output - pointer to the output array (float*), input - pointer to the input array (const float*), width - width of the array (int), height - height of the array (int)
    // bounds: width > 0, height > 0
    // launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        output[y * width + x] = input[y * width + x];
        return;
    }

    __shared__ float s_input[THREADS_Y + 2][THREADS_X + 2];

    int sx = threadIdx.x + 1;
    int sy = threadIdx.y + 1;

    s_input[sy][sx] = input[y * width + x];

    if (threadIdx.x == 0) {
        s_input[sy][0] = input[y * width + x - 1];
    }

    // Removed __syncthreads() here
    if (threadIdx.x == THREADS_X - 1) {
        s_input[sy][THREADS_X + 1] = input[y * width + x + 1];
    }

    __syncthreads();

    float sum = s_input[sy-1][sx] + s_input[sy+1][sx] + s_input[sy][sx-1] + s_input[sy][sx+1];
    output[y * width + x] = (sum - 4 * s_input[sy][sx]) / 4;
}
