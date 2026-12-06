// task: Compute pressure and store intermediate kernel gradients in shared memory (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, float *grad_input, float *grad_output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s_grad_output[16][16];
    __shared__ float s_grad_input[16][16];

    // Load data into shared memory
    const int tile_x = x / 16;
    const int tile_y = y / 16;
    s_grad_output[threadIdx.y][threadIdx.x] = grad_output[y * width + x];
    s_grad_input[threadIdx.y][threadIdx.x] = grad_input[y * width + x];

    __syncthreads();

    // Compute pressure and store intermediate gradients
    if (x < width && y < height) {
        float pressure = output[y * width + x];
        float intermediate_gradient = pressure * s_grad_output[threadIdx.y][threadIdx.x] - s_grad_input[threadIdx.y][threadIdx.x];
        grad_input[y * width + x] = intermediate_gradient;
    }
}
