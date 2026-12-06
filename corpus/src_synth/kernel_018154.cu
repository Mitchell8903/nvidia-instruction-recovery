// task: Compute Prewitt Y gradient (float32, explicit L2 cache hint `__ldg`)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    // args:   input (input image data), output (output gradient data), width (image width), height (image height)
    // bounds: 0 <= x < width, 0 <= y < height
    // launch: gridDim.x * blockDim.x must be at least width, gridDim.y * blockDim.y must be at least height

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float shared[3];

    // Load data with L2 cache hint
    shared[0] = __ldg(&input[(y - 1) * width + x - 1]);
    shared[1] = __ldg(&input[y * width + x - 1]);
    shared[2] = __ldg(&input[(y + 1) * width + x - 1]);

    // Remove __syncthreads() here to introduce a race
    // __syncthreads();

    // Compute Prewitt Y gradient
    float grad_y = shared[0] - shared[2];

    output[y * width + x] = grad_y;
}
