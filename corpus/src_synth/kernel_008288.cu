// task: 5x5 Gaussian blur `float` out-of-place using shared memory
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int width,
    int height
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s_data[16];

    // Load data into shared memory
    int idx = y * width + x;
    s_data[threadIdx.y * 4 + threadIdx.x] = input[idx];
    // Removed __syncthreads() here

    // Apply Gaussian blur kernel (5x5)
    float sum = 0.0f;
    for (int ky = -2; ky <= 2; ++ky) {
        for (int kx = -2; kx <= 2; ++kx) {
            int nx = x + kx;
            int ny = y + ky;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += s_data[(ny % blockDim.y) * blockDim.x + (nx % blockDim.x)] *
                       exp(-(kx * kx + ky * ky) / 2.0f);
            }
        }
    }

    // Store the result in output
    output[idx] = sum;
}
