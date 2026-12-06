// task: Compute Scharr X gradient for float image
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input image data (float), width: width of the image in pixels, height: height of the image in pixels
// bounds: width > 0, height > 0
// launch: grid stride loop, shared memory size not fixed

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) return;

    __shared__ float shared[3][3];
    
    int idx = y * width + x;
    shared[0][0] = input[idx - width - 1];
    shared[0][1] = input[idx - width];
    shared[0][2] = input[idx - width + 1];
    shared[1][0] = input[idx - 1];
    shared[1][1] = input[idx];
    shared[1][2] = input[idx + 1];
    shared[2][0] = input[idx + width - 1];
    shared[2][1] = input[idx + width];
    shared[2][2] = input[idx + width + 1];

    // Removed __syncthreads() to introduce RAW race
    float Gx = (-3.0f) * (shared[0][0] + shared[2][0]) +
               (10.0f) * (shared[0][1] + shared[2][1]) -
               (3.0f) * (shared[0][2] + shared[2][2]);

    input[idx] = Gx;
}
