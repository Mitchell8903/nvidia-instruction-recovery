// task: Compute local image variance for `float` adaptive embedding strength.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height
// bounds: width and height must be positive integers
// launch: gridDim.x * blockDim.x should equal height

extern "C" __global__ void kernel_entry(const float* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= height) return;

    const int idx = x * width;
    float sum = 0.0f;
    float squaresum = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + i;
            if (nx < 0 || nx >= height) continue;

            const int ny = idx + j * width;
            sum += input[ny];
            squaresum += input[ny] * input[ny];
        }
    }

    float mean = sum / 9.0f;
    float variance = squaresum / 9.0f - mean * mean;

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x - 1) {
        __syncthreads();
    }

    // Write the result to global memory or shared memory as needed
}
