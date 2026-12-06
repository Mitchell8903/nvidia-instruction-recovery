// task: Grayscale Laplacian of Gaussian 5x5 (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid stride loop

__device__ float laplacian_of_gaussian_5x5(float x) {
    static const float kernel[25] = {
        -1.0f/24.0f, -1.0f/12.0f, -1.0f/6.0f, -1.0f/12.0f, -1.0f/24.0f,
        -1.0f/12.0f,  3.0f/8.0f,  5.0f/8.0f,  3.0f/8.0f, -1.0f/12.0f,
        -1.0f/6.0f,   5.0f/8.0f, 17.0f/8.0f,  5.0f/8.0f, -1.0f/6.0f,
        -1.0f/12.0f,  3.0f/8.0f,  5.0f/8.0f,  3.0f/8.0f, -1.0f/12.0f,
        -1.0f/24.0f, -1.0f/12.0f, -1.0f/6.0f, -1.0f/12.0f, -1.0f/24.0f
    };
    float sum = 0.0f;
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            sum += kernel[i * 5 + j] * x;
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    float value = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            long long r = row + i;
            long long c = col + j;
            if (r >= 0 && r < height && c >= 0 && c < width) {
                value += input[r * width + c];
            }
        }
    }

    __syncthreads(); // Introduce barrier divergence
    output[row * width + col] = laplacian_of_gaussian_5x5(value);
}
