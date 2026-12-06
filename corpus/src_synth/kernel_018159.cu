// task: Compute Laplacian of Gaussian (LoG) 9x9 (half, fused Gaussian + Laplacian, shared memory)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float gaussian(float x, float sigma) {
    return exp(-0.5f * x * x / (sigma * sigma)) / (sqrt(2 * M_PI) * sigma);
}

__device__ float laplacian_of_gaussian(float sigma) {
    return -1 / (M_PI * sigma * sigma * sigma * sigma) * gaussian(sigma, sigma);
}

extern "C" __global__ void kernel_entry(
    const float* input, char* output,
    int width, int height, float sigma
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        __shared__ float shared[3][3];
        const int half_size = 1; // for 9x9 kernel

        int index = y * width + x;
        float laplacian_value = 0.0f;

        // Load data into shared memory
        if (x - half_size >= 0 && x + half_size < width) {
            shared[1][1] = input[index];
            for (int i = -half_size; i <= half_size; ++i) {
                laplacian_value += gaussian(i, sigma);
            }
        }

        __syncthreads();

        // Compute Laplacian of Gaussian
        if (x - half_size >= 0 && x + half_size < width) {
            for (int j = -half_size; j <= half_size; ++j) {
                laplacian_value -= gaussian(j, sigma);
            }
            output[index] = static_cast<char>(laplacian_value * shared[1][1]);
        }
    }
}
