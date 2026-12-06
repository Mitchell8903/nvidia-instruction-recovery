// task: Laplacian of Gaussian (LoG) 5x5 filter `float` out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float gaussian(float x, float sigma) {
    return exp(-(x * x) / (2 * sigma * sigma)) / (sigma * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height,
    float sigma
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float laplacianOfGaussian = 0.0f;

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= width || ny >= height) continue;

            float dx = i * gaussian(abs(i), sigma);
            float dy = j * gaussian(abs(j), sigma);

            laplacianOfGaussian += input[ny * width + nx] * dx * dy;
        }
    }

    // Remove __syncthreads()
    output[y * width + x] = laplacianOfGaussian; // Race condition here
}
