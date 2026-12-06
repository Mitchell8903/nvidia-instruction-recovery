// task: Compute local variance filter for float image
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img: input 2D float image
// bounds: img is a valid pointer to a 2D array with at least width and height elements
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* img, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        float mean = 0.0f;
        float variance = 0.0f;

        // Compute mean of the neighborhood
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                const int nx = x + i;
                const int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += img[ny * width + nx];
                }
            }
        }
        mean = sum / 9.0f;

        // Compute variance of the neighborhood
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                const int nx = x + i;
                const int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    variance += (img[ny * width + nx] - mean) * (img[ny * width + nx] - mean);
                }
            }
        }
        variance /= 9.0f;

        // Store the result
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
        img[y * width + x] = variance;
    }
}
