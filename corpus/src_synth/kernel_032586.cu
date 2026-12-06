// task: Blob detection (float, Laplacian of Gaussian, scale-space)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * static_cast<long long>(width) + x;

        float laplacian = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int nx = x + i;
                int ny = y + j;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    laplacian += input[ny * static_cast<long long>(width) + nx];
                }
            }
        }

        // Removed __syncthreads()
        output[idx] = laplacian - scale * input[idx];
    }
}
