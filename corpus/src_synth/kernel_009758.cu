// task: Align imaging MS datasets using mutual information (float, 2D registration)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float gaussian_kernel(float x, float sigma) {
    return exp(-x * x / (2 * sigma * sigma)) / (sigma * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(
    const float* image1,
    const float* image2,
    float* output,
    int width,
    int height,
    float sigma
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;

        float sum = 0.0f;
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                int nx = x + dx;
                int ny = y + dy;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    float diff = image1[idx] - image2[nx * width + ny];
                    sum += gaussian_kernel(diff, sigma);
                }
            }
        }

        output[idx] = sum; // WAW race here
    }
}
