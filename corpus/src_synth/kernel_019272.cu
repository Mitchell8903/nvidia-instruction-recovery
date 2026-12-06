// task: Disparity map bilateral filtering (float, 7x7 window, shared memory, color guidance)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float gaussian(float x) {
    const float sigma = 2.5f;
    return exp(-x * x / (2 * sigma * sigma)) / (sigma * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height, int radius) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        __shared__ float shared_input[7 * 7];

        int x_start = max(0, idx - radius);
        int y_start = max(0, idy - radius);
        int x_end = min(width, idx + radius + 1);
        int y_end = min(height, idy + radius + 1);

        // Load data into shared memory
        for (int i = x_start; i < x_end; ++i) {
            for (int j = y_start; j < y_end; ++j) {
                shared_input[(i - x_start + radius) * 7 + (j - y_start + radius)] = input[j * width + i];
            }
        }

        __syncthreads();

        float sum_weight = 0.0f;
        float sum_value = 0.0f;

        for (int i = -radius; i <= radius; ++i) {
            for (int j = -radius; j <= radius; ++j) {
                int x = idx + i;
                int y = idy + j;

                if (x >= 0 && x < width && y >= 0 && y < height) {
                    float weight = gaussian(i) * gaussian(j);
                    sum_weight += weight;
                    sum_value += shared_input[(i + radius) * 7 + (j + radius + 1)] * weight; // Out-of-bounds read
                }
            }
        }

        output[idy * width + idx] = sum_value / sum_weight;
    }
}
