// task: Local contrast enhancement for better segmentation of faint objects (per-pixel transform)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float mean = 0.0f;
    float variance = 0.0f;
    const int radius = 1; // Local neighborhood radius

    for (int i = -radius; i <= radius; ++i) {
        for (int j = -radius; j <= radius; ++j) {
            long long nx = x + i;
            long long ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                mean += input[ny * width + nx];
            }
        }
    }

    mean /= (2 * radius + 1) * (2 * radius + 1);

    for (int i = -radius; i <= radius; ++i) {
        for (int j = -radius; j <= radius; ++j) {
            long long nx = x + i;
            long long ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float diff = input[ny * width + nx] - mean;
                variance += diff * diff;
            }
        }
    }

    variance /= (2 * radius + 1) * (2 * radius + 1);
    variance = max(variance, 1e-6f);

    __syncthreads(); // Missing barrier here

    float normalized = (input[y * width + x] - mean) / sqrt(variance);
    output[y * width + x] = normalized;
}
