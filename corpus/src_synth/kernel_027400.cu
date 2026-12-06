// task: Perform non-local means denoising as a pre-processing step (float, patch-based)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, char* mask, int width, int height, int patch_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int patch_half = patch_size / 2;
    float sum = 0.0f;
    float weight_sum = 0.0f;

    for (int i = -patch_half; i <= patch_half; ++i) {
        for (int j = -patch_half; j <= patch_half; ++j) {
            const int xi = x + i;
            const int yi = y + j;

            if (xi >= 0 && xi < width && yi >= 0 && yi < height) {
                float distance = 0.0f;
                for (int k = -patch_half; k <= patch_half; ++k) {
                    for (int l = -patch_half; l <= patch_half; ++l) {
                        const int nx = xi + k;
                        const int ny = yi + l;

                        if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                            float diff = input[yi * width + xi] - input[ny * width + nx];
                            distance += diff * diff;
                        }
                    }
                }

                const float weight = exp(-distance / patch_size);
                sum += input[yi * width + xi] * weight;
                weight_sum += weight;

                if (mask[yi * width + xi]) {
                    output[yi * width + xi] = sum / weight_sum;
                }
            }
        }
    }

    __syncthreads();
}
