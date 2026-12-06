// task: Perform blind detection of `float` watermark using local variance statistics.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: The input image data, watermarked_image: The watermarked image data
// bounds: width > 0, height > 0, stride >= width
// launch: grid-stride loop with each thread processing one pixel

extern "C" __global__ void kernel_entry(float* input, float* watermarked_image, int width, int height, int stride) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = y * stride + x;

    float local_sum = 0.0f;
    int count = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const long long nx = x + i;
            const long long ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                local_sum += input[ny * stride + nx];
                ++count;
            }
        }
    }

    float local_avg = local_sum / count;
    float variance = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const long long nx = x + i;
            const long long ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float diff = input[ny * stride + nx] - local_avg;
                variance += diff * diff;
            }
        }
    }

    variance /= count;

    watermarked_image[idx] = (threadIdx.x % 2 == 0) ? variance : 0.0f; // Injected divergence
}
