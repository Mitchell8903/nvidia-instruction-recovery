// task: Cost aggregation with anisotropic Gaussian (float, direction dependent sigma)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ sigmas,
    int width, int height, int channels) {

    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const float* input_row = &input[y * width * channels];
    float* output_row = &output[y * width * channels];

    const float* sigma_row = &sigmas[y * width];

    for (int c = 0; c < channels; ++c) {
        float acc = 0.0f;
        float weight_sum = 0.0f;

        for (long long dx = -2; dx <= 2; ++dx) {
            const long long nx = x + dx;
            if (nx >= 0 && nx < width) {
                for (long long dy = -2; dy <= 2; ++dy) {
                    const long long ny = y + dy;
                    if (ny >= 0 && ny < height) {
                        float distance = sqrtf(dx * dx + dy * dy);
                        float sigma = sigma_row[nx];
                        float weight = expf(-(distance * distance) / (2.0f * sigma * sigma));
                        acc += input_row[(ny * width + nx) * channels + c] * weight;
                        weight_sum += weight;
                    }
                }
            }
        }

        output_row[c] = acc / weight_sum;
    }
}
