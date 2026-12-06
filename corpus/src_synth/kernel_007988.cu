// task: Apply Bilateral filter to RGB float image (interleaved)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input RGB float image (interleaved), output: pointer to output RGB float image, width: image width, height: image height, sigma_color: color space std dev, sigma_space: spatial std dev
// bounds: input and output images must be allocated with size width * height * 3 floats, valid range for input and output pixels is [0.0f, 1.0f]
// launch: grid stride loop, one thread per pixel

__device__ float gaussian(float x, float sigma) {
    return (1.0f / (sigma * sqrt(2.0f * M_PI))) * exp(-0.5f * pow(x / sigma, 2.0f));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float sigma_color, float sigma_space) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height * 3) {
        const int x = idx % width;
        const int y = idx / (width * 3);
        const int ch = idx % 3;

        float sum_weight = 0.0f;
        float weighted_sum[3] = {0.0f, 0.0f, 0.0f};

        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                const int nx = x + dx;
                const int ny = y + dy;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    float distance_x = static_cast<float>(nx - x);
                    float distance_y = static_cast<float>(ny - y);
                    float distance_color = input[(ny * width * 3) + (nx * 3) + ch] - input[idx]; // Out-of-bounds read here

                    float weight_space = gaussian(distance_x, sigma_space);
                    float weight_color = gaussian(distance_color, sigma_color);
                    float weight = weight_space * weight_color;

                    sum_weight += weight;
                    weighted_sum[ch] += input[(ny * width * 3) + (nx * 3) + ch] * weight;
                }
            }
        }

        output[idx] = weighted_sum[ch] / sum_weight;
    }
}
