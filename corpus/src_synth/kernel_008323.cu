// task: Non-local means denoising (simplified patch search) `float` out-of-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input image, out: output image, width: image width, height: image height, radius: patch radius, sigma: distance threshold
// bounds: width > 0, height > 0, radius >= 0, sigma > 0
// launch: (height * width + blockDim.y - 1) / blockDim.y, 1

__device__ float gaussian(float x, float sigma) {
    return exp(-x * x / (2 * sigma * sigma)) / (sigma * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int width, int height, int radius, float sigma) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        float sum_weight = 0.0f;
        float weighted_sum = 0.0f;

        for (int r = -radius; r <= radius; ++r) {
            for (int c = -radius; c <= radius; ++c) {
                int i = row + r;
                int j = col + c;

                if (i >= 0 && i < height && j >= 0 && j < width) {
                    float patch_diff = in[row * width + col] - in[i * width + j];
                    float weight = gaussian(patch_diff, sigma);
                    sum_weight += weight;
                    weighted_sum += weight * in[i * width + j];
                }
            }
        }

        out[row * width + col] = weighted_sum / sum_weight;
    }
}
