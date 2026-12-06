// task: Multi-scale contrast enhancement (float, difference of Gaussians)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input image data, output: output image data, width: image width, height: image height, scale_factor: scale factor for Gaussian kernel, sigma1: standard deviation of first Gaussian, sigma2: standard deviation of second Gaussian
// bounds: width > 0, height > 0, scale_factor > 0, sigma1 > 0, sigma2 > 0
// launch: grid-stride loop with dynamic shared memory

__device__ float gaussian(float x, float sigma) {
    return exp(-x * x / (2.0f * sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float scale_factor, float sigma1, float sigma2) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        float weight_sum = 0.0f;

        for (int i = -4; i <= 4; ++i) {
            for (int j = -4; j <= 4; ++j) {
                const int xx = x + i * scale_factor;
                const int yy = y + j * scale_factor;

                if (xx >= 0 && xx < width && yy >= 0 && yy < height) {
                    const float dist_x = (i - 2.0f) / sigma1;
                    const float dist_y = (j - 2.0f) / sigma2;
                    const float weight = gaussian(dist_x, sigma1) * gaussian(dist_y, sigma2);
                    sum += input[yy * width + xx] * weight; // Read before write
                    weight_sum += weight;
                }
            }
        }

        output[y * width + x] = sum / weight_sum;
    }
}
