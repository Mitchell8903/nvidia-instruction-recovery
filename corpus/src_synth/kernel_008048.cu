// task: Apply 3x3 Gaussian blur to 4-channel RGBA float image (interleaved)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input image data, width: image width in pixels, height: image height in pixels, output: pointer to output image data
// bounds: width and height must be positive, output array must have enough space for the input image
// launch: grid size (width/32, height/32), block size (32, 32, 1)

__device__ float gaussian(float x, float sigma) {
    return exp(-(x * x) / (2 * sigma * sigma)) / (sigma * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(const float* input, int width, int height, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const float sigma = 1.5f;
    const float kernel[3][3] = {
        {0.0625, 0.1875, 0.0625},
        {0.1875, 0.4375, 0.1875},
        {0.0625, 0.1875, 0.0625}
    };

    float sum[4] = {0.0f};
    int count = 0;

    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int nx = idx + kx;
            int ny = idy + ky;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum[0] += input[(ny * width + nx) * 4] * kernel[ky + 1][kx + 1];
                sum[1] += input[(ny * width + nx) * 4 + 1] * kernel[ky + 1][kx + 1];
                sum[2] += input[(ny * width + nx) * 4 + 2] * kernel[ky + 1][kx + 1];
                sum[3] += input[(ny * width + nx) * 4 + 3] * kernel[ky + 1][kx + 1];
                count++;
            }
        }
    }

    // Removed the barrier to introduce WAR data race
    // __syncthreads();

    if (count > 0) {
        output[idy * width * 4 + idx * 4] = sum[0] / count;
        output[idy * width * 4 + idx * 4 + 1] = sum[1] / count;
        output[idy * width * 4 + idx * 4 + 2] = sum[2] / count;
        output[idy * width * 4 + idx * 4 + 3] = sum[3] / count;
    }
}
