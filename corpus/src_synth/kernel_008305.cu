// task: 3x3 Gaussian blur `float` out-of-place with mirror padding
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input - input image data, output - output image data, width - width of the image, height - height of the image
// bounds: input and output arrays are at least (width+2)x(height+2) in size
// launch: gridDim.x*blockDim.x >= width+2, gridDim.y*blockDim.y >= height+2

__device__ float gaussian(float x, float sigma) {
    return 1.0f / (sigma * sqrt(2.0f * M_PI)) * exp(-0.5f * x * x / (sigma * sigma));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    int x = idx - 1;
    int y = idy - 1;
    float sum = 0.0f;
    float weight_sum = 0.0f;

    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            int px = x + i;
            int py = y + j;
            if (px < 0 || px >= width + 2) px = idx - ((px + 2 * (width + 2)) % (width + 2));
            if (py < 0 || py >= height + 2) py = idy - ((py + 2 * (height + 2)) % (height + 2));

            float weight = gaussian((i * i + j * j), 1.5f);
            sum += input[px * (width + 2) + py] * weight; // oob read
            weight_sum += weight;
        }
    }

    output[idx * width + idy] = sum / weight_sum;
}
