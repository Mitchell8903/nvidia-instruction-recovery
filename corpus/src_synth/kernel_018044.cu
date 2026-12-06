// task: Compute Gaussian blur 5x5 (uint8, global memory, out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input image, output: output image, width: image width, height: image height
// bounds: width > 4, height > 4
// launch: grid stride loop, bounds checked

extern "C" __global__ void kernel_entry(const unsigned char* __restrict__ input, unsigned char* __restrict__ output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 2 || x >= width - 2 || y < 2 || y >= height - 2) {
        output[y * width + x] = input[y * width + x];
        return;
    }

    __shared__ unsigned char shared[5][5];

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            shared[i + 2][j + 2] = input[(y + i) * width + x + j];
        }
    }

    __syncthreads();

    int sum = 0;
    float weightSum = 0.0f;

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            const float weight = exp(-(i * i + j * j) / 8.0f);
            sum += shared[i + 1][j + 1] * static_cast<int>(weight); // out-of-bounds read here
            weightSum += weight;
        }
    }

    output[y * width + x] = static_cast<unsigned char>(sum / weightSum);
}
