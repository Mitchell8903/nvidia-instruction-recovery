// task: Apply 3x3 Box blur to int8_t image with shared memory tiling
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data (int8_t), output: output image data (int8_t), width: image width, height: image height
// bounds: width >= 3, height >= 3
// launch: grid stride loop

__device__ int clamp(int value, int min, int max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(const int8_t* input, int8_t* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ int8_t shared[3][3];
    int sum = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int px = clamp(x + i, 0, width - 1);
            const int py = clamp(y + j, 0, height - 1);
            shared[i + 1][j + 1] = input[py * width + px];
        }
    }

    __syncthreads();

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            sum += static_cast<int>(shared[i][j]);
        }
    }

    output[y * width + x] = static_cast<int8_t>(clamp(sum / 9, -128, 127));
}
