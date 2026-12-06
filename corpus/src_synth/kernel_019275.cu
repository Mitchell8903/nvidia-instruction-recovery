// task: Disparity hole filling by morphological dilation (int16, 3x3 kernel)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input image data in int16 format
// bounds: input is a 2D array with width and height as multiples of blockDim.x and blockDim.y
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height

__device__ __forceinline__ int16_t max(int16_t a, int16_t b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(const int16_t* input, int16_t* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int idx = y * width + x;
    const int16_t center = input[idx];

    int16_t max_value = center;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + j;
            const int ny = y + i;

            if (nx >= width || ny >= height) {
                continue;
            }

            const int nidx = ny * width + nx;
            max_value = max(max_value, input[nidx]);
        }
    }

    output[idx] = max_value; // Injected WAW data race here by removing the atomic write
}
