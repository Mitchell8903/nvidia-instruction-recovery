// task: Float 2D Median filter (3x3 window)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: input float array with width * height elements
// bounds: width and height must be at least 3, no padding
// launch: gridDim.x = (width - 2), gridDim.y = (height - 2)
extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    const int x = blockIdx.x + 1;
    const int y = blockIdx.y + 1;

    if (x >= width - 1 || y >= height - 1) return;

    __shared__ float shared[9];
    int idx = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            shared[idx++] = input_data[(y + i) * width + x + j];
        }
    }

    if (threadIdx.x < 3) __syncthreads(); // Injected barrier divergence

    float values[9] = {0};
    idx = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            values[idx++] = shared[i * 3 + j];
        }
    }

    float median = values[4]; // 3x3 window has 9 elements, middle one is the 5th when sorted
    output_data[y * width + x] = median;
}
