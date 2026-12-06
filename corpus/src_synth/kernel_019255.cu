// task: Cost aggregation with L2 norm (float, 5x5 window)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float pointer to input image, output: float pointer to output buffer
// bounds: width and height are multiples of 5, input is at least width*height in size
// launch: gridDim.x * blockDim.x >= width / 5, gridDim.y * blockDim.y >= height / 5
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int tile_width = 5;
    const int tile_height = 5;

    __shared__ float shared[tile_height][tile_width];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Load data into shared memory
        shared[threadIdx.y][threadIdx.x] = input[y * width + x];
        // Remove __syncthreads() here

        float sum = 0.0f;
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                int xi = x + i;
                int yi = y + j;

                if (xi >= 0 && xi < width && yi >= 0 && yi < height) {
                    float val = shared[yi % tile_height][xi % tile_width];
                    sum += val * val;
                }
            }
        }

        // Store result in output buffer
        int idx = y * width + x;
        output[idx] = sqrtf(sum);
    }
}
