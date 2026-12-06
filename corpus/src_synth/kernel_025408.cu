// task: Perform Average Pooling 2D (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define WINDOW_SIZE 2

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int width, 
    int height, 
    int channels)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[WINDOW_SIZE][WINDOW_SIZE];

    int index = 0;
    for (int c = 0; c < channels; ++c) {
        for (int i = -1; i <= WINDOW_SIZE / 2; ++i) {
            for (int j = -1; j <= WINDOW_SIZE / 2; ++j) {
                int sx = x + j;
                int sy = y + i;

                if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                    shared[i + 1][j + 1] = input[(sy * width + sx) * channels + c];
                } else {
                    shared[i + 1][j + 1] = 0.0f;
                }
            }
        }

        // Remove __syncthreads() here to introduce the race
        // __syncthreads();

        float sum = 0.0f;
        for (int i = 1; i <= WINDOW_SIZE; ++i) {
            for (int j = 1; j <= WINDOW_SIZE; ++j) {
                sum += shared[i][j];
            }
        }

        output[(y * width + x) * channels + c] = sum / (WINDOW_SIZE * WINDOW_SIZE);
    }
}
