// task: Adaptive SSD cost (uint8, 5x5 window, adaptive thresholds)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input image data, shape [height, width]
// bounds: height and width are multiples of 5
// launch: gridDim.x = (width + 4) / 5, blockDim.x = 5

extern "C" __global__ void kernel_entry(const unsigned char* data, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ unsigned char shared[25];

    // Load data into shared memory
    for (int dy = 0; dy < 5; ++dy) {
        for (int dx = 0; dx < 5; ++dx) {
            int idx = (y + dy) * width + x + dx;
            if (idx >= width * height) break;
            shared[dy * 5 + dx] = data[idx];
        }
    }

    // Remove the synchronization barrier
    // __syncthreads();

    // Calculate SSD cost
    float sum = 0.0f;
    for (int i = 0; i < 25; ++i) {
        int diff = shared[i] - 128;
        sum += diff * diff;
    }

    output[y * width + x] = sum;
}
