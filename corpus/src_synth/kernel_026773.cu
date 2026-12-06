// task: Generate dHash from 9x8 int8_t image comparing horizontal neighbors (signed differences)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t *input, char *output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width - 1 || y >= height) {
        return;
    }

    long long hash = 0;

    for (int i = 0; i < 8; ++i) {
        int8_t diff = input[y * width + x] - input[y * width + x + 1];
        hash <<= 1;
        if (diff > 0) {
            hash |= 1;
        }
    }

    // Removed __syncthreads()
    output[y * width / 8 + x / 8] = static_cast<char>(hash);
}
