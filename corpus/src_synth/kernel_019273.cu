// task: Disparity map bilateral filtering (half, 9x9 window, shared memory, intensity guidance)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = static_cast<long long>(y) * width + x;

    __shared__ char sharedMem[9][9];

    // Load 9x9 window into shared memory
    for (int dy = -4; dy <= 4; ++dy) {
        for (int dx = -4; dx <= 4; ++dx) {
            int sx = x + dx;
            int sy = y + dy;
            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                sharedMem[dy + 4][dx + 4] = input[sy * width + sx];
            } else {
                sharedMem[dy + 4][dx + 4] = 0; // Clamp out-of-bounds values
            }
        }
    }
    __syncthreads();

    int sum = 0;
    for (int dy = -4; dy <= 4; ++dy) {
        for (int dx = -4; dx <= 4; ++dx) {
            sum += static_cast<int>(sharedMem[dy + 4][dx + 4]);
        }
    }

    output[idx] = static_cast<char>(sum / 81);
}
