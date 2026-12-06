// task: Truncated SAD cost (uint8, 5x5 window, shared memory, max_diff=32)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define WINDOW_SIZE 5
#define MAX_DIFF 32

__device__ unsigned sad(const char* a, const char* b) {
    unsigned sum = 0;
    for (int i = 0; i < WINDOW_SIZE * WINDOW_SIZE; ++i) {
        int diff = static_cast<int>(a[i]) - static_cast<int>(b[i]);
        if (diff < 0) diff = -diff;
        if (diff > MAX_DIFF) break;
        sum += diff;
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const char* a, const char* b, unsigned* result, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - WINDOW_SIZE + 1 && y < height - WINDOW_SIZE + 1) {
        unsigned local_sad = 0;
        for (int i = 0; i < WINDOW_SIZE; ++i) {
            for (int j = 0; j < WINDOW_SIZE; ++j) {
                int idx_a = (y + i) * width + x + j;
                int idx_b = (y + i) * width + x + j + WINDOW_SIZE;
                local_sad += abs(a[idx_a] - b[idx_b]);
            }
        }
        atomicAdd(result, local_sad);  // Removed __syncthreads() here
    }
}
