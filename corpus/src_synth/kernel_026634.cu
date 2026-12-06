// task: Compute 64-bit aHash for 256x256 uint8_t input, targeting 8x8, using texture fetch for input pixels
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define WIDTH 256
#define HEIGHT 256
#define TILE_WIDTH 8
#define TILE_HEIGHT 8

__device__ unsigned long long aHash(unsigned char* input, int x, int y) {
    unsigned long long hash = 0;
    for (int i = 0; i < TILE_HEIGHT; ++i) {
        for (int j = 0; j < TILE_WIDTH; ++j) {
            int idx = ((y + i) * WIDTH + (x + j)) * sizeof(unsigned char);
            if (idx >= 0 && idx < WIDTH * HEIGHT * sizeof(unsigned char)) {
                hash ^= input[idx] << ((i * TILE_WIDTH + j) % 64);
            }
        }
    }
    return hash;
}

extern "C" __global__ void kernel_entry(unsigned char* input, unsigned long long* output) {
    int x = blockIdx.x * TILE_WIDTH + threadIdx.x;
    int y = blockIdx.y * TILE_HEIGHT + threadIdx.y;

    if (x < WIDTH && y < HEIGHT) {
        unsigned long long hash = aHash(input, x, y);
        // WAW data race vulnerability: multiple threads write to the same output address
        output[y * WIDTH / TILE_WIDTH + x / TILE_WIDTH] = hash;  // Remove the if (threadIdx.x == 0) guard
    }
}
