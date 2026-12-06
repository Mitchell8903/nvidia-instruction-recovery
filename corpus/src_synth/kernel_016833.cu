// task: Propagate 2D Majority Rule Cellular Automata next state for int8 cells with Moore neighborhood and periodic boundaries.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    int8_t count[2] = {0};
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const long long nx = (x + width + dx) % width;
            const long long ny = (y + height + dy) % height;
            count[input[ny * width + nx] + 1]++;
        }
    }

    // Remove the if guard to cause WAW race
    output[y * width + x] = (count[0] > count[1]) ? -1 : 1;
}
