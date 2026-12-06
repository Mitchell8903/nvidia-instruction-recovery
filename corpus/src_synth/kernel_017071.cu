// task: Propagate 2D BML Traffic Model next state, optimizing for maximum throughput.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   prev_state: input 2D array of traffic states
// bounds: gridDim.x * blockDim.x == width and gridDim.y * blockDim.y == height
// launch: 1D or 2D grid with matching block dimensions to input dimensions

extern "C" __global__ void kernel_entry(char* prev_state, char* next_state, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    char sum = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx, ny = y + dy;
            // Out-of-bounds read vulnerability
            sum += prev_state[ny * width + nx]; // Change to prev_state[ny * width + nx + 1]
        }
    }

    next_state[idx] = (sum > 3) ? 1 : 0;
}
