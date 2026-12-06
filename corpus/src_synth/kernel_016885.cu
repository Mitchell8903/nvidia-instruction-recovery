// task: Update 2D GoL next state (B36/S23 - "HighLife") for int8 cells with Moore neighborhood and periodic boundaries, using texture memory.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ inline char highlife(int x, int y, const __restrict__ int8_t* data, int width) {
    char live_neighbors = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = (x + dx + width) % width;
            int ny = (y + dy + width) % width;
            live_neighbors += data[ny * width + nx]; // OOB read here
        }
    }
    return (live_neighbors == 3 || (live_neighbors == 2 && data[y * width + x]));
}

extern "C" __global__ void kernel_entry(int8_t* __restrict__ out, int8_t* __restrict__ in, int width) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= width) return;

    char next_state = highlife(x, y, in, width);
    out[y * width + x] = static_cast<int8_t>(next_state);
}
