// task: Evolve 2D Cyclic CA (N=16) next state for `int8` cells with von Neumann neighborhood and periodic boundaries, using `int16_t` for state and shared memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prev_state: input grid of int8_t cells, next_state: output grid of int16_t cells
// bounds: grid size is 16x16, periodic boundaries
// launch: 2D grid (16, 16), block (16, 16)

extern "C" __global__ void kernel_entry(int8_t* prev_state, int16_t* next_state) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 16 || y >= 16) return;

    int sum = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const int nx = (x + dx + 16) % 16;
            const int ny = (y + dy + 16) % 16;
            sum += prev_state[ny * 16 + nx];
        }
    }

    // Removed __syncthreads() to introduce a race
    next_state[y * 16 + x] = static_cast<int16_t>(sum);
}
