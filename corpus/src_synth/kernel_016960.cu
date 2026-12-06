// task: Evolve 2D Cyclic CA (N=12) next state for `int8` cells with von Neumann neighborhood and periodic boundaries, using `unsigned short` for state.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   states: input 2D array of int8_t, N=12 cells per dimension
// bounds: gridDim.x * blockDim.x == 144, blockDim.y == 1
// launch: 1 thread per cell

__device__ unsigned short evolve_cell(int8_t* states, int x, int y) {
    const int N = 12;
    unsigned short neighbors = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = (x + dx + N) % N;
            int ny = (y + dy + N) % N;
            neighbors += states[ny * N + nx];
        }
    }

    unsigned short current_state = static_cast<unsigned short>(states[y * N + x]);
    unsigned short new_state = 0;

    if (current_state == 1 && (neighbors == 2 || neighbors == 3)) {
        new_state = 1;
    } else if (current_state == 0 && neighbors == 3) {
        new_state = 1;
    }

    return new_state;
}

extern "C" __global__ void kernel_entry(int8_t* states, unsigned short* next_states) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Remove the if (y == 0) guard to allow multiple threads to write to the same address
    next_states[y * 12 + x] = evolve_cell(states, x, y);
}
