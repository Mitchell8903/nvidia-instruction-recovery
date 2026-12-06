// task: Determine 2D Wireworld next state, detecting short circuits and open circuits.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grid_size_x: int - width of the grid
//         grid_size_y: int - height of the grid
//         current_state: char* - pointer to the current state of the grid (1D)
//         next_state: char* - pointer to the next state of the grid (1D)
// bounds: 0 <= x < grid_size_x, 0 <= y < grid_size_y
// launch: 1 block per row, each thread processes one cell

extern "C" __global__ void kernel_entry(int grid_size_x, int grid_size_y, char* current_state, char* next_state) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(grid_size_x * grid_size_y)) return;

    const int x = idx % grid_size_x;
    const int y = idx / grid_size_x;

    // Determine the current cell type
    const char current_cell = current_state[idx];

    switch (current_cell) {
        case 0:  // EMPTY
            next_state[idx] = 0;
            break;
        case 1:  // HEAD
            // Find the tail in the direction of the head's arrow
            int dx, dy;
            if (current_state[(y * grid_size_x + x - 1 + grid_size_x) % grid_size_x + y * grid_size_x] == 2) {
                dx = -1; dy = 0;
            } else if (current_state[y * grid_size_x + ((x + 1) % grid_size_x)] == 2) {
                dx = 1; dy = 0;
            } else if (current_state[(y - 1 + grid_size_y) % grid_size_y * grid_size_x + x] == 2) {
                dx = 0; dy = -1;
            } else if (current_state[y * grid_size_x + x + grid_size_x] == 2) {
                dx = 0; dy = 1;
            } else {
                next_state[idx] = 0; // Open circuit
                break;
            }

            // Check for short circuit
            int cx = x, cy = y;
            while (true) {
                cx += dx;
                cy += dy;
                const long long ci = ((cy % grid_size_y + grid_size_y) % grid_size_y * grid_size_x + (cx % grid_size_x + grid_size_x) % grid_size_x);
                if (ci == idx) {
                    next_state[idx] = 0; // Short circuit
                    break;
                }
                if (current_state[ci] != 1) break;
            }

            if (next_state[idx] != 0) {
                next_state[idx] = 2; // Tail
            } else {
                next_state[idx] = 1; // Head
            }
            break;
        case 2:  // TAIL
            next_state[idx] = 1; // Head (tail moves to the head)
            break;
    }
}
