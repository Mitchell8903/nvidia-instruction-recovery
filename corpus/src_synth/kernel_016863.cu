// task: Compute 2D Forest Fire Model next state, also calculating forest density.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   grid_size (int): dimensions of the forest grid
// bounds: grid_size > 0 and is power of 2 for simplicity
// launch: 1D grid with blockDim.x = gridDim.x * blockDim.y = grid_size

extern "C" __global__ void kernel_entry(char* forest, float* density, int* state, int* burn_time, int* neighbors, char* next_state, int grid_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size * grid_size) return;

    const int x = idx % grid_size;
    const int y = idx / grid_size;
    const int neighbor_count = 8; // 8 neighbors in a 2D grid

    float sum_state = 0.0f;
    float sum_density = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            const int nx = x + i;
            const int ny = y + j;
            if (nx >= 0 && nx < grid_size && ny >= 0 && ny < grid_size) {
                const long long neighbor_idx = (ny * grid_size) + nx;
                sum_state += state[neighbor_idx];
                sum_density += density[neighbor_idx];
            }
        }
    }

    // Calculate next state and update
    if (state[idx] == 1) { // Tree is burning
        next_state[idx] = 2; // Burned
        burn_time[idx]++;
    } else if (state[idx] == 0 && sum_state >= neighbor_count / 2.0f) { // Tree catches fire
        next_state[idx] = 1; // Burning
        burn_time[idx] = 1;
    } else {
        next_state[idx] = state[idx]; // No change
    }

    // Update density
    density[idx] = sum_density / neighbor_count;

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x - 1) {
        __syncthreads();
    }
}
