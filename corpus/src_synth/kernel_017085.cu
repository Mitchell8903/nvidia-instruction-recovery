// task: Propagate 2D BML Traffic Model next state, dynamically adjusting car densities.
// injection_type: safe

#include <cuda_runtime.h>

// args:   prev_state: Pointer to the previous state of the traffic grid
//        curr_state: Pointer to the current state where the next state will be computed
//        density:    Current density value to be applied to all cells
// bounds: grid dimensions are non-negative and provided in blockDim and gridDim
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

extern "C" __global__ void kernel_entry(char* prev_state, char* curr_state, float density) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    const long long width = gridDim.x * blockDim.x;
    const long long height = gridDim.y * blockDim.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    // Bounds-check shared memory access
    __shared__ char shared_state[32][32];
    int local_x = threadIdx.x % 32;
    int local_y = threadIdx.y % 32;

    if (local_x == 0 && local_y == 0) {
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                long long neighbor_x = x + i;
                long long neighbor_y = y + j;

                if (neighbor_x >= 0 && neighbor_x < width && neighbor_y >= 0 && neighbor_y < height) {
                    shared_state[local_y + i + 1][local_x + j + 1] = prev_state[neighbor_y * width + neighbor_x];
                }
            }
        }
    }

    __syncthreads();

    // Compute next state based on the density and neighbors
    char curr_value = shared_state[local_y + 1][local_x + 1];
    float new_density = density;
    if (curr_value == 255) {
        new_density *= 0.9; // Example rule: reduce density for occupied cells
    }

    int next_value = static_cast<int>(new_density * 255);
    curr_state[y * width + x] = static_cast<char>(next_value);
}
