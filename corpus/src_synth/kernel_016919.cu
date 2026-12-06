// task: Compute 2D Forest Fire Model next state, introducing random ignitions.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grid_width: width of the grid
//         grid_height: height of the grid
//         state: input grid of current fire states (0=unburned, 1=burning, 2=burned)
//         next_state: output grid for the next state
//         ignition_prob: probability of a cell igniting
// bounds: <grid_width> and <grid_height> are positive integers
// launch: grid_width * grid_height threads

__device__ float random_float() {
    return __sinf((clock64() + threadIdx.x) * 123.456f);
}

extern "C" __global__ void kernel_entry(int grid_width, int grid_height, const char* state, char* next_state, float ignition_prob) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= grid_width || y < 0 || y >= grid_height) return;

    long long index = static_cast<long long>(y) * grid_width + x;

    next_state[index] = state[index];

    if (state[index] == 1) {
        next_state[index] = 2;
    } else if (random_float() < ignition_prob && state[index] == 0) {
        next_state[index] = 1;
    }

    __syncthreads(); // Added synchronization barrier here

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            int nx = x + dx;
            int ny = y + dy;

            if (nx < 0 || nx >= grid_width || ny < 0 || ny >= grid_height) continue;

            long long nindex = static_cast<long long>(ny) * grid_width + nx;

            if (state[nindex] == 1) {
                next_state[index] = 1;
                break;
            }
        }

        if (next_state[index] == 1) break;
    }
}
