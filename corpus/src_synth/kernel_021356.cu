// task: Onlooker bee phase: generate neighbor food sources and update (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* global_food_sources, float* local_food_sources, char* visited_flags, int num_bees, int grid_size) {
    const int bee_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (bee_id >= num_bees) return;

    // Calculate neighbor indices
    long long x = bee_id % grid_size;
    long long y = bee_id / grid_size;
    long long neighbors[4] = {
        ((x > 0) ? (y * grid_size + (x - 1)) : -1),  // Left
        ((x < grid_size - 1) ? (y * grid_size + (x + 1)) : -1),  // Right
        ((y > 0) ? ((y - 1) * grid_size + x) : -1),  // Up
        ((y < grid_size - 1) ? ((y + 1) * grid_size + x) : -1)   // Down
    };

    __shared__ float shared_food[4];
    for (int i = 0; i < 4; ++i) {
        if (neighbors[i] >= 0 && neighbors[i] < grid_size * grid_size) {
            shared_food[i] = global_food_sources[neighbors[i]];
        } else {
            shared_food[i] = -1.0f;  // Invalid value
        }
    }
    __syncthreads();

    // Update local food sources with neighbor values
    for (int i = 0; i < 4; ++i) {
        if (shared_food[i] != -1.0f && !visited_flags[neighbors[i]]) {
            // WAW race vulnerability: multiple threads write to the same memory address without coordination
            local_food_sources[bee_id] += shared_food[i];
            visited_flags[neighbors[i]] = 1;
        }
    }
}
