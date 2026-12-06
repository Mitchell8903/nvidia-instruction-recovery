// task: Update pheromone trails based on ant paths (float, `atomicAdd`).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   trails [output], ants [input], trail_size [int], ant_count [int], pheromone_rate [float]
// bounds: trails is at least trail_size * ant_count elements, ants is at least ant_count elements
// launch: grid-stride loop over ants; each thread processes one ant

__device__ float clamp(float value, float min_val, float max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(float* trails, const int* ants, int trail_size, int ant_count, float pheromone_rate) {
    int ant_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (ant_id >= ant_count) return;

    int start_index = ants[ant_id];
    for (int i = 0; i < trail_size - 1; ++i) {
        int current_index = start_index + i;
        int next_index = start_index + i + 1;

        // Ensure bounds are not exceeded
        if (current_index >= 0 && current_index < trail_size && 
            next_index >= 0 && next_index < trail_size) {
            
            float pheromone_value = clamp(pheromone_rate * trails[next_index], 0.0f, 1.0f);
            atomicAdd(&trails[current_index], pheromone_value); // Removed __syncthreads()
        }
    }
}
