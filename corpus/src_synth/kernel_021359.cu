// task: Initialize double food source positions and evaluate fitness
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* food_positions_d, double* fitness_scores_d, int num_food_sources, long long food_radius) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_food_sources) return;

    double x = static_cast<double>(food_positions_d[idx * 2]);
    double y = static_cast<double>(food_positions_d[idx * 2 + 1]);

    // Initialize fitness score to zero
    fitness_scores_d[idx] = 0.0;

    // Evaluate fitness based on food source position
    for (int i = 0; i < num_food_sources; ++i) {
        long long dx = static_cast<long long>(x - static_cast<double>(food_positions_d[i * 2]));
        long long dy = static_cast<long long>(y - static_cast<double>(food_positions_d[i * 2 + 1]));
        if (dx * dx + dy * dy <= food_radius * food_radius) {
            fitness_scores_d[idx] = 1.0; // Injected non-atomic write
        }
    }

    __syncthreads();
}
