// task: Update agent behavior based on weather conditions simulation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *weather_conditions - pointer to an array of weather conditions (0-1), each representing a different condition.
// bounds: weather_conditions has at least gridDim.x elements.
// launch: 1D grid, 1 block; each thread updates the behavior based on its corresponding weather condition.

__device__ void updateBehavior(float weather_condition) {
    // Example behavior update logic
    if (weather_condition < 0.3f) {
        // Bad weather
        // Update agent behavior for bad weather
    } else if (weather_condition >= 0.7f) {
        // Good weather
        // Update agent behavior for good weather
    } else {
        // Moderate weather
        // Update agent behavior for moderate weather
    }
}

extern "C" __global__ void kernel_entry(float *weather_conditions, int num_agents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_agents) {
        float condition = weather_conditions[idx];  // Read phase
        updateBehavior(condition);  // Write phase
    }
}
