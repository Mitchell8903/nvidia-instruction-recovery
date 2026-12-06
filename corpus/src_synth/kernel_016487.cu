// task: Update agent behavior based on time of day simulation (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   time_of_day: int - current simulated time of day in hours (0-23)
// bounds: time_of_day is within valid 24-hour range
// launch: grid-stride loop with single block

__device__ float calculate_activity_factor(int time_of_day) {
    if (time_of_day >= 6 && time_of_day < 18) return 1.0f; // Daytime
    else return 0.5f; // Nighttime
}

extern "C" __global__ void kernel_entry(int* agents, int num_agents, int time_of_day) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_agents) {
        float activity_factor = calculate_activity_factor(time_of_day);
        agents[idx] = static_cast<int>(activity_factor); // Update agent behavior
    }
}
