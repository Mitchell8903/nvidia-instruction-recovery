// task: Calculate reaction time delays for car-following (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   speed: current vehicle speed in m/s
// bounds: gridDim.x * blockDim.x <= number of vehicles
// launch: 1D grid, 1D block

extern "C" __global__ void kernel_entry(float* delays, const float* speeds, const float* headways, int num_vehicles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vehicles) return;

    float speed = speeds[idx];
    float headway = headways[idx];
    float delay = 1.0f / (2.0f * speed); // Reaction time model: delay = 1/(2*speed)
    delays[idx] = delay;
}
