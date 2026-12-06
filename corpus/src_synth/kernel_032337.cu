// task: Perform demand-driven material planning (float, adjust production based on forecast).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   demand[long long]: array of demand forecasts for each time step
// bounds: demand has a length of at least gridDim.x * blockDim.x
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(float* production, const float* demand, int forecast_steps) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= forecast_steps) return;

    float current_demand = demand[idx];
    float adjusted_production = current_demand; // Simplified example: direct assignment

    // Inject WAW data race by removing the atomicAdd
    production[idx] = adjusted_production; // Non-atomic write instead of atomicAdd
}
