// task: Simulate `float` soil evaporation rate using a force-restore method.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u: float array of wind speeds, v: float array of wind directions, s: float array of soil moisture levels
// bounds: u and v arrays have the same dimensions, s has the same dimension but represents the next time step
// launch: grid stride loop over all elements in s

__device__ float evaporation_rate(float soil_moisture, float wind_speed, float wind_direction) {
    // Simple model for evaporation rate based on soil moisture and wind speed
    return soil_moisture * wind_speed;
}

extern "C" __global__ void kernel_entry(float* u, float* v, float* s, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) {
        return;
    }

    // Calculate evaporation rate using the force-restore method
    float wind_speed = u[idx];
    float wind_direction = v[idx];
    float soil_moisture = s[idx];

    // Apply a simple model to calculate evaporation rate
    float evap_rate = evaporation_rate(soil_moisture, wind_speed, wind_direction);

    // Restore soil moisture by subtracting the evaporation rate (WAW race injected)
    s[idx] -= evap_rate;  // Non-atomic write instead of atomicAdd

    // Ensure non-negative soil moisture levels
    if (s[idx] < 0.0f) {
        s[idx] = 0.0f;
    }
}
