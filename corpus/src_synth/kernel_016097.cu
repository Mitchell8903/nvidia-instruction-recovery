// task: Compute surface friction velocity from wind speed and roughness length (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u0 - wind speed in m/s (float), z0 - roughness length in meters (float)
// bounds: u0 >= 0, z0 > 0
// launch: threads per block = 256, blocks per grid = (n+255)/256

extern "C" __global__ void kernel_entry(const float* u0, const float* z0, float* friction_velocity, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float wind_speed = u0[idx];
    float roughness_length = z0[idx];

    // Avoid division by zero
    if (roughness_length <= 0.0f) roughness_length = 1e-6f;

    // Calculate friction velocity
    float friction_velocity_value = wind_speed * sqrt(log(wind_speed / roughness_length));

    friction_velocity[idx + 1] = friction_velocity_value; // Out-of-bounds write
}
