// task: Compute 2D wind stress at the ocean surface (float2).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u: input u-wind velocity field (float*), v: input v-wind velocity field (float*), t: time step (float)
// bounds: 2D grid size is defined by the dimensions of u and v, assuming they are the same
// launch: Grid stride loop with block size up to (1024, 1024)

extern "C" __global__ void kernel_entry(float* u, float* v, float t) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    int width = gridDim.x * blockDim.x;
    int height = gridDim.y * blockDim.y;

    // Bounds check
    if (idx >= width || idy >= height) return;

    float2 wind_velocity;
    wind_velocity.x = u[idx + idy * width];
    wind_velocity.y = v[idx + idy * width];

    // Compute wind stress (example formula: τ = C * |u| * u)
    float C = 0.65f; // Wind stress coefficient
    float wind_speed = sqrt(wind_velocity.x * wind_velocity.x + wind_velocity.y * wind_velocity.y);
    float2 wind_stress;
    wind_stress.x = C * wind_speed * wind_velocity.x;
    wind_stress.y = C * wind_speed * wind_velocity.y;

    // Store the result without synchronization
    u[idx + idy * width] = wind_stress.x;
    v[idx + idy * width] = wind_stress.y;
}
