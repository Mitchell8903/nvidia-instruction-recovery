// task: Compute surface drag coefficient from wind speed and roughness (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   ws - wind speed (m/s), r - roughness length (m)
// bounds: ws >= 0, r >= 0
// launch: grid-stride loop with no specific bounds

extern "C" __global__ void kernel_entry(float* drag, const float* ws, const float* r, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float wind_speed = ws[idx];
    float roughness = r[idx];

    // Remove the sync thread to introduce a race
    // __syncthreads();

    // Calculate surface drag coefficient using a simple empirical formula
    float drag_coeff = 0.3 * wind_speed / log10(wind_speed / roughness - 5.74);

    drag[idx] = drag_coeff;
}
