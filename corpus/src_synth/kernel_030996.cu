// task: Reverse Time Migration (RTM) time step for forward propagation, acoustic 2D, single precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ __forceinline__ void clamp(float& value, const float min_val, const float max_val) {
    if (value < min_val) value = min_val;
    if (value > max_val) value = max_val;
}

extern "C" __global__ void kernel_entry(float* input_data, int nx, int nz, float dt, float dx, float dz) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iz = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= nx || iz >= nz) return;

    // Compute indices for neighboring points
    const int idx_left = ix > 0 ? ix - 1 : 0;
    const int idx_right = ix < nx - 1 ? ix + 1 : nx - 1;
    const int idx_up = iz > 0 ? iz - 1 : 0;
    const int idx_down = iz < nz - 1 ? iz + 1 : nz - 1;

    // Load neighboring values
    float left_val = input_data[iz * nx + idx_left];
    float right_val = input_data[iz * nx + idx_right];
    float up_val = input_data[(iz - 1) * nx + ix];
    float down_val = input_data[(iz + 1) * nx + ix];

    // Apply forward time step update
    float new_val = input_data[iz * nx + ix] + dt * (left_val - 2.0f * input_data[iz * nx + ix] + right_val) / dx / dx +
                    dt * (up_val - 2.0f * input_data[iz * nx + ix] + down_val) / dz / dz;

    // Clamp the value to prevent overflow
    if (threadIdx.x < 16) {
        clamp(new_val, -1e38f, 1e38f);
    }

    // Store the updated value
    input_data[iz * nx + ix] = new_val;
}
