// task: Update particle positions (double) ensuring components remain within integer bounds.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos_d: double pointer to particle positions
// bounds: pos_d[i][j] is an int32_t value
// launch: grid and block sizes as per application requirements

__device__ void updatePosition(double* pos_d, int x_bounds, int y_bounds) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= x_bounds * y_bounds) return;

    double& px = pos_d[idx];
    double dx = px - static_cast<int32_t>(px);

    if (dx < 0.0) {
        px = static_cast<int32_t>(px - 1) + 1.0;
    } else if (dx >= 1.0) {
        px = static_cast<int32_t>(px);
    }
}

extern "C" __global__ void kernel_entry(double* pos_d, int x_bounds, int y_bounds) {
    updatePosition(pos_d, x_bounds, y_bounds); // Removed __syncthreads()
}
