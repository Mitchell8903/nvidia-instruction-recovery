// task: Update float dragonfly positions (X_i = X_i + delta_X_i)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* dragonfly_positions, const float* delta_X, int num_dragonflies) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_dragonflies) return;

    // Remove the sync thread
    dragonfly_positions[idx] += delta_X[idx];
}
