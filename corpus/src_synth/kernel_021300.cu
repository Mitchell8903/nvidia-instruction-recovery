// task: Update double particle position in-place
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pos_x, float* pos_y, float* vel_x, float* vel_y, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_particles) return;

    // Update positions
    pos_x[idx] += vel_x[idx];
    pos_y[idx] += vel_y[idx];
}
