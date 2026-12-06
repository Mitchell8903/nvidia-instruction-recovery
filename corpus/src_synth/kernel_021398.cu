// task: Update half precision bat velocity and position in a fused kernel
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* bat_velocity,
    float* bat_position,
    float time_step,
    int num_bats) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bats) return;

    // Update velocity
    bat_velocity[idx] += bat_velocity[idx] * time_step;

    // Update position
    bat_position[idx] += bat_velocity[idx] * time_step;

    __syncthreads();
}
