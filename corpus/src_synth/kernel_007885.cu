// task: Compute initial velocities for a vortex flow using `float` positions
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos_x - array of x positions (float)
//         pos_y - array of y positions (float)
//         vel_x - output array of x velocities (float)
//         vel_y - output array of y velocities (float)
// bounds: gridDim.x and blockDim.x are powers of 2, pos arrays are large enough
// launch: gridDim.x * blockDim.x >= number_of_positions

extern "C" __global__ void kernel_entry(float* pos_x, float* pos_y, float* vel_x, float* vel_y) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    const float x = pos_x[idx];
    const float y = pos_y[idx];

    // Vortex flow: v_x = -y, v_y = x
    vel_y[idx] = x;  // Swap read and write to create WAR
    vel_x[idx] = -y;
}
