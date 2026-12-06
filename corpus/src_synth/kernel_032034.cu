// task: Apply a simplified physics model for vehicle dynamics (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos - float[3] position of the vehicle
//         vel - float[3] velocity of the vehicle
//         acc - float[3] acceleration due to forces acting on the vehicle
// bounds: pos and vel arrays are at least 3 elements long; no negative indices
// launch: blockDim.x == 1, gridDim.x is number of vehicles

extern "C" __global__ void kernel_entry(float* pos, float* vel, const float* acc) {
    int idx = blockIdx.x;
    
    // Bounds check for position and velocity arrays
    if (idx < 0 || idx >= blockDim.x * gridDim.x) return;

    // Initialize shared memory for position and velocity
    __shared__ float s_pos[3];
    __shared__ float s_vel[3];

    // Load data into shared memory
    s_pos[0] = pos[idx * 3 + 0];
    s_pos[1] = pos[idx * 3 + 1];
    s_pos[2] = pos[idx * 3 + 2];
    
    s_vel[0] = vel[idx * 3 + 0];
    s_vel[1] = vel[idx * 3 + 1];
    s_vel[2] = vel[idx * 3 + 2];

    // Update velocity based on acceleration
    s_vel[0] += acc[idx * 3 + 0];
    s_vel[1] += acc[idx * 3 + 1];
    s_vel[2] += acc[idx * 3 + 2];

    // Write back updated position and velocity to global memory (without barrier)
    pos[idx * 3 + 0] = s_pos[0];
    pos[idx * 3 + 1] = s_pos[1];
    pos[idx * 3 + 2] = s_pos[2];

    vel[idx * 3 + 0] = s_vel[0];
    vel[idx * 3 + 1] = s_vel[1];
    vel[idx * 3 + 2] = s_vel[2];

    __syncthreads();

    // Update position based on updated velocity (with barrier)
    s_pos[0] += s_vel[0];
    s_pos[1] += s_vel[1];
    s_pos[2] += s_vel[2];
}
