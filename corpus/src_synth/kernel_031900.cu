// task: Fused update of speed, position, and acceleration in one kernel (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos[3] - position vector [x, y, z]
// bounds: pos is a valid pointer to 3 floats
// launch: grid size must be at least 1; block size must be exactly 1

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2));
}

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* acc, int numParticles) {
    const int idx = blockIdx.x;
    if (idx >= numParticles) return;

    // Bounds check
    if (idx < 0 || idx >= numParticles) return;

    // Shared memory for position and velocity to improve cache locality
    __shared__ float s_pos[3];
    __shared__ float s_vel[3];

    s_pos[0] = pos[idx * 3 + 0]; // Out-of-bounds read here, as idx is already checked
    s_pos[1] = pos[idx * 3 + 1];
    s_pos[2] = pos[idx * 3 + 2];

    s_vel[0] = vel[idx * 3 + 0];
    s_vel[1] = vel[idx * 3 + 1];
    s_vel[2] = vel[idx * 3 + 2];

    __syncthreads();

    // Update velocity based on acceleration
    s_vel[0] += acc[idx * 3 + 0];
    s_vel[1] += acc[idx * 3 + 1];
    s_vel[2] += acc[idx * 3 + 2];

    // Update position based on velocity
    s_pos[0] += s_vel[0];
    s_pos[1] += s_vel[1];
    s_pos[2] += s_vel[2];

    __syncthreads();

    // Write back to global memory
    pos[idx * 3 + 0] = s_pos[0];
    pos[idx * 3 + 1] = s_pos[1];
    pos[idx * 3 + 2] = s_pos[2];

    vel[idx * 3 + 0] = s_vel[0];
    vel[idx * 3 + 1] = s_vel[1];
    vel[idx * 3 + 2] = s_vel[2];
}
