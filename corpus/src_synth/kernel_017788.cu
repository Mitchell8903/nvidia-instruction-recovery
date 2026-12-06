// task: Integrate robot joint velocities using Euler integration (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dt - time step for integration (float)
// bounds: dt > 0
// launch: grid-stride loop with varying block and grid sizes
extern "C" __global__ void kernel_entry(float* velocities, float* positions, const int* joint_indices, const int num_joints, const float dt) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_joints) return;

    const int index = joint_indices[tid];
    const float vel = velocities[index];

    // Euler integration: position += velocity * dt
    positions[index] += vel * dt;  // Original line

    // Injected out-of-bounds write vulnerability
    positions[index + 1] = vel * dt;  // Write one past the allocated range
}
