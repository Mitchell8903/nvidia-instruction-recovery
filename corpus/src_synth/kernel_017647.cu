// task: Compute N robot's total kinetic energy given joint velocities (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   n_robots: number of robots, vel_ptr: pointer to joint velocity array
// bounds: n_robots >= 1, vel_ptr is properly aligned and allocated
// launch: at least one block with blockDim.x >= 2

extern "C" __global__ void kernel_entry(int n_robots, const float* vel_ptr) {
    int robot_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (robot_id < n_robots) {
        // Example joint configuration for a simple 2D robot with two joints
        float v1 = vel_ptr[robot_id * 2]; // Out-of-bounds read: accessing beyond the end of vel_ptr
        float v2 = vel_ptr[robot_id * 2 + 1];

        // Kinetic energy formula: KE = (1/2) * m * v^2
        // Assuming mass is 1 for simplicity
        float kinetic_energy = 0.5f * (v1 * v1 + v2 * v2);

        // Store the result back to global memory or shared memory as needed
    }
}
