// task: Update node velocities for a deformable grid (float, explicit integration with internal forces)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos (grid positions), vel (velocities), acc (accelerations), force (internal forces), dt (time step)
// bounds: pos and vel are at least grid_dim elements; acc, force, and dt can be larger but will be ignored for out-of-bounds accesses
// launch: gridDim.x = grid_size_x, blockDim.x = block_size_x, shared mem is grid_size_x * sizeof(float) bytes

extern "C" __global__ void kernel_entry(const float* pos, const float* vel, const float* acc, const float* force, float* out_vel, int grid_dim, int grid_size_x, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= grid_dim) {  // Vulnerability: changed < to <=
        // Read inputs
        float x_pos = pos[idx];  // Vulnerability: shifted read index by +1
        float x_vel = vel[idx];
        float x_acc = acc[idx];
        float x_force = force[idx];

        // Update velocity
        float new_vel = x_vel + dt * (x_acc + x_force);

        // Write output
        out_vel[idx] = new_vel;
    }
}
