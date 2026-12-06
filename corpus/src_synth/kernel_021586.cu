// task: Calculate float velocity and position update simultaneously using shared memory for constants
// injection_type: safe

#include <cuda_runtime.h>

// args:   velocities: input velocities array, positions: input positions array,
//         dt: time step, num_particles: number of particles
// bounds: num_particles > 0, velocities and positions are non-null pointers to arrays of size num_particles
// launch: gridDim.x * blockDim.x >= num_particles, blockDim.x is a power of two

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(const float* velocities, const float* positions, const float dt, float* new_positions, int num_particles) {
    extern __shared__ float shared_constants[];
    
    // Load constants into shared memory
    if (threadIdx.x == 0) {
        shared_constants[0] = dt; // time step
    }
    __syncthreads();

    int particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id >= num_particles) return;

    float dt_shm = shared_constants[0];

    // Load inputs into registers
    float vel_x = velocities[particle_id * 3];
    float vel_y = velocities[particle_id * 3 + 1];
    float vel_z = velocities[particle_id * 3 + 2];
    
    float pos_x = positions[particle_id * 3];
    float pos_y = positions[particle_id * 3 + 1];
    float pos_z = positions[particle_id * 3 + 2];

    // Update position
    pos_x += vel_x * dt_shm;
    pos_y += vel_y * dt_shm;
    pos_z += vel_z * dt_shm;

    // Clamp the position (optional)
    pos_x = clamp(pos_x, -100.0f, 100.0f);
    pos_y = clamp(pos_y, -100.0f, 100.0f);
    pos_z = clamp(pos_z, -100.0f, 100.0f);

    // Store results
    new_positions[particle_id * 3] = pos_x;
    new_positions[particle_id * 3 + 1] = pos_y;
    new_positions[particle_id * 3 + 2] = pos_z;
}
