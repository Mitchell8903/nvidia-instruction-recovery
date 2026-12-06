// task: Update particle positions and velocities using velocity Verlet with a constant external force (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles: pointer to array of particles [in/out]
//         num_particles: number of particles [in]
//         dt: time step [in]
//         external_force: external force applied to each particle [in]
// bounds: num_particles > 0, dt >= 0
// launch: grid stride loop over particles

extern "C" __global__ void kernel_entry(float* particles, int num_particles, float dt, float external_force) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= num_particles) { // Introducing out-of-bounds write by changing '<' to '<='
        return;
    }
    
    // Each particle has 3 components: x, y, z
    float& px = particles[idx * 3];
    float& py = particles[idx * 3 + 1];
    float& pz = particles[idx * 3 + 2];
    
    __shared__ float v[3], a_prev[3];
    
    // Initialize shared memory
    v[0] = 0.0f; v[1] = 0.0f; v[2] = 0.0f;
    a_prev[0] = 0.0f; a_prev[1] = 0.0f; a_prev[2] = 0.0f;
    
    __syncthreads();
    
    // Update velocity and position using velocity Verlet
    float ax = external_force / 1.0f; // Assuming mass is 1 for simplicity
    float ay = 0.0f;
    float az = 0.0f;
    
    v[0] += (a_prev[0] + ax) * dt / 2.0f;
    v[1] += (a_prev[1] + ay) * dt / 2.0f;
    v[2] += (a_prev[2] + az) * dt / 2.0f;
    
    px += v[0] * dt;
    py += v[1] * dt;
    pz += v[2] * dt;
    
    __syncthreads();
}
