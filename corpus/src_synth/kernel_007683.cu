// task: Compute density with a variable kernel support radius per particle (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles: pointer to array of particle positions (x, y, z)
//         densities: pointer to output array for densities
//         radii: pointer to array of kernel support radii for each particle
//         n_particles: number of particles in the system
// bounds: None
// launch: CUDA grid-stride loop over particles

extern "C" __global__ void kernel_entry(float* particles, float* densities, float* radii, int n_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_particles) {
        float density = 0.0f;
        for (int j = 0; j < n_particles; ++j) {
            float dx = particles[3*j] - particles[3*idx];
            float dy = particles[3*j+1] - particles[3*idx+1];
            float dz = particles[3*j+2] - particles[3*idx+2];
            float dist_squared = dx*dx + dy*dy + dz*dz;
            if (dist_squared <= radii[idx]*radii[j]) {
                density += 1.0f / (4.0f * 3.141592653589793f * radii[idx] * radii[idx]);
            }
        }
        densities[idx] = density; // Removed __syncthreads()
    }
}
