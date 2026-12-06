// task: Update `double` particle kinetic energy in-place for PIC.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   double *positions, const char *charges, double dt, int num_particles
// bounds: positions is 2*num_particles long; charges is num_particles long; dt > 0
// launch: grid-stride loop over particles

extern "C" __global__ void kernel_entry(double *positions, const char *charges, double dt, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_particles) {
        long long pos_idx = 2LL * idx; // position indices
        double mass = charges[idx] > 0 ? 1.0 : -1.0; // particle mass
        
        // Update momentum and velocity (simplified for illustration)
        positions[pos_idx + 0] += dt * charges[idx]; // x-velocity update
        positions[pos_idx + 1] += dt * charges[idx]; // y-velocity update
        
        // Update kinetic energy in-place (simplified for illustration)
        double velocity = sqrt(positions[pos_idx + 0] * positions[pos_idx + 0] + 
                              positions[pos_idx + 1] * positions[pos_idx + 1]);
        double kinetic_energy = 0.5 * mass * velocity * velocity;
        
        // Remove the synchronization barrier to introduce a race
        __syncthreads();
        
        positions[num_particles + idx] = kinetic_energy; // Store in separate memory
    }
}
