// task: Propagate particles through a uniform magnetic field (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: pointer to array of particle positions (double)
// bounds: grid_size * block_size <= number_of_particles
// launch: grid_size * block_size >= 1

extern "C" __global__ void kernel_entry(double* particles, int* indices, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(grid_size)) {
        double x = particles[indices[idx] * 2]; // OOB read here
        double y = particles[indices[idx] * 2 + 1];
        
        // Simplified magnetic field propagation
        x += blockIdx.y * 0.1; // Example of updating position based on block ID
        y += blockIdx.z * 0.1;
        
        particles[indices[idx] * 2] = x;
        particles[indices[idx] * 2 + 1] = y;
    }
}
