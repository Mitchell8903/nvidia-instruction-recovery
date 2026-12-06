// task: Reconstruct top quarks from hadronic decay products (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input_data, int n_particles) {
    long long particle_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_index >= n_particles) return;

    double px = input_data[particle_index * 6];
    double py = input_data[particle_index * 6 + 1];
    double pz = input_data[particle_index * 6 + 2];
    double energy = input_data[particle_index * 6 + 3];

    // Example operation: Calculate the momentum magnitude
    double momentum_magnitude = sqrt(px * px + py * py + pz * pz);

    if (threadIdx.x % 2 == 0) {  // Injected divergence
        __syncthreads();
    }

    // Store the result back to global memory (example)
    input_data[particle_index * 6 + 5] = momentum_magnitude;
}
