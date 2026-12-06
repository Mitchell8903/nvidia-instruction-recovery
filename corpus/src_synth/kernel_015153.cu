// task: Simulate particle interaction cross-sections (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double calculate_cross_section(double energy) {
    // Example cross section calculation
    return 0.1 * exp(-energy / 5.0);
}

extern "C" __global__ void kernel_entry(
    double* output, 
    const double* input, 
    int num_particles
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    double energy = input[idx];
    // Missing __syncthreads() here introduces the WAR race
    double cross_section = calculate_cross_section(energy);
    
    output[idx] = cross_section;  // This line is safe but was moved up
}
