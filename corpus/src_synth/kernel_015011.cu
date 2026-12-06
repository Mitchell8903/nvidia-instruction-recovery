// task: Simulate electron-positron annihilation to hadrons (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   energy [float]: energy of the collision
// bounds: energy > 0
// launch: any positive grid/block size

extern "C" __global__ void kernel_entry(float *energy) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only one thread should execute for this kernel
    
    float e = energy[0];
    if (e <= 0.0f) return; // Ensure energy is positive

    // Simulate electron-positron annihilation to hadrons
    // This is a placeholder for actual simulation logic
    float hadron_mass = 1.875614352e-28; // Mass of a pion in kg
    float hadron_energy = e / 2.0f; // Simplified energy distribution
    float hadron_momentum = sqrt(hadron_energy * (hadron_energy + 2.0f * hadron_mass));

    // Store the result in global memory with out-of-bounds write
    energy[1] = hadron_momentum; // OOB WRITE: should be energy[0]
}
