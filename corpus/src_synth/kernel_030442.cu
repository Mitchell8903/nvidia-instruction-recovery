// task: PIC update particle energy (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float update_energy(float current_energy, float delta) {
    return fminf(current_energy + delta, 1000.0f);
}

extern "C" __global__ void kernel_entry(float* energies, const float* deltas, int n_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx > n_particles) { // Change "<=" to "<"
        return;
    }
    
    energies[idx] = update_energy(energies[idx], deltas[idx]);
}
