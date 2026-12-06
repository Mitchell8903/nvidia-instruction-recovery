// task: Calculate `float` specific internal energy from pressure and density.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p (input): pressure, d (input): density, e (output): energy
// bounds: grid size is [1:n], block size is [1:1]
// launch: 1-D kernel with at least n threads

__device__ float specific_internal_energy(float p, float d) {
    return p / (d * 0.45); // Simplified formula for demonstration
}

extern "C" __global__ void kernel_entry(const float* pressure, const float* density, float* energy, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        energy[idx] = specific_internal_energy(pressure[idx], density[idx]); // Race condition here
    }
}
