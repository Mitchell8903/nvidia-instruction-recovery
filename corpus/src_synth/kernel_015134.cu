// task: Calculate particle energy loss due to ionization (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   charge: float, mass: float, velocity: float, density: float, field: float
// bounds: charge > 0, mass > 0, velocity > 0, density > 0, field > 0
// launch: (gridSize.x * blockDim.x) particles

__device__ float ionization_loss(float charge, float mass, float velocity, float density, float field) {
    // Simplified model for ionization energy loss
    return charge * field * density * velocity / mass;
}

extern "C" __global__ void kernel_entry(float* energies, float charge, float mass, float velocity, float density, float field) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < (long long)gridDim.x * blockDim.x) {
        energies[idx] = ionization_loss(charge, mass, velocity, density, field);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
    }
}
