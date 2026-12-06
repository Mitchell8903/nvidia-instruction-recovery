// task: Apply a force bias Monte Carlo step (float, energy gradient lookup).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f: float* - output array for forces, g: float* - input array for gradients, e: float* - energies, b: float - bias, n: int - number of particles
// bounds: n > 0
// launch: grid stride loop with n elements per block

__device__ void apply_force_bias(float& force, float gradient, float energy, float bias) {
    float new_energy = energy + gradient * bias;
    if (new_energy < energy) {
        force += gradient;
    }
}

extern "C" __global__ void kernel_entry(float* f, const float* g, const float* e, float b, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    apply_force_bias(f[idx], g[idx], e[idx], b);
    // Injected out-of-bounds write
    f[idx] += 1.0f; // Shift the write index by +1
}
