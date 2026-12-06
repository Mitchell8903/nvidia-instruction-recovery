// task: Compute `double` sea ice strength using an elastic-plastic rheology.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   strain_rate (float*), plastic_strain (float*), yield_strength (float), E_modulus (float)
// bounds: strain_rate and plastic_strain are at least gridDim.x * blockDim.x elements
// launch: 1 block, grid size = number of elements

__device__ float elastic_plastic_rheology(float strain_rate, float plastic_strain, float yield_strength, float E_modulus) {
    float stress;
    if (strain_rate < yield_strength / E_modulus) {
        stress = E_modulus * strain_rate;
    } else {
        stress = yield_strength + (E_modulus - yield_strength) * (strain_rate - yield_strength / E_modulus);
    }
    return stress;
}

extern "C" __global__ void kernel_entry(float* strain_rate, float* plastic_strain, float* strength, float yield_strength, float E_modulus) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return; // Bounds check

    strength[idx] = elastic_plastic_rheology(strain_rate[idx], plastic_strain[idx], yield_strength, E_modulus);
}
