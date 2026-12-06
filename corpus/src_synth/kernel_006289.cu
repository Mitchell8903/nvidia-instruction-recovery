// task: Calculate stress components for a viscoelastic material (float, time-dependent constitutive model)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   stress[3][3]: output stress tensor; strain[3][3]: input strain tensor; time: current time; E: Young's modulus; nu: Poisson's ratio;
// bounds: stress and strain are 3x3 matrices, time is a float, E and nu are floats
// launch: grid-stride loop with block size (8, 8, 1)

__device__ void calculateStress(float* __restrict__ stress, const float* __restrict__ strain, float time, float E, float nu) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3) return; // Only calculate for the diagonal elements

    float c11 = E / (1 - 2 * nu);
    float c12 = E * nu / (1 - 2 * nu);

    stress[idx] = c11 * strain[idx];
}

extern "C" __global__ void kernel_entry(float* stress, const float* strain, float time, float E, float nu) {
    calculateStress(stress + blockIdx.x * blockDim.x, strain + blockIdx.y * blockDim.y, time, E, nu);
}
