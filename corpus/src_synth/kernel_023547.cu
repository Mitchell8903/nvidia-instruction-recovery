// task: 2D FVM flux calculation using Roe scheme (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u[0]: left state density, u[1]: left state velocity, u[2]: left state pressure
//         v[0]: right state density, v[1]: right state velocity, v[2]: right state pressure
// bounds: u and v are arrays of size 3, with indices [0..2] for density, velocity, and pressure respectively
__device__ float roe_flux(float* u, float* v) {
    float rhoL = u[0], uL = u[1], pL = u[2];
    float rhoR = v[0], uR = v[1], pR = v[2];

    // Calculate Roe averages
    float sqrt_rhol = sqrtf(rhoL);
    float sqrt_rhoR = sqrtf(rhoR);
    float sqrt_rhom = (sqrt_rhol * rhoL + sqrt_rhoR * rhoR) / (sqrt_rhol + sqrt_rhoR);
    float urm = (uL * sqrt_rhol + uR * sqrt_rhoR) / (sqrt_rhol + sqrt_rhoR);
    float pum = (pL * sqrt_rhol + pR * sqrt_rhoR) / (sqrt_rhol + sqrt_rhoR);

    // Calculate eigenvalues
    float lambda1 = urm - sqrt(pum / sqrt_rhom);
    float lambda2 = urm;
    float lambda3 = urm + sqrt(pum / sqrt_rhom);

    // Calculate flux components
    float f1 = uL * rhoL;
    float f2 = uL * uL * rhoL + pL;
    float f3 = uL * pL;

    float g1 = uR * rhoR;
    float g2 = uR * uR * rhoR + pR;
    float g3 = uR * pR;

    // Roe flux
    return 0.5f * (f1 + g1 - lambda1 * (g1 - f1));
}

extern "C" __global__ void kernel_entry(float* u, float* v, float* output) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < 256) { // Assuming 256 elements in array for simplicity
        output[i] = roe_flux(&u[3*i], &v[3*i]); // Removed __syncthreads()
    }
}
