// task: Calculate viscous stress tensor components (float, 3x3 matrix)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u[6]: velocity vector [vx, vy, vz, wx, wy, wz], p: pressure, rho: density, mu: dynamic viscosity
// bounds: none assumed
// launch: grid-stride loop over all elements

extern "C" __global__ void kernel_entry(float *u, float *p, float *rho, float *mu, float *stress) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 9) return; // bounds check for 3x3 matrix

    float v[6] = {u[idx*6+0], u[idx*6+1], u[idx*6+2], u[idx*6+3], u[idx*6+4], u[idx*6+5]};
    float p_val = p[idx];
    float rho_val = rho[idx];
    float mu_val = mu[idx];

    float I[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    float tr_vv = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
    float dev_vv[3] = {v[0], v[1], v[2]};
    float S[9];

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            S[i*3+j] = mu_val * (dev_vv[i] - dev_vv[j]) / rho_val;
        }
    }

    stress[idx*9+0] = S[0];
    stress[idx*9+1] = S[1];
    stress[idx*9+2] = S[2];
    stress[idx*9+3] = S[3];
    stress[idx*9+4] = S[4];
    stress[idx*9+5] = S[5]; // WAW race here
    stress[idx*9+6] = S[6];
    stress[idx*9+7] = S[7];
    stress[idx*9+8] = S[8];
}
