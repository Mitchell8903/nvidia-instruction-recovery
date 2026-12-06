// task: Solve 1D `float` Riemann problem using HLLC solver for hydrodynamics.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* left_state, float* right_state, float* gamma, int grid_size, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    float rho_L = left_state[idx * 5];
    float u_L = left_state[idx * 5 + 1];
    float p_L = left_state[idx * 5 + 2];
    float gamma_val = gamma[0];

    float rho_R = right_state[idx * 5];
    float u_R = right_state[idx * 5 + 1];
    float p_R = right_state[idx * 5 + 2];

    // Calculate auxiliary variables
    float A_L = sqrt(gamma_val * p_L / rho_L);
    float A_R = sqrt(gamma_val * p_R / rho_R);
    float S_L = u_L - A_L;
    float S_R = u_R + A_R;

    // Calculate Roe averages
    float rho_star = (sqrt(rho_L) * left_state[idx * 5] + sqrt(rho_R) * right_state[idx * 5]) / (sqrt(rho_L) + sqrt(rho_R));
    float u_star = (sqrt(rho_L) * left_state[idx * 5 + 1] + sqrt(rho_R) * right_state[idx * 5 + 1]) / (sqrt(rho_L) + sqrt(rho_R));
    float p_star = (gamma_val - 1.0f) * ((sqrt(rho_L) * left_state[idx * 5 + 2] + sqrt(rho_R) * right_state[idx * 5 + 2]) / (sqrt(rho_L) + sqrt(rho_R))) + rho_star * u_star * u_star;

    // Calculate fluxes
    float F_L[5];
    float F_R[5];
    if (S_L >= 0.0f) {
        F_L[0] = rho_L * u_L;
        F_L[1] = rho_L * u_L * u_L + p_L;
        F_L[2] = u_L * p_L;
        F_L[3] = u_L * u_L * rho_L / gamma_val - p_L;
        F_L[4] = u_L * (p_L + rho_L);
    } else {
        F_L[0] = rho_R * S_L;
        F_L[1] = rho_R * S_L * S_L;
        F_L[2] = S_L * S_L * p_R;
        F_L[3] = S_L * (S_L * u_R * rho_R / gamma_val - p_R);
        F_L[4] = S_L * (S_L * (p_R + rho_R));
    }

    if (S_R <= 0.0f) {
        F_R[0] = rho_R * u_R;
        F_R[1] = rho_R * u_R * u_R + p_R;
        F_R[2] = u_R * p_R;
        F_R[3] = u_R * u_R * rho_R / gamma_val - p_R;
        F_R[4] = u_R * (p_R + rho_R);
    } else {
        F_R[0] = rho_L * S_R;
        F_R[1] = rho_L * S_R * S_R;
        F_R[2] = S_R * S_R * p_L;
        F_R[3] = S_R * (S_R * u_L * rho_L / gamma_val - p_L);
        F_R[4] = S_R * (S_R * (p_L + rho_L));
    }

    // Calculate HLLC flux
    float F_star[5];
    for (int i = 0; i < 5; ++i) {
        if (S_L >= 0.0f && S_R <= 0.0f) {
            F_star[i] = S_L * F_L[i] - S_R * F_R[i] + S_L * S_R * (p_R - p_L) / gamma_val;
        } else if (S_L < 0.0f) {
            F_star[i] = F_L[i];
        } else {
            F_star[i] = F_R[i];
        }
    }

    // Store result
    output[idx + 1] = F_star[0]; // Out-of-bounds write here
}
