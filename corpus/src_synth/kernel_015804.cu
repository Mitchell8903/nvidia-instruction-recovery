// task: Compute 2D `float` finite volume flux calculation using an approximate Riemann solver.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   left_state - pointer to left state vector (5 floats: density, momentum_x, momentum_y, energy)
//         right_state - pointer to right state vector (5 floats: density, momentum_x, momentum_y, energy)
// bounds: left_state and right_state are valid for the entire grid
// launch: 1D grid with at least as many blocks as elements in the grid
extern "C" __global__ void kernel_entry(float* left_state, float* right_state, float* flux) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Load states
    float l_dens = left_state[idx * 5];
    float l_momx = left_state[idx * 5 + 1];
    float l_momy = left_state[idx * 5 + 2];
    float l_engy = left_state[idx * 5 + 3];

    float r_dens = right_state[idx * 5];
    float r_momx = right_state[idx * 5 + 1];
    float r_momy = right_state[idx * 5 + 2];
    float r_engy = right_state[idx * 5 + 3];

    // Compute fluxes
    float l_pres, r_pres;
    // Assuming ideal gas equation of state p = (gamma - 1) * (e - rho * u^2 / 2)
    const float gamma = 1.4f; // Specific heat ratio for air
    l_pres = (gamma - 1.0f) * (l_engy - 0.5f * (l_momx * l_momx + l_momy * l_momy) / l_dens);
    r_pres = (gamma - 1.0f) * (r_engy - 0.5f * (r_momx * r_momx + r_momy * r_momy) / r_dens);

    float f_momx = (l_momx * l_dens + r_momx * r_dens + l_pres * gamma / (gamma - 1.0f) - r_pres * gamma / (gamma - 1.0f)) / (l_dens + r_dens);
    float f_momy = (l_momy * l_dens + r_momy * r_dens + l_pres * gamma / (gamma - 1.0f) - r_pres * gamma / (gamma - 1.0f)) / (l_dens + r_dens);

    // Store results
    flux[idx * 2] = f_momx;
    flux[idx * 2 + 1] = f_momy; // Out-of-bounds write here: idx * 2 + 1 is out of bounds if idx == blockDim.x * gridDim.x - 1
}
