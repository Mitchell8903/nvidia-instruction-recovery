// task: CEM DGTD compute Riemann solver for fluxes (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   LHS: left state, RHS: right state, dL: change in LHS, dR: change in RHS, flux: output flux
// bounds: LHS and RHS must be valid arrays of length 3. dL and dR are inputs.
// launch: Launch with grid size (1, 1, 1) and block size (N, 1, 1), where N is the number of states.

__device__ float f(float u) {
    return u * u;
}

extern "C" __global__ void kernel_entry(float* LHS, float* RHS, float* dL, float* dR, float* flux, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float uL = LHS[idx];
    float uR = RHS[idx];
    float duL = dL[idx];
    float duR = dR[idx];

    // Calculate Riemann solver using Godunov's method
    float fL = f(uL);
    float fR = f(uR);
    float s = (fR - fL) / (uR - uL);

    if (s > 0) {
        flux[idx] = fL + duL * s; // Removed __syncthreads()
    } else {
        flux[idx] = fR + duR * s;
    }
}
