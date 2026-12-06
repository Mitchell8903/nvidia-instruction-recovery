// task: FDM for Schrödinger equation (explicit, complex float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   psi_in: input wavefunction
//         psi_out: output wavefunction
//         v: potential
//         dt: time step
//         dx: spatial step
// bounds: grid size must be at least 3 in each dimension to avoid boundary issues
// launch: block size should ideally match grid size for optimal performance

extern "C" __global__ void kernel_entry(float* psi_in, float* psi_out, const float* v, float dt, float dx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3 || idx >= gridDim.x * blockDim.x - 3) return;

    __shared__ float s_psi[10];
    s_psi[threadIdx.x] = psi_in[idx];
    __syncthreads();

    float laplacian = (-6.0f * s_psi[threadIdx.x]
                       + s_psi[(threadIdx.x + 1) % 9]
                       + s_psi[(threadIdx.x - 1 + 8) % 9]) / (dx * dx); // oob read here

    psi_out[idx] = s_psi[threadIdx.x] + dt * (-v[idx] * s_psi[threadIdx.x] + laplacian);
}
