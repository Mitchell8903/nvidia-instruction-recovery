// task: Compute density with symmetric formulation (rho_i = sum(m_j * W_ij) for all j, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   m: masses of particles, dW: distance weights between particles, rho: output densities
// bounds: m and dW are 2D arrays with dimensions [nParticles][nParticles], rho is a 1D array with size nParticles
// launch: gridDim.x = gridDim.y = blockDim.x = blockDim.y = ceil(nParticles / blockDim.x)

__device__ float compute_weight(float distance) {
    return expf(-distance * distance); // Symmetric formulation using exponential weight
}

extern "C" __global__ void kernel_entry(float* m, float* dW, float* rho, int nParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nParticles) return;

    float local_rho = 0.0f;
    for (int j = 0; j < nParticles; ++j) {
        if (j == idx) continue; // Skip self-interaction
        local_rho += m[j] * compute_weight(dW[idx * nParticles + j]);
    }
    rho[idx] = local_rho;

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
}
